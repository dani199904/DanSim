#include <nlohmann/json.hpp>
#include "explainer_engine.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <unordered_map>
#include <unordered_set>

namespace {

nlohmann::json finding_to_json(const DiagnosticFinding& f) {
    std::string sev = (f.severity == Severity::CRITICAL) ? "CRITICAL" :
                      (f.severity == Severity::WARNING)  ? "WARNING"  : "INFO";
    return {
        {"severity", sev}, {"layer_id", f.layer_id}, {"title", f.title},
        {"what", f.what}, {"cause", f.cause}, {"effect", f.effect}, {"fix", f.fix}
    };
}

nlohmann::json build_report_json(const ComputeGraph& graph,
                                 const SymbolicReport& sym,
                                 const DiagnosticSummary& diag,
                                 const std::vector<DiagnosticFinding>& findings) {
    nlohmann::json j;
    j["model_name"] = graph.model_name;
    j["backend"] = diag.backend_name;
    j["dtype"] = sym.dtype_name;
    j["hardware"] = {
        {"key", sym.hardware_key},
        {"name", sym.hardware_name},
        {"ridge_point", sym.hardware_ridge_point}
    };
    j["execution_ms"] = diag.execution_ms;
    j["health_score"] = ExplainerEngine::compute_health_score(findings);
    j["symbolic"] = {
        {"total_params", sym.total_params},
        {"total_flops", sym.total_flops},
        {"peak_activation_bytes", sym.peak_activation_bytes},
        {"avg_arithmetic_intensity", sym.avg_arithmetic_intensity},
        {"dtype_bytes", sym.dtype_bytes},
        {"weight_bytes", sym.weight_bytes},
        {"grad_bytes", sym.grad_bytes},
        {"optimizer_state_bytes", sym.optimizer_state_bytes},
        {"training_activation_bytes", sym.training_activation_bytes},
        {"estimated_training_vram_bytes", sym.estimated_training_vram_bytes},
        {"hardware_name", sym.hardware_name},
        {"hardware_ridge_point", sym.hardware_ridge_point}
    };

    j["layers"] = nlohmann::json::array();
    std::unordered_set<std::string> pooled_nodes;
    for (const auto& n : graph.nodes) {
        bool from_pool = false;
        for (const auto& inp : n.inputs) {
            if (pooled_nodes.count(inp)) { from_pool = true; break; }
        }
        float var_limit = (n.op == OpType::Add) ? 25.0f : 10.0f;
        bool skip_vanishing = (n.op == OpType::ReLU || n.op == OpType::GlobalAvgPool || from_pool);
        std::string bound = (n.arithmetic_intensity < sym.hardware_ridge_point) ? "Mem-Bound" : "Compute-Bound";

        j["layers"].push_back({
            {"id", n.id},
            {"op", op_type_to_string(n.op)},
            {"inputs", n.inputs},
            {"output_shape", n.output_shape.dims},
            {"params", n.param_count},
            {"flops", n.flops},
            {"output_elems", n.output_shape.num_elements()},
            {"is_pooled", n.op == OpType::GlobalAvgPool},
            {"var_limit", var_limit},
            {"skip_vanishing", skip_vanishing},
            {"arithmetic_intensity", n.arithmetic_intensity},
            {"bound", bound},
            {"act_var", n.diag.act_var},
            {"max_abs", n.diag.max_abs},
            {"fp16_overflow", n.diag.fp16_overflow},
            {"grad_norm", n.diag.grad_norm},
            {"attn_entropy", n.diag.attn_entropy_norm},
            {"token_cos_sim", n.diag.token_cos_sim},
            {"residual_ratio", n.diag.residual_ratio}
        });

        if (n.op == OpType::GlobalAvgPool) {
            pooled_nodes.insert(n.id);
        }
    }

    j["findings"] = nlohmann::json::array();
    for (const auto& f : findings) {
        j["findings"].push_back(finding_to_json(f));
    }
    return j;
}

} // namespace

int ExplainerEngine::compute_health_score(const std::vector<DiagnosticFinding>& findings) {
    std::unordered_set<std::string> seen;
    int crit_types = 0;
    int warn_types = 0;
    for (const auto& f : findings) {
        if (seen.count(f.title)) continue;
        seen.insert(f.title);
        if (f.severity == Severity::CRITICAL) crit_types++;
        else if (f.severity == Severity::WARNING) warn_types++;
    }
    return std::max(0, 100 - crit_types * 35 - warn_types * 15);
}

std::vector<DiagnosticFinding> ExplainerEngine::explain(const ComputeGraph& graph,
                                                        const SymbolicReport& sym,
                                                        const DiagnosticSummary& diag) {
    (void)sym;
    std::vector<DiagnosticFinding> findings;
    if (diag.execution_ms == 0.0) return findings;

    std::unordered_map<int, float> prev_grad_by_op;
    std::unordered_set<std::string> pooled_nodes;

    for (size_t i = 0; i < graph.nodes.size(); ++i) {
        const auto& n = graph.nodes[i];
        if (!n.diag.evaluated) continue;

        int64_t out_elems = n.output_shape.num_elements();

        // 0. FP16 Precision Overflow / Dynamic Range Check
        bool flagged_fp16_overflow = false;
        if (graph.dtype == DType::FP16) {
            if (n.diag.fp16_overflow || n.diag.max_abs > 65504.0f || std::isinf(n.diag.act_var)) {
                flagged_fp16_overflow = true;
                findings.push_back({
                    Severity::CRITICAL, n.id, "FP16 Overflow Detected",
                    "Activation magnitude exceeded FP16 max (65504), reaching " + std::to_string(n.diag.max_abs) + ".",
                    "Large unnormalized projections or residual sums saturate FP16's 5-bit exponent.",
                    "Forward activations become Inf/NaN immediately under FP16 mixed precision.",
                    "Switch training precision to BF16, insert Pre-LN/RMSNorm, or enable dynamic GradScaler."
                });
            } else if (n.diag.max_abs > 16384.0f) {
                findings.push_back({
                    Severity::WARNING, n.id, "FP16 Dynamic Range Risk",
                    "Peak activation magnitude reached " + std::to_string(n.diag.max_abs) + " (approaching FP16 limit 65504).",
                    "High intermediate feature scale leaves narrow headroom for FP16 training.",
                    "Mid-training weight updates can easily trigger sudden FP16 Inf/NaN spikes.",
                    "Prefer BF16 precision or tighten LayerNorm / init_scale before this block."
                });
            }
        }

        // 1. Signal Variance Explosion / Vanishing (skip scalar 1-element outputs where var is always 0)
        float var_limit = (n.op == OpType::Add) ? 25.0f : 10.0f;
        if (!flagged_fp16_overflow && (n.diag.act_var > var_limit || std::isnan(n.diag.act_var) || std::isinf(n.diag.act_var))) {
            findings.push_back({
                Severity::CRITICAL, n.id, "Activation Variance Explosion",
                "Activation variance spiked to " + std::to_string(n.diag.act_var) + ".",
                "Missing LayerNorm/BatchNorm before projection or overly large weight initialization.",
                "Downstream Softmax/GELU will saturate and training will likely diverge (NaN loss).",
                "Insert Pre-LN (LayerNorm) before this block or reduce init_scale to 1/sqrt(fan_in)."
            });
        } else if (out_elems > 1 && n.diag.act_var < 0.05f && n.op != OpType::ReLU && n.op != OpType::GlobalAvgPool) {
            bool from_pool = false;
            for (const auto& inp : n.inputs) {
                if (pooled_nodes.count(inp)) { from_pool = true; break; }
            }
            if (!from_pool) {
                findings.push_back({
                    Severity::WARNING, n.id, "Signal Attenuation (Vanishing Activations)",
                    "Activation variance dropped to " + std::to_string(n.diag.act_var) + ".",
                    "Under-scaled weights or repeated contractions without residual skip connections.",
                    "Deep layers will receive near-zero signal, slowing down early convergence.",
                    "Add a residual skip connection (Add) or use Kaiming/Xavier initialization."
                });
            }
        }
        if (n.op == OpType::GlobalAvgPool) {
            pooled_nodes.insert(n.id);
        }

        // 2. Gradient Flow Vanishing / Exploding (only compare relative drop within same OpType)
        if (std::isnan(n.diag.grad_norm) || n.diag.grad_norm >= 0.0f) {
            int op_key = static_cast<int>(n.op);
            float prev_same_op = prev_grad_by_op.count(op_key) ? prev_grad_by_op[op_key] : -1.0f;

            if (std::isnan(n.diag.grad_norm) || std::isinf(n.diag.grad_norm)) {
                findings.push_back({
                    Severity::CRITICAL, n.id, "Gradient Explosion (NaN/Inf)",
                    "Gradient norm became non-finite (NaN/Inf).",
                    "Unbounded activation variance, division by zero, or unstable residual scaling.",
                    "Backpropagation has numerically diverged; weights will corrupt immediately.",
                    "Insert Pre-LN before projections, reduce init_scale, or clamp attention logits."
                });
            } else if (n.diag.grad_norm < 1e-4f || (prev_same_op > 0.0f && n.diag.grad_norm < prev_same_op * 0.1f)) {
                findings.push_back({
                    Severity::CRITICAL, n.id, "Gradient Vanishing Detected",
                    "Gradient norm collapsed to " + std::to_string(n.diag.grad_norm) + ".",
                    "Saturated attention/activation or broken gradient highway through residual stream.",
                    "Weights in this layer will barely update during backpropagation.",
                    "Check Pre-LN placement, attention temperature scaling (1/sqrt(d_k)), or add a skip connection."
                });
            } else if (n.diag.grad_norm > 100.0f) {
                findings.push_back({
                    Severity::WARNING, n.id, "Gradient Explosion Risk",
                    "Gradient norm reached " + std::to_string(n.diag.grad_norm) + ".",
                    "Unnormalized residual accumulation or aggressive projection scaling.",
                    "Requires heavy gradient clipping or very small learning rate to stay stable.",
                    "Apply LayerNorm before QKV/MLP or use LayerScale (e.g. 1e-4) on residual branch."
                });
            }

            if (std::isfinite(n.diag.grad_norm)) {
                prev_grad_by_op[op_key] = n.diag.grad_norm;
            }
        }

        // 3. Attention Health (Entropy & Rank Collapse)
        if (n.op == OpType::WindowAttention) {
            if (n.diag.attn_entropy_norm >= 0.0f && n.diag.attn_entropy_norm < 0.25f) {
                findings.push_back({
                    Severity::CRITICAL, n.id, "Attention Collapse (Over-Sharp Distribution)",
                    "Normalized Attention Entropy is very low (" + std::to_string(n.diag.attn_entropy_norm) + ").",
                    "Q/K dot-product logits are too large (missing 1/sqrt(d_k) scaling or unnormalized input).",
                    "Softmax saturates onto 1-2 tokens, starving other tokens of gradients.",
                    "Ensure QK^T is scaled by 1/sqrt(d_head) and apply LayerNorm before WindowAttention."
                });
            } else if (n.diag.attn_entropy_norm > 0.98f) {
                findings.push_back({
                    Severity::WARNING, n.id, "Diffuse Attention (Near-Uniform Weights)",
                    "Normalized Attention Entropy is " + std::to_string(n.diag.attn_entropy_norm) + " (almost uniform).",
                    "Q/K variance is too small, making attention behave like simple average pooling.",
                    "Model will struggle to focus on salient spatial/window features early in training.",
                    "Check QKV initialization variance or remove excessive down-scaling on attention logits."
                });
            }

            if (n.diag.token_cos_sim > 0.85f) {
                findings.push_back({
                    Severity::WARNING, n.id, "Token Rank Collapse Risk",
                    "Average token cosine similarity is " + std::to_string(n.diag.token_cos_sim) + ".",
                    "Repeated self-attention without sufficient MLP/residual diversity pushes tokens to be identical.",
                    "Expressivity drops sharply; deeper blocks become redundant.",
                    "Ensure strong residual skip connection around WindowAttention and follow with a GELU MLP."
                });
            }
        }

        // 4. Residual Stream Dominance
        if (n.op == OpType::Add && n.diag.residual_ratio >= 0.0f) {
            if (n.diag.residual_ratio < 0.05f) {
                findings.push_back({
                    Severity::WARNING, n.id, "Bypassed Residual Branch",
                    "Main branch / Skip branch norm ratio is " + std::to_string(n.diag.residual_ratio) + ".",
                    "Main branch output is negligible compared to the skip connection.",
                    "Block acts mostly as an identity function and wastes compute.",
                    "Check initialization scale of the main branch output projection."
                });
            }
        }
    }

    if (findings.empty()) {
        findings.push_back({
            Severity::INFO, "global", "Healthy Architecture Flow",
            "All activations, gradients, and attention distributions are within stable bounds.",
            "Balanced normalization, initialization, and residual pathways.",
            "Architecture is well-conditioned for stable and fast training.",
            "No structural fixes required. Ready for training."
        });
    }
    return findings;
}

void ExplainerEngine::print_explanations(const std::vector<DiagnosticFinding>& findings) {
    std::cout << "\n=== Explainable Architecture Diagnosis ===\n";
    for (const auto& f : findings) {
        std::string sev = (f.severity == Severity::CRITICAL) ? "[CRITICAL]" :
                          (f.severity == Severity::WARNING)  ? "[WARNING] " : "[HEALTHY] ";
        std::cout << "\n" << sev << " " << f.title << " @ `" << f.layer_id << "`\n"
                  << "  * What:   " << f.what << "\n"
                  << "  * Cause:  " << f.cause << "\n"
                  << "  * Effect: " << f.effect << "\n"
                  << "  * Fix:    " << f.fix << "\n";
    }
    std::cout << "\n";
}

void ExplainerEngine::print_diff(const ComputeGraph& base_g, const SymbolicReport& base_s, const DiagnosticSummary& base_d,
                                 const ComputeGraph& mod_g,  const SymbolicReport& mod_s,  const DiagnosticSummary& mod_d) {
    std::cout << "\n=== DanSim Diff Mode: " << base_g.model_name << " vs " << mod_g.model_name << " ===\n";
    std::cout << std::left << std::setw(22) << "Metric"
              << std::setw(18) << "Baseline"
              << std::setw(18) << "Modified"
              << "Delta\n";
    std::cout << std::string(72, '-') << "\n";

    auto print_row = [](const std::string& name, double a, double b, const std::string& unit) {
        double diff = b - a;
        std::cout << std::left << std::setw(22) << name
                  << std::setw(18) << (std::to_string(a).substr(0, 7) + " " + unit)
                  << std::setw(18) << (std::to_string(b).substr(0, 7) + " " + unit)
                  << (diff >= 0 ? "+" : "") << std::fixed << std::setprecision(3) << diff << " " << unit << "\n";
    };

    print_row("Total Params (K)", base_s.total_params / 1e3, mod_s.total_params / 1e3, "K");
    print_row("Total FLOPs (M)", base_s.total_flops / 1e6, mod_s.total_flops / 1e6, "M");
    print_row("Peak Act Mem (MB)", base_s.peak_activation_bytes / (1024.0 * 1024.0), mod_s.peak_activation_bytes / (1024.0 * 1024.0), "MB");
    print_row("Est Train VRAM (MB)", base_s.estimated_training_vram_bytes / (1024.0 * 1024.0), mod_s.estimated_training_vram_bytes / (1024.0 * 1024.0), "MB");
    if (base_d.execution_ms > 0.0 && mod_d.execution_ms > 0.0) {
        print_row("Global Grad Norm", base_d.global_grad_norm, mod_d.global_grad_norm, "");
        if (base_d.avg_attn_entropy >= 0.0f && mod_d.avg_attn_entropy >= 0.0f) {
            print_row("Avg Attn Entropy", base_d.avg_attn_entropy, mod_d.avg_attn_entropy, "");
        }
        if (base_d.max_token_cos_sim >= 0.0f && mod_d.max_token_cos_sim >= 0.0f) {
            print_row("Max Tok CosSim", base_d.max_token_cos_sim, mod_d.max_token_cos_sim, "");
        }
    }
    std::cout << std::string(72, '-') << "\n";
}

std::string ExplainerEngine::to_json(const ComputeGraph& graph,
                                     const SymbolicReport& sym,
                                     const DiagnosticSummary& diag,
                                     const std::vector<DiagnosticFinding>& findings) {
    return build_report_json(graph, sym, diag, findings).dump(2);
}

std::string ExplainerEngine::diff_to_json(const ComputeGraph& base_g, const SymbolicReport& base_s,
                                          const DiagnosticSummary& base_d, const std::vector<DiagnosticFinding>& base_f,
                                          const ComputeGraph& mod_g,  const SymbolicReport& mod_s,
                                          const DiagnosticSummary& mod_d,  const std::vector<DiagnosticFinding>& mod_f) {
    nlohmann::json j;
    j["baseline"] = build_report_json(base_g, base_s, base_d, base_f);
    j["modified"] = build_report_json(mod_g, mod_s, mod_d, mod_f);

    int base_score = compute_health_score(base_f);
    int mod_score = compute_health_score(mod_f);

    j["deltas"] = {
        {"health_score", mod_score - base_score},
        {"total_params", mod_s.total_params - base_s.total_params},
        {"total_flops", mod_s.total_flops - base_s.total_flops},
        {"peak_activation_bytes", mod_s.peak_activation_bytes - base_s.peak_activation_bytes},
        {"estimated_training_vram_bytes", mod_s.estimated_training_vram_bytes - base_s.estimated_training_vram_bytes},
        {"avg_arithmetic_intensity", mod_s.avg_arithmetic_intensity - base_s.avg_arithmetic_intensity},
        {"global_grad_norm", mod_d.global_grad_norm - base_d.global_grad_norm}
    };

    std::unordered_map<std::string, DiagnosticFinding> base_issues, mod_issues;
    for (const auto& f : base_f) {
        if (f.severity != Severity::INFO && !base_issues.count(f.title)) base_issues[f.title] = f;
    }
    for (const auto& f : mod_f) {
        if (f.severity != Severity::INFO && !mod_issues.count(f.title)) mod_issues[f.title] = f;
    }

    j["resolved_findings"] = nlohmann::json::array();
    j["new_findings"] = nlohmann::json::array();
    j["persisting_findings"] = nlohmann::json::array();

    for (const auto& [title, f] : base_issues) {
        if (!mod_issues.count(title)) j["resolved_findings"].push_back(finding_to_json(f));
        else j["persisting_findings"].push_back(finding_to_json(mod_issues.at(title)));
    }
    for (const auto& [title, f] : mod_issues) {
        if (!base_issues.count(title)) j["new_findings"].push_back(finding_to_json(f));
    }

    return j.dump(2);
}
