#include "mlx_engine.hpp"
#include <chrono>
#include <cmath>
#include <iostream>
#include <unordered_map>

#ifdef DANSIM_HAS_MLX
#include <mlx/mlx.h>
namespace mx = mlx::core;
#endif

static int get_int_param(const Node& node, const std::string& key, int default_val) {
    auto it = node.params.find(key);
    if (it != node.params.end() && std::holds_alternative<int>(it->second)) {
        return std::get<int>(it->second);
    }
    return default_val;
}

static float get_float_param(const Node& node, const std::string& key, float default_val) {
    auto it = node.params.find(key);
    if (it != node.params.end()) {
        if (std::holds_alternative<float>(it->second)) return std::get<float>(it->second);
        if (std::holds_alternative<int>(it->second)) return static_cast<float>(std::get<int>(it->second));
    }
    return default_val;
}

bool MLXEngine::is_available() const {
#ifdef DANSIM_HAS_MLX
    return mx::metal::is_available();
#else
    return false;
#endif
}

DiagnosticSummary MLXEngine::run_diagnostics(ComputeGraph& graph, int seed) {
    DiagnosticSummary summary;
    summary.backend_name = name();
#ifndef DANSIM_HAS_MLX
    (void)graph; (void)seed;
    summary.ran_on_gpu = false;
    return summary;
#else
    auto t0 = std::chrono::high_resolution_clock::now();
    mx::random::seed(seed);
    summary.ran_on_gpu = mx::metal::is_available();

    std::vector<mx::array> weights;
    std::unordered_map<std::string, size_t> weight_idx;

    for (const auto& node : graph.nodes) {
        if (node.op == OpType::Conv2D) {
            int C_out = static_cast<int>(node.output_shape.dims[1]);
            int K = get_int_param(node, "kernel_size", 3);
            int C_in = static_cast<int>((node.param_count - C_out) / std::max(1, C_out * K * K));
            if (C_in <= 0) C_in = C_out;
            float init_scale = get_float_param(node, "init_scale", std::sqrt(2.0f / (C_in * K * K)));
            weight_idx[node.id] = weights.size();
            weights.push_back(mx::random::normal({C_out, K, K, C_in}) * init_scale);
        }
        else if (node.op == OpType::Linear) {
            int in_f = static_cast<int>(node.output_shape.dims.back());
            int out_f = get_int_param(node, "out_features", in_f);
            int fan_in = static_cast<int>(node.param_count / std::max(1, out_f)) - 1;
            if (fan_in <= 0) fan_in = out_f;
            float init_scale = get_float_param(node, "init_scale", std::sqrt(2.0f / fan_in));
            weight_idx[node.id] = weights.size();
            weights.push_back(mx::random::normal({fan_in, out_f}) * init_scale);
        }
        else if (node.op == OpType::WindowAttention) {
            int D = static_cast<int>(node.output_shape.dims.back());
            float init_scale = get_float_param(node, "init_scale", std::sqrt(1.0f / D));
            weight_idx[node.id] = weights.size();
            weights.push_back(mx::random::normal({D, 3 * D}) * init_scale);
        }
    }

    mx::Shape in_shape(graph.input_shape.dims.begin(), graph.input_shape.dims.end());
    mx::array x_in = mx::random::normal(in_shape);

    auto run_conv2d_nchw = [](const mx::array& x, const mx::array& w, int stride, int pad) -> mx::array {
        auto nhwc = mx::transpose(x, {0, 2, 3, 1});
        auto y_nhwc = mx::conv2d(nhwc, w, {stride, stride}, {pad, pad});
        return mx::transpose(y_nhwc, {0, 3, 1, 2});
    };

    std::unordered_map<std::string, mx::array> acts;
    acts.emplace("input", x_in);

    float attn_entropy_sum = 0.0f;
    int attn_count = 0;

    for (auto& node : graph.nodes) {
        mx::array cur = acts.at(node.inputs[0]);
        mx::array out = cur;

        if (node.op == OpType::Conv2D) {
            int S = get_int_param(node, "stride", 1);
            int P = get_int_param(node, "padding", 0);
            out = run_conv2d_nchw(cur, weights[weight_idx[node.id]], S, P);
        } else if (node.op == OpType::Concat) {
            std::vector<mx::array> parts;
            for (const auto& inp : node.inputs) parts.push_back(acts.at(inp));
            out = mx::concatenate(parts, 1);
        } else if (node.op == OpType::FlattenToTokens) {
            if (cur.ndim() == 4) {
                int N = cur.shape(0), C = cur.shape(1), H = cur.shape(2), W = cur.shape(3);
                out = mx::transpose(mx::reshape(cur, {N, C, H * W}), {0, 2, 1});
            }
        } else if (node.op == OpType::GlobalAvgPool) {
            if (cur.ndim() == 4) {
                out = mx::mean(cur, {2, 3});
            }
        } else if (node.op == OpType::TokenSelect) {
            if (cur.ndim() == 3) {
                int B = cur.shape(0), D = cur.shape(2);
                out = mx::squeeze(mx::slice(cur, {0, 0, 0}, {B, 1, D}), 1);
            }
        } else if (node.op == OpType::BatchNorm) {
            auto mean = mx::mean(cur, {0, 2, 3}, true);
            auto var = mx::var(cur, {0, 2, 3}, true);
            out = (cur - mean) / mx::sqrt(var + 1e-5f);
        } else if (node.op == OpType::Linear) {
            out = mx::matmul(cur, weights[weight_idx[node.id]]);
        } else if (node.op == OpType::LayerNorm) {
            auto mean = mx::mean(cur, -1, true);
            auto var = mx::var(cur, -1, true);
            out = (cur - mean) / mx::sqrt(var + 1e-5f);
        } else if (node.op == OpType::ReLU) {
            out = mx::maximum(cur, mx::array(0.0f));
            auto dead = mx::mean(mx::less_equal(out, mx::array(0.0f)));
            mx::eval(dead);
            node.diag.dead_ratio = dead.item<float>();
        } else if (node.op == OpType::GELU) {
            auto c = mx::array(0.7978845608f);
            out = 0.5f * cur * (1.0f + mx::tanh(c * (cur + 0.044715f * mx::power(cur, mx::array(3.0f)))));
        } else if (node.op == OpType::Add) {
            out = cur;
            for (size_t k = 1; k < node.inputs.size(); ++k) out = out + acts.at(node.inputs[k]);
            float scale = get_float_param(node, "scale", 1.0f);
            if (scale != 1.0f) out = out * scale;
            if (node.inputs.size() >= 2) {
                auto norm_a = mx::sqrt(mx::sum(mx::square(cur)));
                auto norm_b = mx::sqrt(mx::sum(mx::square(acts.at(node.inputs[1]))));
                mx::eval(norm_a, norm_b);
                node.diag.residual_ratio = norm_a.item<float>() / (norm_b.item<float>() + 1e-6f);
            }
        } else if (node.op == OpType::WindowAttention) {
            int D = static_cast<int>(cur.shape().back());
            int Seq = static_cast<int>(cur.shape()[1]);
            int heads = get_int_param(node, "num_heads", 4);
            float scale_override = get_float_param(node, "attn_scale", 1.0f / std::sqrt(static_cast<float>(D / std::max(1, heads))));

            auto qkv = mx::matmul(cur, weights[weight_idx[node.id]]);
            auto parts = mx::split(qkv, 3, -1);
            auto logits = mx::matmul(parts[0], mx::swapaxes(parts[1], -1, -2)) * scale_override;
            auto attn = mx::softmax(logits, -1);
            out = mx::matmul(attn, parts[2]);

            auto ent = -mx::sum(attn * mx::log(attn + 1e-9f), -1);
            auto mean_ent = mx::mean(ent) / std::log(static_cast<float>(std::max(2, Seq)));

            auto tok = mx::squeeze(mx::slice(out, {0, 0, 0}, {1, Seq, D}), 0);
            auto norms = mx::sqrt(mx::sum(mx::square(tok), -1, true)) + 1e-6f;
            auto norm_tok = tok / norms;
            auto avg_cos = mx::mean(mx::matmul(norm_tok, mx::transpose(norm_tok)));

            mx::eval(mean_ent, avg_cos);
            node.diag.attn_entropy_norm = mean_ent.item<float>();
            node.diag.token_cos_sim = avg_cos.item<float>();

            attn_entropy_sum += node.diag.attn_entropy_norm;
            attn_count++;
            summary.max_token_cos_sim = std::max(summary.max_token_cos_sim, node.diag.token_cos_sim);
        }

        auto m = mx::mean(out);
        auto v = mx::var(out);
        mx::eval(out, m, v);
        node.diag.evaluated = true;
        node.diag.act_mean = m.item<float>();
        node.diag.act_var = v.item<float>();
        acts.emplace(node.id, out);
    }

    if (!weights.empty()) {
        auto loss_fn = [&](const std::vector<mx::array>& w_list) -> mx::array {
            std::unordered_map<std::string, mx::array> a_map;
            a_map.emplace("input", x_in);
            mx::array last_out = x_in;

            for (const auto& node : graph.nodes) {
                mx::array cur = a_map.at(node.inputs[0]);
                mx::array out = cur;
                if (node.op == OpType::Conv2D) {
                    int S = get_int_param(node, "stride", 1);
                    int P = get_int_param(node, "padding", 0);
                    out = run_conv2d_nchw(cur, w_list[weight_idx.at(node.id)], S, P);
                } else if (node.op == OpType::Concat) {
                    std::vector<mx::array> parts;
                    for (const auto& inp : node.inputs) parts.push_back(a_map.at(inp));
                    out = mx::concatenate(parts, 1);
                } else if (node.op == OpType::FlattenToTokens) {
                    if (cur.ndim() == 4) {
                        int N = cur.shape(0), C = cur.shape(1), H = cur.shape(2), W = cur.shape(3);
                        out = mx::transpose(mx::reshape(cur, {N, C, H * W}), {0, 2, 1});
                    }
                } else if (node.op == OpType::GlobalAvgPool) {
            if (cur.ndim() == 4) {
                out = mx::mean(cur, {2, 3});
            }
        } else if (node.op == OpType::TokenSelect) {
                    if (cur.ndim() == 3) {
                        int B = cur.shape(0), D = cur.shape(2);
                        out = mx::squeeze(mx::slice(cur, {0, 0, 0}, {B, 1, D}), 1);
                    }
                } else if (node.op == OpType::BatchNorm) {
                    auto mean = mx::mean(cur, {0, 2, 3}, true);
                    auto var = mx::var(cur, {0, 2, 3}, true);
                    out = (cur - mean) / mx::sqrt(var + 1e-5f);
                } else if (node.op == OpType::Linear) {
                    out = mx::matmul(cur, w_list[weight_idx.at(node.id)]);
                } else if (node.op == OpType::LayerNorm) {
                    auto mean = mx::mean(cur, -1, true);
                    auto var = mx::var(cur, -1, true);
                    out = (cur - mean) / mx::sqrt(var + 1e-5f);
                } else if (node.op == OpType::ReLU) {
                    out = mx::maximum(cur, mx::array(0.0f));
                } else if (node.op == OpType::GELU) {
                    out = 0.5f * cur * (1.0f + mx::tanh(0.7978845608f * (cur + 0.044715f * mx::power(cur, mx::array(3.0f)))));
                } else if (node.op == OpType::Add) {
                    out = cur;
                    for (size_t k = 1; k < node.inputs.size(); ++k) out = out + a_map.at(node.inputs[k]);
                    float scale = get_float_param(node, "scale", 1.0f);
                    if (scale != 1.0f) out = out * scale;
                } else if (node.op == OpType::WindowAttention) {
                    int D = static_cast<int>(cur.shape().back());
                    int heads = get_int_param(node, "num_heads", 4);
                    float scale_override = get_float_param(node, "attn_scale", 1.0f / std::sqrt(static_cast<float>(D / std::max(1, heads))));
                    auto qkv = mx::matmul(cur, w_list[weight_idx.at(node.id)]);
                    auto parts = mx::split(qkv, 3, -1);
                    auto attn = mx::softmax(mx::matmul(parts[0], mx::swapaxes(parts[1], -1, -2)) * scale_override, -1);
                    out = mx::matmul(attn, parts[2]);
                }
                a_map.emplace(node.id, out);
                last_out = out;
            }
            return mx::sum(last_out) / std::sqrt(static_cast<float>(std::max<size_t>(1, last_out.size())));
        };

        std::vector<int> argnums;
        argnums.reserve(weights.size());
        for (size_t i = 0; i < weights.size(); ++i) argnums.push_back(static_cast<int>(i));
        auto [val, grads] = mx::value_and_grad(loss_fn, argnums)(weights);
        mx::eval(val);
        for (auto& g : grads) mx::eval(g);

        float total_g2 = 0.0f;
        for (auto& node : graph.nodes) {
            auto it = weight_idx.find(node.id);
            if (it != weight_idx.end() && it->second < grads.size()) {
                auto g_norm = mx::sqrt(mx::sum(mx::square(grads[it->second])));
                mx::eval(g_norm);
                node.diag.grad_norm = g_norm.item<float>();
                total_g2 += node.diag.grad_norm * node.diag.grad_norm;
            }
        }
        summary.global_grad_norm = std::sqrt(total_g2);
    }

    if (attn_count > 0) summary.avg_attn_entropy = attn_entropy_sum / attn_count;
    auto t1 = std::chrono::high_resolution_clock::now();
    summary.execution_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return summary;
#endif
}
