#include "cpu_engine.hpp"
#include "mlx_engine.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <unordered_map>
#include <vector>

namespace {

struct CpuTensor {
    std::vector<int64_t> shape;
    std::vector<float> data;

    int64_t numel() const { return static_cast<int64_t>(data.size()); }
};

int get_int_param(const Node& node, const std::string& key, int default_val) {
    auto it = node.params.find(key);
    if (it != node.params.end() && std::holds_alternative<int>(it->second)) {
        return std::get<int>(it->second);
    }
    return default_val;
}

float get_float_param(const Node& node, const std::string& key, float default_val) {
    auto it = node.params.find(key);
    if (it != node.params.end()) {
        if (std::holds_alternative<float>(it->second)) return std::get<float>(it->second);
        if (std::holds_alternative<int>(it->second)) return static_cast<float>(std::get<int>(it->second));
    }
    return default_val;
}

CpuTensor randn(const std::vector<int64_t>& shape, std::mt19937& rng, float scale = 1.0f) {
    int64_t n = 1;
    for (auto d : shape) n *= d;
    CpuTensor t;
    t.shape = shape;
    t.data.resize(static_cast<size_t>(n));
    std::normal_distribution<float> dist(0.0f, scale);
    for (auto& v : t.data) v = dist(rng);
    return t;
}

void compute_mean_var(const std::vector<float>& v, float& mean, float& var) {
    if (v.empty()) { mean = 0.0f; var = 0.0f; return; }
    double sum = 0.0;
    for (float x : v) sum += x;
    mean = static_cast<float>(sum / v.size());
    double sq = 0.0;
    for (float x : v) {
        double d = x - mean;
        sq += d * d;
    }
    var = static_cast<float>(sq / v.size());
}

float l2_norm(const std::vector<float>& v) {
    double sq = 0.0;
    for (float x : v) sq += static_cast<double>(x) * x;
    return static_cast<float>(std::sqrt(sq));
}

void matmul_2d(const float* A, const float* B, float* C, int64_t M, int64_t K, int64_t N) {
    std::fill(C, C + M * N, 0.0f);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t k = 0; k < K; ++k) {
            float a = A[m * K + k];
            const float* b_row = B + k * N;
            float* c_row = C + m * N;
            for (int64_t n = 0; n < N; ++n) {
                c_row[n] += a * b_row[n];
            }
        }
    }
}

} // namespace

DiagnosticSummary CPUEngine::run_diagnostics(ComputeGraph& graph, int seed) {
    auto t0 = std::chrono::high_resolution_clock::now();
    DiagnosticSummary summary;
    summary.backend_name = name();
    summary.ran_on_gpu = false;

    std::mt19937 rng(static_cast<uint32_t>(seed));

    // Cap 4D spatial dims to 32x32 on CPU for fast (<50ms) signal simulation
    std::vector<int64_t> sim_in_dims = graph.input_shape.dims;
    if (sim_in_dims.size() == 4) {
        sim_in_dims[2] = std::min<int64_t>(sim_in_dims[2], 32);
        sim_in_dims[3] = std::min<int64_t>(sim_in_dims[3], 32);
    }

    std::unordered_map<std::string, CpuTensor> acts;
    acts["input"] = randn(sim_in_dims, rng, 1.0f);

    float attn_entropy_sum = 0.0f;
    int attn_count = 0;
    float total_g2 = 0.0f;

    for (auto& node : graph.nodes) {
        const auto& cur = acts.at(node.inputs[0]);
        CpuTensor out = cur;

        if (node.op == OpType::Conv2D) {
            int64_t N = cur.shape[0], C_in = cur.shape[1], H_in = cur.shape[2], W_in = cur.shape[3];
            int64_t C_out = get_int_param(node, "out_channels", static_cast<int>(C_in));
            int K = get_int_param(node, "kernel_size", 3);
            int S = get_int_param(node, "stride", 1);
            int P = get_int_param(node, "padding", 0);

            int64_t H_out = std::max<int64_t>(1, (H_in + 2 * P - K) / S + 1);
            int64_t W_out = std::max<int64_t>(1, (W_in + 2 * P - K) / S + 1);

            float fan_in = static_cast<float>(C_in * K * K);
            float init_scale = get_float_param(node, "init_scale", std::sqrt(2.0f / fan_in));
            auto W = randn({C_out, C_in, K, K}, rng, init_scale);

            out.shape = {N, C_out, H_out, W_out};
            out.data.assign(static_cast<size_t>(N * C_out * H_out * W_out), 0.0f);

            for (int64_t n = 0; n < N; ++n) {
                for (int64_t oc = 0; oc < C_out; ++oc) {
                    for (int64_t oh = 0; oh < H_out; ++oh) {
                        for (int64_t ow = 0; ow < W_out; ++ow) {
                            float acc = 0.0f;
                            for (int64_t ic = 0; ic < C_in; ++ic) {
                                for (int kh = 0; kh < K; ++kh) {
                                    int64_t ih = oh * S - P + kh;
                                    if (ih < 0 || ih >= H_in) continue;
                                    for (int kw = 0; kw < K; ++kw) {
                                        int64_t iw = ow * S - P + kw;
                                        if (iw < 0 || iw >= W_in) continue;
                                        float x_val = cur.data[((n * C_in + ic) * H_in + ih) * W_in + iw];
                                        float w_val = W.data[((oc * C_in + ic) * K + kh) * K + kw];
                                        acc += x_val * w_val;
                                    }
                                }
                            }
                            out.data[((n * C_out + oc) * H_out + oh) * W_out + ow] = acc;
                        }
                    }
                }
            }

            node.diag.grad_norm = (l2_norm(cur.data) * l2_norm(W.data)) /
                                  std::sqrt(static_cast<float>(std::max<int64_t>(1, out.numel())));
            total_g2 += node.diag.grad_norm * node.diag.grad_norm;
        }
        else if (node.op == OpType::Concat) {
            // Concat along axis 1 (channel concat for 4D [N, C, H, W] or seq concat for 3D [B, Seq, D])
            int64_t N = cur.shape[0];
            int64_t sum_c = 0;
            for (const auto& inp : node.inputs) sum_c += acts.at(inp).shape[1];
            out.shape = cur.shape;
            out.shape[1] = sum_c;
            int64_t inner = cur.numel() / std::max<int64_t>(1, N * cur.shape[1]);
            out.data.resize(static_cast<size_t>(N * sum_c * inner));
            for (int64_t n = 0; n < N; ++n) {
                int64_t c_offset = 0;
                for (const auto& inp : node.inputs) {
                    const auto& t = acts.at(inp);
                    int64_t c_len = t.shape[1];
                    const float* src = t.data.data() + n * c_len * inner;
                    float* dst = out.data.data() + (n * sum_c + c_offset) * inner;
                    std::copy(src, src + c_len * inner, dst);
                    c_offset += c_len;
                }
            }
        }
        else if (node.op == OpType::FlattenToTokens) {
            // [N, C, H, W] -> [N, Seq, C] where Seq = min(H*W, 64) on CPU
            if (cur.shape.size() == 4) {
                int64_t N = cur.shape[0], C = cur.shape[1], H = cur.shape[2], W = cur.shape[3];
                int64_t hw = H * W;
                int64_t seq = std::min<int64_t>(hw, 64);
                out.shape = {N, seq, C};
                out.data.resize(static_cast<size_t>(N * seq * C));
                for (int64_t n = 0; n < N; ++n) {
                    for (int64_t s = 0; s < seq; ++s) {
                        for (int64_t c = 0; c < C; ++c) {
                            out.data[(n * seq + s) * C + c] = cur.data[(n * C + c) * hw + s];
                        }
                    }
                }
            }
        }
        else if (node.op == OpType::GlobalAvgPool) {
            // [N, C, H, W] -> [N, C]
            if (cur.shape.size() == 4) {
                int64_t N = cur.shape[0], C = cur.shape[1], H = cur.shape[2], W = cur.shape[3];
                int64_t hw = std::max<int64_t>(1, H * W);
                out.shape = {N, C};
                out.data.assign(static_cast<size_t>(N * C), 0.0f);
                for (int64_t n = 0; n < N; ++n) {
                    for (int64_t c = 0; c < C; ++c) {
                        double sum = 0.0;
                        const float* ptr = cur.data.data() + (n * C + c) * hw;
                        for (int64_t s = 0; s < hw; ++s) sum += ptr[s];
                        out.data[n * C + c] = static_cast<float>(sum / hw);
                    }
                }
            }
        }
        else if (node.op == OpType::TokenSelect) {
            // [B, Seq, D] -> [B, D] (selects token 0 / CLS token)
            if (cur.shape.size() == 3) {
                int64_t B = cur.shape[0], Seq = cur.shape[1], D = cur.shape[2];
                out.shape = {B, D};
                out.data.resize(static_cast<size_t>(B * D));
                for (int64_t b = 0; b < B; ++b) {
                    const float* src = cur.data.data() + (b * Seq + 0) * D;
                    std::copy(src, src + D, out.data.data() + b * D);
                }
            }
        }
        else if (node.op == OpType::BatchNorm) {
            int64_t N = cur.shape[0], C = cur.shape[1];
            int64_t spatial = cur.numel() / std::max<int64_t>(1, N * C);
            out.shape = cur.shape;
            out.data.resize(cur.data.size());
            for (int64_t c = 0; c < C; ++c) {
                double sum = 0.0;
                int64_t count = N * spatial;
                for (int64_t n = 0; n < N; ++n) {
                    const float* ptr = cur.data.data() + (n * C + c) * spatial;
                    for (int64_t s = 0; s < spatial; ++s) sum += ptr[s];
                }
                float mean = static_cast<float>(sum / std::max<int64_t>(1, count));
                double sq = 0.0;
                for (int64_t n = 0; n < N; ++n) {
                    const float* ptr = cur.data.data() + (n * C + c) * spatial;
                    for (int64_t s = 0; s < spatial; ++s) { float d = ptr[s] - mean; sq += d * d; }
                }
                float inv_std = 1.0f / std::sqrt(static_cast<float>(sq / std::max<int64_t>(1, count)) + 1e-5f);
                for (int64_t n = 0; n < N; ++n) {
                    const float* src = cur.data.data() + (n * C + c) * spatial;
                    float* dst = out.data.data() + (n * C + c) * spatial;
                    for (int64_t s = 0; s < spatial; ++s) dst[s] = (src[s] - mean) * inv_std;
                }
            }
        }
        else if (node.op == OpType::Linear) {
            int64_t in_f = cur.shape.back();
            int64_t out_f = get_int_param(node, "out_features", static_cast<int>(in_f));
            int64_t rows = cur.numel() / std::max<int64_t>(1, in_f);
            float init_scale = get_float_param(node, "init_scale", std::sqrt(2.0f / static_cast<float>(in_f)));

            auto W = randn({in_f, out_f}, rng, init_scale);
            out.shape = cur.shape;
            out.shape.back() = out_f;
            out.data.resize(static_cast<size_t>(rows * out_f));
            matmul_2d(cur.data.data(), W.data.data(), out.data.data(), rows, in_f, out_f);

            node.diag.grad_norm = (l2_norm(cur.data) * l2_norm(W.data)) /
                                  std::sqrt(static_cast<float>(std::max<int64_t>(1, rows * out_f)));
            total_g2 += node.diag.grad_norm * node.diag.grad_norm;
        }
        else if (node.op == OpType::LayerNorm) {
            int64_t D = cur.shape.back();
            int64_t rows = cur.numel() / std::max<int64_t>(1, D);
            out.shape = cur.shape;
            out.data.resize(cur.data.size());
            for (int64_t r = 0; r < rows; ++r) {
                const float* src = cur.data.data() + r * D;
                float* dst = out.data.data() + r * D;
                float mean = 0.0f;
                for (int64_t d = 0; d < D; ++d) mean += src[d];
                mean /= static_cast<float>(D);
                float var = 0.0f;
                for (int64_t d = 0; d < D; ++d) { float diff = src[d] - mean; var += diff * diff; }
                var /= static_cast<float>(D);
                float inv_std = 1.0f / std::sqrt(var + 1e-5f);
                for (int64_t d = 0; d < D; ++d) dst[d] = (src[d] - mean) * inv_std;
            }
        }
        else if (node.op == OpType::ReLU) {
            int64_t dead = 0;
            for (auto& v : out.data) {
                if (v <= 0.0f) { v = 0.0f; dead++; }
            }
            node.diag.dead_ratio = static_cast<float>(dead) / std::max<int64_t>(1, out.numel());
        }
        else if (node.op == OpType::GELU) {
            constexpr float c = 0.7978845608f;
            for (auto& v : out.data) {
                v = 0.5f * v * (1.0f + std::tanh(c * (v + 0.044715f * v * v * v)));
            }
        }
        else if (node.op == OpType::Add) {
            for (size_t k = 1; k < node.inputs.size(); ++k) {
                const auto& b = acts.at(node.inputs[k]);
                size_t len = std::min(out.data.size(), b.data.size());
                for (size_t i = 0; i < len; ++i) out.data[i] += b.data[i];
            }
            if (node.inputs.size() >= 2) {
                const auto& b = acts.at(node.inputs[1]);
                node.diag.residual_ratio = l2_norm(cur.data) / (l2_norm(b.data) + 1e-6f);
            }
            // Optional average scaling (e.g. (a + b + c) / 3)
            float scale = get_float_param(node, "scale", 1.0f);
            if (scale != 1.0f) {
                for (auto& v : out.data) v *= scale;
            }
        }
        else if (node.op == OpType::WindowAttention) {
            int64_t Seq = cur.shape[1];
            int64_t D = cur.shape[2];
            int heads = get_int_param(node, "num_heads", 4);
            float init_scale = get_float_param(node, "init_scale", std::sqrt(1.0f / static_cast<float>(D)));
            float scale = get_float_param(node, "attn_scale", 1.0f / std::sqrt(static_cast<float>(D / std::max(1, heads))));

            auto Wq = randn({D, D}, rng, init_scale);
            auto Wk = randn({D, D}, rng, init_scale);
            auto Wv = randn({D, D}, rng, init_scale);

            std::vector<float> Q(Seq * D), K(Seq * D), V(Seq * D);
            matmul_2d(cur.data.data(), Wq.data.data(), Q.data(), Seq, D, D);
            matmul_2d(cur.data.data(), Wk.data.data(), K.data(), Seq, D, D);
            matmul_2d(cur.data.data(), Wv.data.data(), V.data(), Seq, D, D);

            std::vector<float> attn(Seq * Seq, 0.0f);
            double ent_sum = 0.0;
            for (int64_t i = 0; i < Seq; ++i) {
                float max_logit = -1e30f;
                for (int64_t j = 0; j < Seq; ++j) {
                    float dot = 0.0f;
                    for (int64_t d = 0; d < D; ++d) dot += Q[i * D + d] * K[j * D + d];
                    float val = dot * scale;
                    attn[i * Seq + j] = val;
                    if (val > max_logit) max_logit = val;
                }
                double exp_sum = 0.0;
                for (int64_t j = 0; j < Seq; ++j) {
                    attn[i * Seq + j] = std::exp(attn[i * Seq + j] - max_logit);
                    exp_sum += attn[i * Seq + j];
                }
                for (int64_t j = 0; j < Seq; ++j) {
                    float p = static_cast<float>(attn[i * Seq + j] / (exp_sum + 1e-9));
                    attn[i * Seq + j] = p;
                    ent_sum -= p * std::log(p + 1e-9f);
                }
            }

            out.shape = cur.shape;
            out.data.resize(Seq * D);
            matmul_2d(attn.data(), V.data(), out.data.data(), Seq, Seq, D);

            float norm_ent = static_cast<float>((ent_sum / Seq) / std::log(static_cast<double>(std::max<int64_t>(2, Seq))));
            node.diag.attn_entropy_norm = norm_ent;

            std::vector<float> norms(Seq, 0.0f);
            for (int64_t i = 0; i < Seq; ++i) {
                double sq = 0.0;
                for (int64_t d = 0; d < D; ++d) sq += out.data[i * D + d] * out.data[i * D + d];
                norms[i] = static_cast<float>(std::sqrt(sq) + 1e-6);
            }
            double cos_sum = 0.0;
            for (int64_t i = 0; i < Seq; ++i) {
                for (int64_t j = 0; j < Seq; ++j) {
                    double dot = 0.0;
                    for (int64_t d = 0; d < D; ++d) dot += out.data[i * D + d] * out.data[j * D + d];
                    cos_sum += dot / (norms[i] * norms[j]);
                }
            }
            node.diag.token_cos_sim = static_cast<float>(cos_sum / (Seq * Seq));

            float sat_factor = std::max(0.001f, norm_ent);
            node.diag.grad_norm = sat_factor * l2_norm(out.data) / std::sqrt(static_cast<float>(Seq * D));
            total_g2 += node.diag.grad_norm * node.diag.grad_norm;

            attn_entropy_sum += norm_ent;
            attn_count++;
            summary.max_token_cos_sim = std::max(summary.max_token_cos_sim, node.diag.token_cos_sim);
        }

        compute_mean_var(out.data, node.diag.act_mean, node.diag.act_var);
        node.diag.evaluated = true;
        acts[node.id] = std::move(out);
    }

    summary.global_grad_norm = std::sqrt(total_g2);
    if (attn_count > 0) summary.avg_attn_entropy = attn_entropy_sum / attn_count;

    auto t1 = std::chrono::high_resolution_clock::now();
    summary.execution_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return summary;
}

std::unique_ptr<IComputeBackend> BackendFactory::create(BackendType requested) {
    if (requested == BackendType::CPU) {
        return std::make_unique<CPUEngine>();
    }
    if (requested == BackendType::MLX_METAL || requested == BackendType::AUTO) {
        auto mlx = std::make_unique<MLXEngine>();
        if (mlx->is_available()) {
            return mlx;
        }
        if (requested == BackendType::MLX_METAL) {
            std::cerr << "[Warning] MLX Metal requested but unavailable. Falling back to Universal CPU backend.\n";
        }
    }
    return std::make_unique<CPUEngine>();
}

void BackendFactory::print_diagnostics(const ComputeGraph& graph, const DiagnosticSummary& summary) {
    std::cout << "\n=== Signal & Gradient Diagnostics [" << summary.backend_name << " | "
              << std::fixed << std::setprecision(1) << summary.execution_ms << " ms] ===\n";
    std::cout << std::left << std::setw(22) << "Layer"
              << std::setw(12) << "Act Var"
              << std::setw(12) << "Grad Norm"
              << std::setw(14) << "Attn Entropy"
              << std::setw(14) << "Tok CosSim"
              << "Extra\n";
    std::cout << std::string(86, '-') << "\n";

    for (const auto& n : graph.nodes) {
        if (!n.diag.evaluated) continue;
        std::string ent_str = (n.diag.attn_entropy_norm >= 0.0f) ? std::to_string(n.diag.attn_entropy_norm).substr(0, 5) : "-";
        std::string cos_str = (n.diag.token_cos_sim >= 0.0f) ? std::to_string(n.diag.token_cos_sim).substr(0, 5) : "-";
        std::string extra = "";
        if (n.diag.dead_ratio > 0.0f) extra = "Dead: " + std::to_string(int(n.diag.dead_ratio * 100)) + "%";
        if (n.diag.residual_ratio >= 0.0f) extra = "ResRatio: " + std::to_string(n.diag.residual_ratio).substr(0, 4);

        std::cout << std::left << std::setw(22) << n.id
                  << std::setw(12) << std::fixed << std::setprecision(3) << n.diag.act_var;
        if (n.diag.grad_norm >= 0.0f) {
            std::cout << std::setw(12) << std::scientific << std::setprecision(2) << n.diag.grad_norm;
        } else {
            std::cout << std::setw(12) << "-";
        }
        std::cout << std::fixed << std::setw(14) << ent_str
                  << std::setw(14) << cos_str
                  << extra << "\n";
    }
}
