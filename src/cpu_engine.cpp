#include "cpu_engine.hpp"
#include "mlx_engine.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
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
    if (it != node.params.end()) {
        if (std::holds_alternative<int>(it->second)) return std::get<int>(it->second);
        if (std::holds_alternative<float>(it->second)) return static_cast<int>(std::get<float>(it->second));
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

std::string get_string_param(const Node& node, const std::string& key, const std::string& default_val) {
    auto it = node.params.find(key);
    if (it != node.params.end() && std::holds_alternative<std::string>(it->second)) {
        return std::get<std::string>(it->second);
    }
    return default_val;
}

bool simulate_dtype(std::vector<float>& data, DType dt) {
    bool overflow = false;
    if (dt == DType::FP16) {
        for (float& x : data) {
            float ax = std::fabs(x);
            if (!std::isfinite(x) || ax > 65504.0f) {
                overflow = true;
                x = std::copysign(std::numeric_limits<float>::infinity(), x);
            } else if (ax < 6.0e-8f) {
                x = 0.0f;
            } else {
                uint32_t bits = 0;
                std::memcpy(&bits, &x, sizeof(bits));
                bits &= 0xFFFFE000u; // ~10-bit FP16 mantissa rounding
                std::memcpy(&x, &bits, sizeof(x));
            }
        }
    } else if (dt == DType::BF16) {
        for (float& x : data) {
            uint32_t bits = 0;
            std::memcpy(&bits, &x, sizeof(bits));
            bits &= 0xFFFF0000u; // 7-bit BF16 mantissa truncation
            std::memcpy(&x, &bits, sizeof(x));
        }
    }
    return overflow;
}

void apply_rope_3d(std::vector<float>& data, int64_t B, int64_t Seq, int64_t D, int num_heads, float theta) {
    int64_t H = (num_heads > 1 && D % num_heads == 0) ? num_heads : 1;
    int64_t head_dim = D / H;
    int64_t half = head_dim / 2;
    if (half <= 0) return;
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t t = 0; t < Seq; ++t) {
            for (int64_t h = 0; h < H; ++h) {
                float* ptr = data.data() + (b * Seq + t) * D + h * head_dim;
                for (int64_t i = 0; i < half; ++i) {
                    float freq = std::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
                    float ang = static_cast<float>(t) * freq;
                    float c = std::cos(ang), s = std::sin(ang);
                    float x1 = ptr[i], x2 = ptr[i + half];
                    ptr[i] = x1 * c - x2 * s;
                    ptr[i + half] = x1 * s + x2 * c;
                }
            }
        }
    }
}

CpuTensor apply_cyclic_shift(const CpuTensor& cur, int shift, int H_hint, int W_hint) {
    if (shift == 0) return cur;
    CpuTensor out;
    out.shape = cur.shape;
    out.data.resize(cur.data.size());
    if (cur.shape.size() == 4) {
        int64_t N = cur.shape[0], C = cur.shape[1], H = cur.shape[2], W = cur.shape[3];
        int64_t kh = ((shift % H) + H) % H;
        int64_t kw = ((shift % W) + W) % W;
        for (int64_t n = 0; n < N; ++n)
            for (int64_t c = 0; c < C; ++c)
                for (int64_t h = 0; h < H; ++h) {
                    int64_t sh = (h - kh + H) % H;
                    for (int64_t w = 0; w < W; ++w) {
                        int64_t sw = (w - kw + W) % W;
                        out.data[((n * C + c) * H + h) * W + w] = cur.data[((n * C + c) * H + sh) * W + sw];
                    }
                }
        return out;
    }
    if (cur.shape.size() == 3) {
        int64_t B = cur.shape[0], Seq = cur.shape[1], C = cur.shape[2];
        int64_t H = H_hint, W = W_hint;
        if (H <= 0 || W <= 0 || H * W != Seq) {
            int64_t s = static_cast<int64_t>(std::round(std::sqrt(static_cast<double>(Seq))));
            if (s * s == Seq) { H = s; W = s; }
        }
        if (H > 1 && W > 1 && H * W == Seq) {
            int64_t kh = ((shift % H) + H) % H;
            int64_t kw = ((shift % W) + W) % W;
            for (int64_t b = 0; b < B; ++b)
                for (int64_t h = 0; h < H; ++h) {
                    int64_t sh = (h - kh + H) % H;
                    for (int64_t w = 0; w < W; ++w) {
                        int64_t sw = (w - kw + W) % W;
                        const float* src = cur.data.data() + (b * Seq + sh * W + sw) * C;
                        float* dst = out.data.data() + (b * Seq + h * W + w) * C;
                        std::copy(src, src + C, dst);
                    }
                }
            return out;
        }
        int64_t ks = ((shift % Seq) + Seq) % Seq;
        for (int64_t b = 0; b < B; ++b)
            for (int64_t t = 0; t < Seq; ++t) {
                int64_t st = (t - ks + Seq) % Seq;
                const float* src = cur.data.data() + (b * Seq + st) * C;
                float* dst = out.data.data() + (b * Seq + t) * C;
                std::copy(src, src + C, dst);
            }
        return out;
    }
    return cur;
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

void compute_stats(const std::vector<float>& v, float& mean, float& var, float& max_abs) {
    if (v.empty()) { mean = 0.0f; var = 0.0f; max_abs = 0.0f; return; }
    double sum = 0.0;
    float ma = 0.0f;
    for (float x : v) {
        sum += x;
        float ax = std::fabs(x);
        if (std::isnan(ax) || ax > ma) ma = ax;
    }
    max_abs = ma;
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
            int64_t G = std::max<int64_t>(1, get_int_param(node, "groups", 1));
            int Dil = std::max(1, get_int_param(node, "dilation", 1));

            int64_t K_eff = static_cast<int64_t>(Dil) * (K - 1) + 1;
            int64_t H_out = std::max<int64_t>(1, (H_in + 2 * P - K_eff) / S + 1);
            int64_t W_out = std::max<int64_t>(1, (W_in + 2 * P - K_eff) / S + 1);
            int64_t c_in_g = std::max<int64_t>(1, C_in / G);
            int64_t c_out_g = std::max<int64_t>(1, C_out / G);

            float fan_in = static_cast<float>(c_in_g * K * K);
            float init_scale = get_float_param(node, "init_scale", std::sqrt(2.0f / fan_in));
            auto W = randn({C_out, c_in_g, K, K}, rng, init_scale);

            out.shape = {N, C_out, H_out, W_out};
            out.data.assign(static_cast<size_t>(N * C_out * H_out * W_out), 0.0f);

            for (int64_t n = 0; n < N; ++n) {
                for (int64_t oc = 0; oc < C_out; ++oc) {
                    int64_t grp = std::min(G - 1, oc / c_out_g);
                    for (int64_t oh = 0; oh < H_out; ++oh) {
                        for (int64_t ow = 0; ow < W_out; ++ow) {
                            float acc = 0.0f;
                            for (int64_t icl = 0; icl < c_in_g; ++icl) {
                                int64_t ic = grp * c_in_g + icl;
                                if (ic >= C_in) continue;
                                for (int kh = 0; kh < K; ++kh) {
                                    int64_t ih = oh * S - P + kh * Dil;
                                    if (ih < 0 || ih >= H_in) continue;
                                    for (int kw = 0; kw < K; ++kw) {
                                        int64_t iw = ow * S - P + kw * Dil;
                                        if (iw < 0 || iw >= W_in) continue;
                                        float x_val = cur.data[((n * C_in + ic) * H_in + ih) * W_in + iw];
                                        float w_val = W.data[((oc * c_in_g + icl) * K + kh) * K + kw];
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
        else if (node.op == OpType::ConvTranspose2D) {
            int64_t N = cur.shape[0], C_in = cur.shape[1], H_in = cur.shape[2], W_in = cur.shape[3];
            int64_t C_out = get_int_param(node, "out_channels", static_cast<int>(C_in));
            int K = get_int_param(node, "kernel_size", 2);
            int S = get_int_param(node, "stride", 2);
            int P = get_int_param(node, "padding", 0);
            int OP = get_int_param(node, "output_padding", 0);
            int64_t G = std::max<int64_t>(1, get_int_param(node, "groups", 1));
            int Dil = std::max(1, get_int_param(node, "dilation", 1));

            int64_t H_out = std::max<int64_t>(1, (H_in - 1) * S - 2 * P + static_cast<int64_t>(Dil) * (K - 1) + OP + 1);
            int64_t W_out = std::max<int64_t>(1, (W_in - 1) * S - 2 * P + static_cast<int64_t>(Dil) * (K - 1) + OP + 1);
            int64_t c_in_g = std::max<int64_t>(1, C_in / G);
            int64_t c_out_g = std::max<int64_t>(1, C_out / G);

            float fan_in = static_cast<float>(c_in_g * K * K);
            float init_scale = get_float_param(node, "init_scale", std::sqrt(2.0f / fan_in));
            auto W = randn({C_in, c_out_g, K, K}, rng, init_scale);

            out.shape = {N, C_out, H_out, W_out};
            out.data.assign(static_cast<size_t>(N * C_out * H_out * W_out), 0.0f);

            for (int64_t n = 0; n < N; ++n) {
                for (int64_t ic = 0; ic < C_in; ++ic) {
                    int64_t grp = std::min(G - 1, ic / c_in_g);
                    for (int64_t ih = 0; ih < H_in; ++ih) {
                        for (int64_t iw = 0; iw < W_in; ++iw) {
                            float x_val = cur.data[((n * C_in + ic) * H_in + ih) * W_in + iw];
                            for (int64_t ocl = 0; ocl < c_out_g; ++ocl) {
                                int64_t oc = grp * c_out_g + ocl;
                                if (oc >= C_out) continue;
                                for (int kh = 0; kh < K; ++kh) {
                                    int64_t oh = ih * S - P + kh * Dil;
                                    if (oh < 0 || oh >= H_out) continue;
                                    for (int kw = 0; kw < K; ++kw) {
                                        int64_t ow = iw * S - P + kw * Dil;
                                        if (ow < 0 || ow >= W_out) continue;
                                        float w_val = W.data[((ic * c_out_g + ocl) * K + kh) * K + kw];
                                        out.data[((n * C_out + oc) * H_out + oh) * W_out + ow] += x_val * w_val;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            node.diag.grad_norm = (l2_norm(cur.data) * l2_norm(W.data)) /
                                  std::sqrt(static_cast<float>(std::max<int64_t>(1, out.numel())));
            total_g2 += node.diag.grad_norm * node.diag.grad_norm;
        }
        else if (node.op == OpType::MaxPool2D || node.op == OpType::AvgPool2D) {
            if (cur.shape.size() == 4) {
                int64_t N = cur.shape[0], C = cur.shape[1], H_in = cur.shape[2], W_in = cur.shape[3];
                int K = std::max(1, get_int_param(node, "kernel_size", 2));
                int S = std::max(1, get_int_param(node, "stride", K));
                int P = std::max(0, get_int_param(node, "padding", 0));
                int64_t H_out = std::max<int64_t>(1, (H_in + 2 * P - K) / S + 1);
                int64_t W_out = std::max<int64_t>(1, (W_in + 2 * P - K) / S + 1);
                bool is_max = (node.op == OpType::MaxPool2D);
                out.shape = {N, C, H_out, W_out};
                out.data.assign(static_cast<size_t>(N * C * H_out * W_out), 0.0f);

                for (int64_t n = 0; n < N; ++n) {
                    for (int64_t c = 0; c < C; ++c) {
                        for (int64_t oh = 0; oh < H_out; ++oh) {
                            for (int64_t ow = 0; ow < W_out; ++ow) {
                                float val = is_max ? -1e30f : 0.0f;
                                for (int kh = 0; kh < K; ++kh) {
                                    int64_t ih = oh * S - P + kh;
                                    if (ih < 0 || ih >= H_in) continue;
                                    for (int kw = 0; kw < K; ++kw) {
                                        int64_t iw = ow * S - P + kw;
                                        if (iw < 0 || iw >= W_in) continue;
                                        float x_val = cur.data[((n * C + c) * H_in + ih) * W_in + iw];
                                        if (is_max) val = std::max(val, x_val);
                                        else val += x_val;
                                    }
                                }
                                out.data[((n * C + c) * H_out + oh) * W_out + ow] = is_max ? val : (val / static_cast<float>(K * K));
                            }
                        }
                    }
                }
            }
        }
        else if (node.op == OpType::Upsample) {
            if (cur.shape.size() == 4) {
                int64_t N = cur.shape[0], C = cur.shape[1], H_in = cur.shape[2], W_in = cur.shape[3];
                float sf = get_float_param(node, "scale_factor", 2.0f);
                int64_t H_out = std::max<int64_t>(1, std::min<int64_t>(64, static_cast<int64_t>(std::round(H_in * sf))));
                int64_t W_out = std::max<int64_t>(1, std::min<int64_t>(64, static_cast<int64_t>(std::round(W_in * sf))));
                std::string mode = get_string_param(node, "mode", "nearest");
                out.shape = {N, C, H_out, W_out};
                out.data.resize(static_cast<size_t>(N * C * H_out * W_out));
                for (int64_t n = 0; n < N; ++n) {
                    for (int64_t c = 0; c < C; ++c) {
                        for (int64_t oh = 0; oh < H_out; ++oh) {
                            float fh = (mode == "bilinear" && H_out > 1) ? (static_cast<float>(oh) * (H_in - 1) / (H_out - 1)) : (static_cast<float>(oh * H_in) / H_out);
                            int64_t h0 = std::clamp<int64_t>(static_cast<int64_t>(std::floor(fh)), 0, H_in - 1);
                            int64_t h1 = std::min(h0 + 1, H_in - 1);
                            float wy = (mode == "bilinear") ? (fh - h0) : 0.0f;
                            for (int64_t ow = 0; ow < W_out; ++ow) {
                                float fw = (mode == "bilinear" && W_out > 1) ? (static_cast<float>(ow) * (W_in - 1) / (W_out - 1)) : (static_cast<float>(ow * W_in) / W_out);
                                int64_t w0 = std::clamp<int64_t>(static_cast<int64_t>(std::floor(fw)), 0, W_in - 1);
                                int64_t w1 = std::min(w0 + 1, W_in - 1);
                                float wx = (mode == "bilinear") ? (fw - w0) : 0.0f;
                                float v00 = cur.data[((n * C + c) * H_in + h0) * W_in + w0];
                                float v01 = cur.data[((n * C + c) * H_in + h0) * W_in + w1];
                                float v10 = cur.data[((n * C + c) * H_in + h1) * W_in + w0];
                                float v11 = cur.data[((n * C + c) * H_in + h1) * W_in + w1];
                                float top = v00 * (1.0f - wx) + v01 * wx;
                                float bot = v10 * (1.0f - wx) + v11 * wx;
                                out.data[((n * C + c) * H_out + oh) * W_out + ow] = top * (1.0f - wy) + bot * wy;
                            }
                        }
                    }
                }
            }
        }
        else if (node.op == OpType::Embedding) {
            int64_t V = std::max(1, get_int_param(node, "num_embeddings", 32000));
            int64_t V_sim = std::min<int64_t>(V, 4096);
            int64_t D = std::max(1, get_int_param(node, "embedding_dim", 128));
            float init_scale = get_float_param(node, "init_scale", 1.0f);
            auto W = randn({V_sim, D}, rng, init_scale);
            int64_t n_tok = cur.numel();
            out.shape = cur.shape;
            out.shape.push_back(D);
            out.data.resize(static_cast<size_t>(n_tok * D));
            std::uniform_int_distribution<int64_t> dist(0, V_sim - 1);
            for (int64_t t = 0; t < n_tok; ++t) {
                int64_t id = dist(rng);
                std::copy(W.data.data() + id * D, W.data.data() + (id + 1) * D, out.data.data() + t * D);
            }
            node.diag.grad_norm = l2_norm(out.data) / std::sqrt(static_cast<float>(std::max<int64_t>(1, out.numel())));
            total_g2 += node.diag.grad_norm * node.diag.grad_norm;
        }
        else if (node.op == OpType::PatchMerging) {
            std::string layout = get_string_param(node, "layout", "NCHW");
            bool was_3d = (cur.shape.size() == 3);
            bool was_nchw = (cur.shape.size() == 4 && layout == "NCHW");
            int64_t N = cur.shape[0], H = 1, W = 1, C = cur.shape.back();
            std::vector<float> nhwc;

            if (was_3d) {
                int64_t L = cur.shape[1];
                H = get_int_param(node, "H", 0);
                W = get_int_param(node, "W", 0);
                if (H <= 0 || W <= 0 || H * W != L) {
                    int64_t s = static_cast<int64_t>(std::round(std::sqrt(static_cast<double>(L))));
                    if (s * s == L) { H = s; W = s; } else { H = 1; W = L; }
                }
                nhwc = cur.data;
            } else if (was_nchw) {
                C = cur.shape[1]; H = cur.shape[2]; W = cur.shape[3];
                nhwc.resize(cur.data.size());
                for (int64_t n = 0; n < N; ++n)
                    for (int64_t h = 0; h < H; ++h)
                        for (int64_t w = 0; w < W; ++w)
                            for (int64_t c = 0; c < C; ++c)
                                nhwc[((n * H + h) * W + w) * C + c] = cur.data[((n * C + c) * H + h) * W + w];
            } else {
                H = cur.shape[1]; W = cur.shape[2]; C = cur.shape[3];
                nhwc = cur.data;
            }

            int64_t H_out = std::max<int64_t>(1, (H + 1) / 2);
            int64_t W_out = std::max<int64_t>(1, (W + 1) / 2);
            int64_t D4 = 4 * C;
            int64_t out_c = get_int_param(node, "out_features", static_cast<int>(2 * C));
            int64_t rows = N * H_out * W_out;
            std::vector<float> merged(static_cast<size_t>(rows * D4), 0.0f);

            for (int64_t n = 0; n < N; ++n) {
                for (int64_t r = 0; r < H_out; ++r) {
                    int64_t r0 = std::min(2 * r, H - 1), r1 = std::min(2 * r + 1, H - 1);
                    for (int64_t col = 0; col < W_out; ++col) {
                        int64_t c0 = std::min(2 * col, W - 1), c1 = std::min(2 * col + 1, W - 1);
                        float* dst = merged.data() + ((n * H_out + r) * W_out + col) * D4;
                        const float* p0 = nhwc.data() + ((n * H + r0) * W + c0) * C;
                        const float* p1 = nhwc.data() + ((n * H + r1) * W + c0) * C;
                        const float* p2 = nhwc.data() + ((n * H + r0) * W + c1) * C;
                        const float* p3 = nhwc.data() + ((n * H + r1) * W + c1) * C;
                        std::copy(p0, p0 + C, dst);
                        std::copy(p1, p1 + C, dst + C);
                        std::copy(p2, p2 + C, dst + 2 * C);
                        std::copy(p3, p3 + C, dst + 3 * C);
                        float mean = 0.0f;
                        for (int64_t d = 0; d < D4; ++d) mean += dst[d];
                        mean /= static_cast<float>(D4);
                        float var = 0.0f;
                        for (int64_t d = 0; d < D4; ++d) { float df = dst[d] - mean; var += df * df; }
                        float inv_std = 1.0f / std::sqrt(var / static_cast<float>(D4) + 1e-5f);
                        for (int64_t d = 0; d < D4; ++d) dst[d] = (dst[d] - mean) * inv_std;
                    }
                }
            }

            float init_scale = get_float_param(node, "init_scale", std::sqrt(2.0f / static_cast<float>(D4)));
            auto Wmat = randn({D4, out_c}, rng, init_scale);
            std::vector<float> proj(static_cast<size_t>(rows * out_c));
            matmul_2d(merged.data(), Wmat.data.data(), proj.data(), rows, D4, out_c);

            if (was_3d) {
                out.shape = {N, H_out * W_out, out_c};
                out.data = std::move(proj);
            } else if (was_nchw) {
                out.shape = {N, out_c, H_out, W_out};
                out.data.resize(proj.size());
                for (int64_t n = 0; n < N; ++n)
                    for (int64_t r = 0; r < H_out; ++r)
                        for (int64_t col = 0; col < W_out; ++col)
                            for (int64_t c = 0; c < out_c; ++c)
                                out.data[((n * out_c + c) * H_out + r) * W_out + col] = proj[((n * H_out + r) * W_out + col) * out_c + c];
            } else {
                out.shape = {N, H_out, W_out, out_c};
                out.data = std::move(proj);
            }

            node.diag.grad_norm = (l2_norm(merged) * l2_norm(Wmat.data)) /
                                  std::sqrt(static_cast<float>(std::max<int64_t>(1, out.numel())));
            total_g2 += node.diag.grad_norm * node.diag.grad_norm;
        }
        else if (node.op == OpType::Concat) {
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
        else if (node.op == OpType::Mul) {
            for (size_t k = 1; k < node.inputs.size(); ++k) {
                const auto& rhs = acts.at(node.inputs[k]);
                if (out.shape.size() == 4 && rhs.shape.size() == 2 && out.shape[0] == rhs.shape[0] && out.shape[1] == rhs.shape[1]) {
                    int64_t N = out.shape[0], C = out.shape[1], hw = out.shape[2] * out.shape[3];
                    for (int64_t n = 0; n < N; ++n)
                        for (int64_t c = 0; c < C; ++c) {
                            float g = rhs.data[n * C + c];
                            float* ptr = out.data.data() + (n * C + c) * hw;
                            for (int64_t s = 0; s < hw; ++s) ptr[s] *= g;
                        }
                } else {
                    size_t len = std::min(out.data.size(), rhs.data.size());
                    for (size_t i = 0; i < len; ++i) out.data[i] *= rhs.data[i];
                }
            }
        }
        else if (node.op == OpType::FlattenToTokens) {
            if (cur.shape.size() == 4) {
                int64_t N = cur.shape[0], C = cur.shape[1], H = cur.shape[2], W = cur.shape[3];
                int64_t hw = H * W;
                int64_t seq = std::min<int64_t>(hw, 64);
                out.shape = {N, seq, C};
                out.data.resize(static_cast<size_t>(N * seq * C));
                for (int64_t n = 0; n < N; ++n)
                    for (int64_t s = 0; s < seq; ++s)
                        for (int64_t c = 0; c < C; ++c)
                            out.data[(n * seq + s) * C + c] = cur.data[(n * C + c) * hw + s];
            }
        }
        else if (node.op == OpType::GlobalAvgPool) {
            if (cur.shape.size() == 4) {
                int64_t N = cur.shape[0], C = cur.shape[1], H = cur.shape[2], W = cur.shape[3];
                int64_t hw = std::max<int64_t>(1, H * W);
                out.shape = {N, C};
                out.data.assign(static_cast<size_t>(N * C), 0.0f);
                for (int64_t n = 0; n < N; ++n)
                    for (int64_t c = 0; c < C; ++c) {
                        double sum = 0.0;
                        const float* ptr = cur.data.data() + (n * C + c) * hw;
                        for (int64_t s = 0; s < hw; ++s) sum += ptr[s];
                        out.data[n * C + c] = static_cast<float>(sum / hw);
                    }
            }
        }
        else if (node.op == OpType::TokenSelect) {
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
        else if (node.op == OpType::GroupNorm) {
            float eps = get_float_param(node, "eps", 1e-5f);
            if (cur.shape.size() == 4) {
                int64_t N = cur.shape[0], C = cur.shape[1], hw = cur.shape[2] * cur.shape[3];
                int64_t G = std::clamp<int64_t>(get_int_param(node, "num_groups", 8), 1, C);
                while (G > 1 && (C % G != 0)) --G;
                int64_t cpg = C / G;
                int64_t grp_size = cpg * hw;
                out.shape = cur.shape;
                out.data.resize(cur.data.size());
                for (int64_t n = 0; n < N; ++n) {
                    for (int64_t g = 0; g < G; ++g) {
                        const float* src = cur.data.data() + (n * C + g * cpg) * hw;
                        float* dst = out.data.data() + (n * C + g * cpg) * hw;
                        double sum = 0.0;
                        for (int64_t i = 0; i < grp_size; ++i) sum += src[i];
                        float mean = static_cast<float>(sum / std::max<int64_t>(1, grp_size));
                        double sq = 0.0;
                        for (int64_t i = 0; i < grp_size; ++i) { float d = src[i] - mean; sq += d * d; }
                        float inv_std = 1.0f / std::sqrt(static_cast<float>(sq / std::max<int64_t>(1, grp_size)) + eps);
                        for (int64_t i = 0; i < grp_size; ++i) dst[i] = (src[i] - mean) * inv_std;
                    }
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
        else if (node.op == OpType::RMSNorm) {
            int64_t D = cur.shape.back();
            int64_t rows = cur.numel() / std::max<int64_t>(1, D);
            float eps = get_float_param(node, "eps", 1e-6f);
            out.shape = cur.shape;
            out.data.resize(cur.data.size());
            for (int64_t r = 0; r < rows; ++r) {
                const float* src = cur.data.data() + r * D;
                float* dst = out.data.data() + r * D;
                float ms = 0.0f;
                for (int64_t d = 0; d < D; ++d) ms += src[d] * src[d];
                float inv_rms = 1.0f / std::sqrt(ms / static_cast<float>(D) + eps);
                for (int64_t d = 0; d < D; ++d) dst[d] = src[d] * inv_rms;
            }
        }
        else if (node.op == OpType::GELU) {
            constexpr float c = 0.7978845608f;
            for (auto& v : out.data) {
                v = 0.5f * v * (1.0f + std::tanh(c * (v + 0.044715f * v * v * v)));
            }
        }
        else if (node.op == OpType::SiLU) {
            for (auto& v : out.data) {
                v = v / (1.0f + std::exp(-v));
            }
        }
        else if (node.op == OpType::SwiGLU) {
            int64_t in_f = cur.shape.back();
            int64_t hid_f = get_int_param(node, "hidden_features", static_cast<int>(in_f * 4));
            int64_t out_f = get_int_param(node, "out_features", static_cast<int>(in_f));
            int64_t rows = cur.numel() / std::max<int64_t>(1, in_f);

            float s1 = get_float_param(node, "init_scale", std::sqrt(2.0f / static_cast<float>(std::max<int64_t>(1, in_f))));
            float s2 = get_float_param(node, "init_scale", std::sqrt(2.0f / static_cast<float>(std::max<int64_t>(1, hid_f))));
            auto Wg = randn({in_f, hid_f}, rng, s1);
            auto Wu = randn({in_f, hid_f}, rng, s1);
            auto Wd = randn({hid_f, out_f}, rng, s2);

            std::vector<float> gate(static_cast<size_t>(rows * hid_f));
            std::vector<float> up(static_cast<size_t>(rows * hid_f));
            matmul_2d(cur.data.data(), Wg.data.data(), gate.data(), rows, in_f, hid_f);
            matmul_2d(cur.data.data(), Wu.data.data(), up.data(), rows, in_f, hid_f);
            for (size_t i = 0; i < gate.size(); ++i) {
                float gv = gate[i];
                gate[i] = (gv / (1.0f + std::exp(-gv))) * up[i];
            }

            out.shape = cur.shape;
            out.shape.back() = out_f;
            out.data.resize(static_cast<size_t>(rows * out_f));
            matmul_2d(gate.data(), Wd.data.data(), out.data.data(), rows, hid_f, out_f);

            float g1 = (l2_norm(cur.data) * std::sqrt(l2_norm(Wg.data) * l2_norm(Wg.data) + l2_norm(Wu.data) * l2_norm(Wu.data))) /
                       std::sqrt(static_cast<float>(std::max<int64_t>(1, rows * hid_f)));
            float g2 = (l2_norm(gate) * l2_norm(Wd.data)) /
                       std::sqrt(static_cast<float>(std::max<int64_t>(1, rows * out_f)));
            node.diag.grad_norm = std::sqrt(g1 * g1 + g2 * g2);
            total_g2 += node.diag.grad_norm * node.diag.grad_norm;
        }
        else if (node.op == OpType::RoPE) {
            if (cur.shape.size() == 3) {
                int heads = get_int_param(node, "num_heads", 1);
                float theta = get_float_param(node, "rope_theta", 10000.0f);
                apply_rope_3d(out.data, cur.shape[0], cur.shape[1], cur.shape[2], heads, theta);
            }
        }
        else if (node.op == OpType::CyclicShift) {
            int shift = get_int_param(node, "shift_size", 0);
            int H_h = get_int_param(node, "H", 0);
            int W_h = get_int_param(node, "W", 0);
            out = apply_cyclic_shift(cur, shift, H_h, W_h);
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
            float scale = get_float_param(node, "scale", 1.0f);
            if (scale != 1.0f) {
                for (auto& v : out.data) v *= scale;
            }
        }
        else if (node.op == OpType::WindowAttention) {
            int64_t B = cur.shape[0], Seq = cur.shape[1], D = cur.shape[2];
            int req_heads = std::max(1, get_int_param(node, "num_heads", 4));
            int64_t H = (D % req_heads == 0) ? req_heads : 1;
            int64_t head_dim = D / H;
            int req_kv = std::clamp(get_int_param(node, "num_kv_heads", static_cast<int>(H)), 1, static_cast<int>(H));
            int64_t H_kv = (H % req_kv == 0) ? req_kv : H;
            int64_t kv_dim = H_kv * head_dim;
            int64_t rep = H / H_kv;

            int shift = get_int_param(node, "shift_size", 0);
            int win = get_int_param(node, "window_size", 0);
            int is_causal = get_int_param(node, "is_causal", 0);
            int use_rpb = get_int_param(node, "use_rpb", 0);
            int use_rope = get_int_param(node, "use_rope", 0);
            float theta = get_float_param(node, "rope_theta", 10000.0f);
            float init_scale = get_float_param(node, "init_scale", std::sqrt(1.0f / static_cast<float>(D)));
            float scale = get_float_param(node, "attn_scale", 1.0f / std::sqrt(static_cast<float>(head_dim)));

            CpuTensor x_in_attn = (shift != 0) ? apply_cyclic_shift(cur, shift, 0, 0) : cur;
            int64_t T = (win > 0 && static_cast<int64_t>(win) * win < Seq && Seq % (win * win) == 0) ? (static_cast<int64_t>(win) * win) : Seq;
            int64_t n_win = Seq / T;

            auto Wq = randn({D, D}, rng, init_scale);
            auto Wk = randn({D, kv_dim}, rng, init_scale);
            auto Wv = randn({D, kv_dim}, rng, init_scale);
            auto Wo = randn({D, D}, rng, init_scale);
            auto rpb = use_rpb ? randn({H, T, T}, rng, 0.02f) : CpuTensor{};

            std::vector<float> Q(static_cast<size_t>(B * Seq * D));
            std::vector<float> K(static_cast<size_t>(B * Seq * kv_dim));
            std::vector<float> V(static_cast<size_t>(B * Seq * kv_dim));
            matmul_2d(x_in_attn.data.data(), Wq.data.data(), Q.data(), B * Seq, D, D);
            matmul_2d(x_in_attn.data.data(), Wk.data.data(), K.data(), B * Seq, D, kv_dim);
            matmul_2d(x_in_attn.data.data(), Wv.data.data(), V.data(), B * Seq, D, kv_dim);

            if (use_rope != 0) {
                apply_rope_3d(Q, B * n_win, T, D, static_cast<int>(H), theta);
                apply_rope_3d(K, B * n_win, T, kv_dim, static_cast<int>(H_kv), theta);
            }

            std::vector<float> ctx(static_cast<size_t>(B * Seq * D), 0.0f);
            double norm_ent_sum = 0.0;
            int64_t norm_ent_cnt = 0;

            for (int64_t b = 0; b < B; ++b) {
                for (int64_t w_idx = 0; w_idx < n_win; ++w_idx) {
                    int64_t tok_base = (b * n_win + w_idx) * T;
                    for (int64_t h = 0; h < H; ++h) {
                        int64_t kvh = h / rep;
                        std::vector<float> probs(static_cast<size_t>(T), 0.0f);
                        for (int64_t i = 0; i < T; ++i) {
                            const float* qi = Q.data() + (tok_base + i) * D + h * head_dim;
                            int64_t j_max = (is_causal != 0) ? (i + 1) : T;
                            float max_logit = -1e30f;
                            for (int64_t j = 0; j < j_max; ++j) {
                                const float* kj = K.data() + (tok_base + j) * kv_dim + kvh * head_dim;
                                float dot = 0.0f;
                                for (int64_t d = 0; d < head_dim; ++d) dot += qi[d] * kj[d];
                                float val = dot * scale + (use_rpb ? rpb.data[(h * T + i) * T + j] : 0.0f);
                                probs[static_cast<size_t>(j)] = val;
                                if (val > max_logit) max_logit = val;
                            }
                            double exp_sum = 0.0;
                            for (int64_t j = 0; j < j_max; ++j) {
                                probs[static_cast<size_t>(j)] = std::exp(probs[static_cast<size_t>(j)] - max_logit);
                                exp_sum += probs[static_cast<size_t>(j)];
                            }
                            double row_ent = 0.0;
                            float* dst = ctx.data() + (tok_base + i) * D + h * head_dim;
                            for (int64_t j = 0; j < j_max; ++j) {
                                float p = static_cast<float>(probs[static_cast<size_t>(j)] / (exp_sum + 1e-9));
                                row_ent -= p * std::log(p + 1e-9f);
                                const float* vj = V.data() + (tok_base + j) * kv_dim + kvh * head_dim;
                                for (int64_t d = 0; d < head_dim; ++d) dst[d] += p * vj[d];
                            }
                            if (is_causal == 0 || i > 0) {
                                double denom = std::log(static_cast<double>(std::max<int64_t>(2, j_max)));
                                norm_ent_sum += row_ent / denom;
                                norm_ent_cnt++;
                            }
                        }
                    }
                }
            }

            out.shape = cur.shape;
            out.data.resize(static_cast<size_t>(B * Seq * D));
            matmul_2d(ctx.data(), Wo.data.data(), out.data.data(), B * Seq, D, D);
            if (shift != 0) {
                out = apply_cyclic_shift(out, -shift, 0, 0);
            }

            float norm_ent = (norm_ent_cnt > 0) ? static_cast<float>(norm_ent_sum / norm_ent_cnt) : 1.0f;
            node.diag.attn_entropy_norm = norm_ent;

            std::vector<float> norms(static_cast<size_t>(Seq), 0.0f);
            for (int64_t i = 0; i < Seq; ++i) {
                double sq = 0.0;
                for (int64_t d = 0; d < D; ++d) sq += out.data[i * D + d] * out.data[i * D + d];
                norms[static_cast<size_t>(i)] = static_cast<float>(std::sqrt(sq) + 1e-6);
            }
            double cos_sum = 0.0;
            for (int64_t i = 0; i < Seq; ++i) {
                for (int64_t j = 0; j < Seq; ++j) {
                    double dot = 0.0;
                    for (int64_t d = 0; d < D; ++d) dot += out.data[i * D + d] * out.data[j * D + d];
                    cos_sum += dot / (norms[static_cast<size_t>(i)] * norms[static_cast<size_t>(j)]);
                }
            }
            node.diag.token_cos_sim = static_cast<float>(cos_sum / (Seq * Seq));

            float sat_factor = std::max(0.001f, norm_ent);
            node.diag.grad_norm = sat_factor * l2_norm(out.data) / std::sqrt(static_cast<float>(B * Seq * D));
            total_g2 += node.diag.grad_norm * node.diag.grad_norm;

            attn_entropy_sum += norm_ent;
            attn_count++;
            summary.max_token_cos_sim = std::max(summary.max_token_cos_sim, node.diag.token_cos_sim);
        }

        bool ovf = simulate_dtype(out.data, graph.dtype);
        compute_stats(out.data, node.diag.act_mean, node.diag.act_var, node.diag.max_abs);
        node.diag.fp16_overflow = (graph.dtype == DType::FP16) &&
                                  (ovf || !std::isfinite(node.diag.max_abs) || node.diag.max_abs > 65504.0f || !std::isfinite(node.diag.act_var));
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
        if (n.diag.fp16_overflow) extra = "FP16-OVF!";
        else if (n.diag.dead_ratio > 0.0f) extra = "Dead: " + std::to_string(int(n.diag.dead_ratio * 100)) + "%";
        else if (n.diag.residual_ratio >= 0.0f) extra = "ResRatio: " + std::to_string(n.diag.residual_ratio).substr(0, 4);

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
