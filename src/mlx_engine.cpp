#include "mlx_engine.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <unordered_map>
#include <vector>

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

static std::string get_string_param(const Node& node, const std::string& key, const std::string& default_val) {
    auto it = node.params.find(key);
    if (it != node.params.end() && std::holds_alternative<std::string>(it->second)) {
        return std::get<std::string>(it->second);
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

    std::unordered_map<std::string, TensorShape> shape_by_id;
    shape_by_id["input"] = graph.input_shape;
    for (const auto& node : graph.nodes) {
        shape_by_id[node.id] = node.output_shape;
    }

    std::vector<mx::array> weights;
    std::unordered_map<std::string, std::vector<size_t>> weight_idxs;

    for (const auto& node : graph.nodes) {
        const auto& in_shape = shape_by_id.at(node.inputs[0]);

        if (node.op == OpType::Conv2D) {
            int C_in = static_cast<int>(in_shape.dims[1]);
            int C_out = static_cast<int>(node.output_shape.dims[1]);
            int K = get_int_param(node, "kernel_size", 3);
            int G = std::max(1, get_int_param(node, "groups", 1));
            int c_in_g = std::max(1, C_in / G);
            float init_scale = get_float_param(node, "init_scale", std::sqrt(2.0f / static_cast<float>(c_in_g * K * K)));
            weight_idxs[node.id].push_back(weights.size());
            weights.push_back(mx::random::normal({C_out, K, K, c_in_g}) * init_scale);
        }
        else if (node.op == OpType::ConvTranspose2D) {
            int C_in = static_cast<int>(in_shape.dims[1]);
            int C_out = static_cast<int>(node.output_shape.dims[1]);
            int K = get_int_param(node, "kernel_size", 2);
            int G = std::max(1, get_int_param(node, "groups", 1));
            int c_in_g = std::max(1, C_in / G);
            float init_scale = get_float_param(node, "init_scale", std::sqrt(2.0f / static_cast<float>(c_in_g * K * K)));
            weight_idxs[node.id].push_back(weights.size());
            weights.push_back(mx::random::normal({C_out, K, K, c_in_g}) * init_scale);
        }
        else if (node.op == OpType::PatchMerging) {
            std::string layout = get_string_param(node, "layout", "NCHW");
            int C = (in_shape.dims.size() == 4 && layout == "NCHW")
                        ? static_cast<int>(in_shape.dims[1])
                        : static_cast<int>(in_shape.dims.back());
            int out_c = get_int_param(node, "out_features", 2 * C);
            float init_scale = get_float_param(node, "init_scale", std::sqrt(2.0f / static_cast<float>(4 * C)));
            weight_idxs[node.id].push_back(weights.size());
            weights.push_back(mx::random::normal({4 * C, out_c}) * init_scale);
        }
        else if (node.op == OpType::Linear) {
            int fan_in = static_cast<int>(in_shape.dims.back());
            int out_f = get_int_param(node, "out_features", static_cast<int>(node.output_shape.dims.back()));
            float init_scale = get_float_param(node, "init_scale", std::sqrt(2.0f / static_cast<float>(std::max(1, fan_in))));
            weight_idxs[node.id].push_back(weights.size());
            weights.push_back(mx::random::normal({fan_in, out_f}) * init_scale);
        }
        else if (node.op == OpType::SwiGLU) {
            int in_f = static_cast<int>(in_shape.dims.back());
            int hid_f = get_int_param(node, "hidden_features", in_f * 4);
            int out_f = get_int_param(node, "out_features", in_f);
            float s1 = get_float_param(node, "init_scale", std::sqrt(2.0f / static_cast<float>(std::max(1, in_f))));
            float s2 = get_float_param(node, "init_scale", std::sqrt(2.0f / static_cast<float>(std::max(1, hid_f))));
            weight_idxs[node.id].push_back(weights.size());
            weights.push_back(mx::random::normal({in_f, 2 * hid_f}) * s1);
            weight_idxs[node.id].push_back(weights.size());
            weights.push_back(mx::random::normal({hid_f, out_f}) * s2);
        }
        else if (node.op == OpType::WindowAttention) {
            int D = static_cast<int>(node.output_shape.dims.back());
            int Seq = static_cast<int>(node.output_shape.dims[1]);
            float init_scale = get_float_param(node, "init_scale", std::sqrt(1.0f / static_cast<float>(std::max(1, D))));
            weight_idxs[node.id].push_back(weights.size());
            weights.push_back(mx::random::normal({D, 3 * D}) * init_scale);
            if (get_int_param(node, "use_rpb", 0) != 0) {
                weight_idxs[node.id].push_back(weights.size());
                weights.push_back(mx::random::normal({1, Seq, Seq}) * 0.02f);
            }
        }
    }

    mx::Shape in_shape(graph.input_shape.dims.begin(), graph.input_shape.dims.end());
    mx::array x_in = mx::random::normal(in_shape);

    auto run_conv2d_nchw = [](const mx::array& x, const mx::array& w, int stride, int pad, int dil, int groups) -> mx::array {
        auto nhwc = mx::transpose(x, {0, 2, 3, 1});
        auto y_nhwc = mx::conv2d(nhwc, w, {stride, stride}, {pad, pad}, {dil, dil}, groups);
        return mx::transpose(y_nhwc, {0, 3, 1, 2});
    };

    auto run_conv_transpose2d_nchw = [](const mx::array& x, const mx::array& w, int stride, int pad, int out_pad, int dil, int groups) -> mx::array {
        auto nhwc = mx::transpose(x, {0, 2, 3, 1});
        if (groups <= 1) {
            auto y_nhwc = mx::conv_transpose2d(nhwc, w, {stride, stride}, {pad, pad}, {dil, dil}, {out_pad, out_pad}, 1);
            return mx::transpose(y_nhwc, {0, 3, 1, 2});
        }
        auto x_groups = mx::split(nhwc, groups, -1);
        auto w_groups = mx::split(w, groups, 0);
        std::vector<mx::array> outs;
        outs.reserve(static_cast<size_t>(groups));
        for (int g = 0; g < groups; ++g) {
            outs.push_back(mx::conv_transpose2d(x_groups[g], w_groups[g], {stride, stride}, {pad, pad}, {dil, dil}, {out_pad, out_pad}, 1));
        }
        return mx::transpose(mx::concatenate(outs, -1), {0, 3, 1, 2});
    };

    auto roll_axis = [](const mx::array& x, int shift, int axis) -> mx::array {
        int nd = static_cast<int>(x.ndim());
        if (axis < 0) axis += nd;
        int L = x.shape(axis);
        if (L <= 1) return x;
        int k = ((shift % L) + L) % L;
        if (k == 0) return x;
        int split = L - k;
        mx::Shape start1(static_cast<size_t>(nd), 0);
        mx::Shape stop1 = x.shape();
        start1[axis] = split;
        mx::Shape start2(static_cast<size_t>(nd), 0);
        mx::Shape stop2 = x.shape();
        stop2[axis] = split;
        auto tail = mx::slice(x, start1, stop1);
        auto head = mx::slice(x, start2, stop2);
        return mx::concatenate({tail, head}, axis);
    };

    auto run_cyclic_shift = [&](const mx::array& x, int shift, int H_hint, int W_hint) -> mx::array {
        if (shift == 0) return x;
        if (x.ndim() == 4) {
            auto r1 = roll_axis(x, shift, 2);
            return roll_axis(r1, shift, 3);
        }
        if (x.ndim() == 3) {
            int B = x.shape(0), Seq = x.shape(1), C = x.shape(2);
            int H = H_hint, W = W_hint;
            if (H <= 0 || W <= 0 || H * W != Seq) {
                int s = static_cast<int>(std::round(std::sqrt(static_cast<double>(Seq))));
                if (s * s == Seq) { H = s; W = s; }
            }
            if (H > 1 && W > 1 && H * W == Seq) {
                auto x4 = mx::reshape(x, {B, H, W, C});
                x4 = roll_axis(x4, shift, 1);
                x4 = roll_axis(x4, shift, 2);
                return mx::reshape(x4, {B, Seq, C});
            }
            return roll_axis(x, shift, 1);
        }
        return x;
    };

    auto run_rope = [](const mx::array& x, int num_heads, float theta) -> mx::array {
        if (x.ndim() != 3) return x;
        int B = x.shape(0), Seq = x.shape(1), D = x.shape(2);
        int H = (num_heads > 1 && D % num_heads == 0) ? num_heads : 1;
        int head_dim = D / H;
        int half = head_dim / 2;
        if (half <= 0) return x;

        std::vector<float> cos_v(static_cast<size_t>(Seq * half));
        std::vector<float> sin_v(static_cast<size_t>(Seq * half));
        for (int t = 0; t < Seq; ++t) {
            for (int i = 0; i < half; ++i) {
                float freq = std::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
                float ang = static_cast<float>(t) * freq;
                cos_v[static_cast<size_t>(t * half + i)] = std::cos(ang);
                sin_v[static_cast<size_t>(t * half + i)] = std::sin(ang);
            }
        }
        mx::array cos_a(cos_v.data(), {1, Seq, 1, half});
        mx::array sin_a(sin_v.data(), {1, Seq, 1, half});

        auto xh = mx::reshape(x, {B, Seq, H, head_dim});
        auto x1 = mx::slice(xh, {0, 0, 0, 0}, {B, Seq, H, half});
        auto x2 = mx::slice(xh, {0, 0, 0, half}, {B, Seq, H, 2 * half});
        auto o1 = x1 * cos_a - x2 * sin_a;
        auto o2 = x1 * sin_a + x2 * cos_a;

        mx::array rotated = (2 * half < head_dim)
            ? mx::concatenate({o1, o2, mx::slice(xh, {0, 0, 0, 2 * half}, {B, Seq, H, head_dim})}, -1)
            : mx::concatenate({o1, o2}, -1);
        return mx::reshape(rotated, {B, Seq, D});
    };

    auto run_patch_merging = [](const mx::array& cur, const mx::array& w, const Node& node) -> mx::array {
        std::string layout = get_string_param(node, "layout", "NCHW");
        bool was_3d = (cur.ndim() == 3);
        bool was_nchw = (cur.ndim() == 4 && layout == "NCHW");

        mx::array x4 = cur;
        if (was_3d) {
            int B = cur.shape(0), L = cur.shape(1), C = cur.shape(2);
            int H = get_int_param(node, "H", 0);
            int W = get_int_param(node, "W", 0);
            if (H <= 0 || W <= 0 || H * W != L) {
                int s = static_cast<int>(std::round(std::sqrt(static_cast<double>(L))));
                if (s * s == L) { H = s; W = s; }
                else { H = 1; W = L; }
            }
            x4 = mx::reshape(cur, {B, H, W, C});
        } else if (was_nchw) {
            x4 = mx::transpose(cur, {0, 2, 3, 1});
        }

        int N = x4.shape(0), H = x4.shape(1), W = x4.shape(2), C = x4.shape(3);
        int pad_h = H % 2;
        int pad_w = W % 2;
        if (pad_h || pad_w) {
            x4 = mx::pad(x4, {{0, 0}, {0, pad_h}, {0, pad_w}, {0, 0}});
            H += pad_h;
            W += pad_w;
        }

        auto x0 = mx::slice(x4, {0, 0, 0, 0}, {N, H, W, C}, {1, 2, 2, 1});
        auto x1 = mx::slice(x4, {0, 1, 0, 0}, {N, H, W, C}, {1, 2, 2, 1});
        auto x2 = mx::slice(x4, {0, 0, 1, 0}, {N, H, W, C}, {1, 2, 2, 1});
        auto x3 = mx::slice(x4, {0, 1, 1, 0}, {N, H, W, C}, {1, 2, 2, 1});
        auto merged = mx::concatenate({x0, x1, x2, x3}, -1);

        auto mean = mx::mean(merged, -1, true);
        auto var = mx::var(merged, -1, true);
        auto normed = (merged - mean) / mx::sqrt(var + 1e-5f);
        auto proj = mx::matmul(normed, w);

        if (was_3d) {
            int out_c = proj.shape(3);
            return mx::reshape(proj, {N, (H / 2) * (W / 2), out_c});
        }
        if (was_nchw) {
            return mx::transpose(proj, {0, 3, 1, 2});
        }
        return proj;
    };

    auto eval_node = [&](const Node& node,
                         const std::unordered_map<std::string, mx::array>& a_map,
                         const std::vector<mx::array>& w_list,
                         NodeDiagnostics* diag_out,
                         float* attn_ent_acc,
                         int* attn_cnt_acc,
                         float* max_cos_acc) -> mx::array {
        mx::array cur = a_map.at(node.inputs[0]);
        mx::array out = cur;

        if (node.op == OpType::Conv2D) {
            int S = get_int_param(node, "stride", 1);
            int P = get_int_param(node, "padding", 0);
            int G = std::max(1, get_int_param(node, "groups", 1));
            int Dil = std::max(1, get_int_param(node, "dilation", 1));
            out = run_conv2d_nchw(cur, w_list[weight_idxs.at(node.id)[0]], S, P, Dil, G);
        } else if (node.op == OpType::ConvTranspose2D) {
            int S = get_int_param(node, "stride", 2);
            int P = get_int_param(node, "padding", 0);
            int OP = get_int_param(node, "output_padding", 0);
            int G = std::max(1, get_int_param(node, "groups", 1));
            int Dil = std::max(1, get_int_param(node, "dilation", 1));
            out = run_conv_transpose2d_nchw(cur, w_list[weight_idxs.at(node.id)[0]], S, P, OP, Dil, G);
        } else if (node.op == OpType::PatchMerging) {
            out = run_patch_merging(cur, w_list[weight_idxs.at(node.id)[0]], node);
        } else if (node.op == OpType::Concat) {
            int axis = get_int_param(node, "axis", 1);
            std::vector<mx::array> parts;
            for (const auto& inp : node.inputs) parts.push_back(a_map.at(inp));
            out = mx::concatenate(parts, axis);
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
            if (cur.ndim() == 4) {
                auto mean = mx::mean(cur, {0, 2, 3}, true);
                auto var = mx::var(cur, {0, 2, 3}, true);
                out = (cur - mean) / mx::sqrt(var + 1e-5f);
            } else {
                auto mean = mx::mean(cur, 0, true);
                auto var = mx::var(cur, 0, true);
                out = (cur - mean) / mx::sqrt(var + 1e-5f);
            }
        } else if (node.op == OpType::Linear) {
            out = mx::matmul(cur, w_list[weight_idxs.at(node.id)[0]]);
        } else if (node.op == OpType::LayerNorm) {
            auto mean = mx::mean(cur, -1, true);
            auto var = mx::var(cur, -1, true);
            out = (cur - mean) / mx::sqrt(var + 1e-5f);
        } else if (node.op == OpType::RMSNorm) {
            float eps = get_float_param(node, "eps", 1e-6f);
            auto ms = mx::mean(mx::square(cur), -1, true);
            out = cur / mx::sqrt(ms + eps);
        } else if (node.op == OpType::ReLU) {
            out = mx::maximum(cur, mx::array(0.0f));
            if (diag_out) {
                auto dead = mx::mean(mx::less_equal(out, mx::array(0.0f)));
                mx::eval(dead);
                diag_out->dead_ratio = dead.item<float>();
            }
        } else if (node.op == OpType::GELU) {
            auto c = mx::array(0.7978845608f);
            out = 0.5f * cur * (1.0f + mx::tanh(c * (cur + 0.044715f * mx::power(cur, mx::array(3.0f)))));
        } else if (node.op == OpType::SiLU) {
            out = cur * mx::sigmoid(cur);
        } else if (node.op == OpType::SwiGLU) {
            const auto& w_ids = weight_idxs.at(node.id);
            auto gu = mx::matmul(cur, w_list[w_ids[0]]);
            auto parts = mx::split(gu, 2, -1);
            auto gated = (parts[0] * mx::sigmoid(parts[0])) * parts[1];
            out = mx::matmul(gated, w_list[w_ids[1]]);
        } else if (node.op == OpType::RoPE) {
            int heads = get_int_param(node, "num_heads", 1);
            float theta = get_float_param(node, "rope_theta", 10000.0f);
            out = run_rope(cur, heads, theta);
        } else if (node.op == OpType::CyclicShift) {
            int shift = get_int_param(node, "shift_size", 0);
            int H_h = get_int_param(node, "H", 0);
            int W_h = get_int_param(node, "W", 0);
            out = run_cyclic_shift(cur, shift, H_h, W_h);
        } else if (node.op == OpType::Softmax) {
            out = mx::softmax(cur, -1);
        } else if (node.op == OpType::Add) {
            out = cur;
            for (size_t k = 1; k < node.inputs.size(); ++k) out = out + a_map.at(node.inputs[k]);
            float scale = get_float_param(node, "scale", 1.0f);
            if (scale != 1.0f) out = out * scale;
            if (diag_out && node.inputs.size() >= 2) {
                auto norm_a = mx::sqrt(mx::sum(mx::square(cur)));
                auto norm_b = mx::sqrt(mx::sum(mx::square(a_map.at(node.inputs[1]))));
                mx::eval(norm_a, norm_b);
                diag_out->residual_ratio = norm_a.item<float>() / (norm_b.item<float>() + 1e-6f);
            }
        } else if (node.op == OpType::WindowAttention) {
            int D = static_cast<int>(cur.shape().back());
            int Seq = static_cast<int>(cur.shape()[1]);
            int heads = get_int_param(node, "num_heads", 4);
            int shift = get_int_param(node, "shift_size", 0);
            int use_rope = get_int_param(node, "use_rope", 0);
            float theta = get_float_param(node, "rope_theta", 10000.0f);
            float scale_override = get_float_param(node, "attn_scale", 1.0f / std::sqrt(static_cast<float>(D / std::max(1, heads))));

            mx::array x_attn = (shift != 0) ? run_cyclic_shift(cur, shift, 0, 0) : cur;
            const auto& w_ids = weight_idxs.at(node.id);
            auto qkv = mx::matmul(x_attn, w_list[w_ids[0]]);
            auto parts = mx::split(qkv, 3, -1);
            mx::array q = (use_rope != 0) ? run_rope(parts[0], heads, theta) : parts[0];
            mx::array k = (use_rope != 0) ? run_rope(parts[1], heads, theta) : parts[1];
            auto logits = mx::matmul(q, mx::swapaxes(k, -1, -2)) * scale_override;
            if (w_ids.size() > 1) {
                logits = logits + w_list[w_ids[1]];
            }
            auto attn = mx::softmax(logits, -1);
            out = mx::matmul(attn, parts[2]);
            if (shift != 0) {
                out = run_cyclic_shift(out, -shift, 0, 0);
            }

            if (diag_out) {
                auto ent = -mx::sum(attn * mx::log(attn + 1e-9f), -1);
                auto mean_ent = mx::mean(ent) / std::log(static_cast<float>(std::max(2, Seq)));

                auto tok = mx::squeeze(mx::slice(out, {0, 0, 0}, {1, Seq, D}), 0);
                auto norms = mx::sqrt(mx::sum(mx::square(tok), -1, true)) + 1e-6f;
                auto norm_tok = tok / norms;
                auto avg_cos = mx::mean(mx::matmul(norm_tok, mx::transpose(norm_tok)));

                mx::eval(mean_ent, avg_cos);
                diag_out->attn_entropy_norm = mean_ent.item<float>();
                diag_out->token_cos_sim = avg_cos.item<float>();

                if (attn_ent_acc) *attn_ent_acc += diag_out->attn_entropy_norm;
                if (attn_cnt_acc) *attn_cnt_acc += 1;
                if (max_cos_acc) *max_cos_acc = std::max(*max_cos_acc, diag_out->token_cos_sim);
            }
        }
        return out;
    };

    std::unordered_map<std::string, mx::array> acts;
    acts.emplace("input", x_in);

    float attn_entropy_sum = 0.0f;
    int attn_count = 0;

    for (auto& node : graph.nodes) {
        mx::array out = eval_node(node, acts, weights, &node.diag, &attn_entropy_sum, &attn_count, &summary.max_token_cos_sim);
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
                mx::array out = eval_node(node, a_map, w_list, nullptr, nullptr, nullptr, nullptr);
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
            auto it = weight_idxs.find(node.id);
            if (it != weight_idxs.end() && !it->second.empty()) {
                float node_g2 = 0.0f;
                for (size_t wi : it->second) {
                    if (wi < grads.size()) {
                        auto g_sq = mx::sum(mx::square(grads[wi]));
                        mx::eval(g_sq);
                        node_g2 += g_sq.item<float>();
                    }
                }
                node.diag.grad_norm = std::sqrt(node_g2);
                total_g2 += node_g2;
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
