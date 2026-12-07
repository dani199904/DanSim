#include "mlx_engine.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <unordered_map>
#include <vector>

#ifdef DANSIM_HAS_MLX
#include <mlx/mlx.h>
namespace mx = mlx::core;
#endif

static int get_int_param(const Node& node, const std::string& key, int default_val) {
    auto it = node.params.find(key);
    if (it != node.params.end()) {
        if (std::holds_alternative<int>(it->second)) return std::get<int>(it->second);
        if (std::holds_alternative<float>(it->second)) return static_cast<int>(std::get<float>(it->second));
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
    std::mt19937 rng(static_cast<uint32_t>(seed));
    summary.ran_on_gpu = mx::metal::is_available();

    mx::Dtype mx_dt = (graph.dtype == DType::FP16) ? mx::float16
                    : (graph.dtype == DType::BF16) ? mx::bfloat16
                    : mx::float32;
    auto to_dt = [&](const mx::array& a) -> mx::array {
        return (a.dtype() == mx_dt) ? a : mx::astype(a, mx_dt);
    };
    auto scalar_dt = [&](float v) -> mx::array {
        return to_dt(mx::array(v));
    };

    std::unordered_map<std::string, TensorShape> shape_by_id;
    shape_by_id["input"] = graph.input_shape;
    for (const auto& node : graph.nodes) {
        shape_by_id[node.id] = node.output_shape;
    }

    std::vector<mx::array> weights;
    std::unordered_map<std::string, std::vector<size_t>> weight_idxs;
    std::unordered_map<std::string, mx::array> emb_token_ids;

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
            weights.push_back(to_dt(mx::random::normal({C_out, K, K, c_in_g}) * init_scale));
        }
        else if (node.op == OpType::ConvTranspose2D) {
            int C_in = static_cast<int>(in_shape.dims[1]);
            int C_out = static_cast<int>(node.output_shape.dims[1]);
            int K = get_int_param(node, "kernel_size", 2);
            int G = std::max(1, get_int_param(node, "groups", 1));
            int c_in_g = std::max(1, C_in / G);
            float init_scale = get_float_param(node, "init_scale", std::sqrt(2.0f / static_cast<float>(c_in_g * K * K)));
            weight_idxs[node.id].push_back(weights.size());
            weights.push_back(to_dt(mx::random::normal({C_out, K, K, c_in_g}) * init_scale));
        }
        else if (node.op == OpType::Embedding) {
            int V = std::max(1, get_int_param(node, "num_embeddings", 32000));
            int V_sim = std::min(V, 4096);
            int D = std::max(1, get_int_param(node, "embedding_dim", 128));
            float init_scale = get_float_param(node, "init_scale", 1.0f);
            weight_idxs[node.id].push_back(weights.size());
            weights.push_back(to_dt(mx::random::normal({V_sim, D}) * init_scale));

            int64_t n_ids = std::max<int64_t>(1, in_shape.num_elements());
            std::vector<int32_t> id_vec(static_cast<size_t>(n_ids));
            std::uniform_int_distribution<int32_t> dist(0, V_sim - 1);
            for (auto& id : id_vec) id = dist(rng);
            mx::Shape id_sh(in_shape.dims.begin(), in_shape.dims.end());
            emb_token_ids.emplace(node.id, mx::array(id_vec.data(), id_sh, mx::int32));
        }
        else if (node.op == OpType::PatchMerging) {
            std::string layout = get_string_param(node, "layout", "NCHW");
            int C = (in_shape.dims.size() == 4 && layout == "NCHW")
                        ? static_cast<int>(in_shape.dims[1])
                        : static_cast<int>(in_shape.dims.back());
            int out_c = get_int_param(node, "out_features", 2 * C);
            float init_scale = get_float_param(node, "init_scale", std::sqrt(2.0f / static_cast<float>(4 * C)));
            weight_idxs[node.id].push_back(weights.size());
            weights.push_back(to_dt(mx::random::normal({4 * C, out_c}) * init_scale));
        }
        else if (node.op == OpType::Linear) {
            int fan_in = static_cast<int>(in_shape.dims.back());
            int out_f = get_int_param(node, "out_features", static_cast<int>(node.output_shape.dims.back()));
            float init_scale = get_float_param(node, "init_scale", std::sqrt(2.0f / static_cast<float>(std::max(1, fan_in))));
            weight_idxs[node.id].push_back(weights.size());
            weights.push_back(to_dt(mx::random::normal({fan_in, out_f}) * init_scale));
        }
        else if (node.op == OpType::SwiGLU) {
            int in_f = static_cast<int>(in_shape.dims.back());
            int hid_f = get_int_param(node, "hidden_features", in_f * 4);
            int out_f = get_int_param(node, "out_features", in_f);
            float s1 = get_float_param(node, "init_scale", std::sqrt(2.0f / static_cast<float>(std::max(1, in_f))));
            float s2 = get_float_param(node, "init_scale", std::sqrt(2.0f / static_cast<float>(std::max(1, hid_f))));
            weight_idxs[node.id].push_back(weights.size());
            weights.push_back(to_dt(mx::random::normal({in_f, 2 * hid_f}) * s1));
            weight_idxs[node.id].push_back(weights.size());
            weights.push_back(to_dt(mx::random::normal({hid_f, out_f}) * s2));
        }
        else if (node.op == OpType::WindowAttention) {
            int D = static_cast<int>(node.output_shape.dims.back());
            int Seq = static_cast<int>(node.output_shape.dims[1]);
            int req_heads = std::max(1, get_int_param(node, "num_heads", 4));
            int H = (D % req_heads == 0) ? req_heads : 1;
            int head_dim = D / H;
            int req_kv = std::clamp(get_int_param(node, "num_kv_heads", H), 1, H);
            int H_kv = (H % req_kv == 0) ? req_kv : H;
            int kv_dim = H_kv * head_dim;
            int win = get_int_param(node, "window_size", 0);
            int T_win = (win > 0 && win * win < Seq && Seq % (win * win) == 0) ? (win * win) : Seq;

            float init_scale = get_float_param(node, "init_scale", std::sqrt(1.0f / static_cast<float>(std::max(1, D))));
            // 0: W_qkv [D, D + 2*kv_dim], 1: W_o [D, D], optional 2: RPB [1, H, T_win, T_win]
            weight_idxs[node.id].push_back(weights.size());
            weights.push_back(to_dt(mx::random::normal({D, D + 2 * kv_dim}) * init_scale));
            weight_idxs[node.id].push_back(weights.size());
            weights.push_back(to_dt(mx::random::normal({D, D}) * init_scale));
            if (get_int_param(node, "use_rpb", 0) != 0) {
                weight_idxs[node.id].push_back(weights.size());
                weights.push_back(to_dt(mx::random::normal({1, H, T_win, T_win}) * 0.02f));
            }
        }
    }

    mx::Shape in_shape(graph.input_shape.dims.begin(), graph.input_shape.dims.end());
    mx::array x_in = to_dt(mx::random::normal(in_shape));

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

    auto run_pool2d_nchw = [&](const mx::array& x, int K, int S, int P, bool is_max) -> mx::array {
        if (x.ndim() != 4) return x;
        int N = x.shape(0), C = x.shape(1), H = x.shape(2), W = x.shape(3);
        mx::array xp = x;
        if (P > 0) {
            float pval = is_max ? -1e4f : 0.0f;
            xp = mx::pad(x, {{0, 0}, {0, 0}, {P, P}, {P, P}}, scalar_dt(pval));
        }
        int Hp = xp.shape(2), Wp = xp.shape(3);
        int H_out = std::max(1, (Hp - K) / S + 1);
        int W_out = std::max(1, (Wp - K) / S + 1);
        mx::array acc = scalar_dt(0.0f);
        bool first = true;
        for (int kh = 0; kh < K; ++kh) {
            int h_stop = kh + (H_out - 1) * S + 1;
            for (int kw = 0; kw < K; ++kw) {
                int w_stop = kw + (W_out - 1) * S + 1;
                auto sl = mx::slice(xp, {0, 0, kh, kw}, {N, C, h_stop, w_stop}, {1, 1, S, S});
                if (first) {
                    acc = sl;
                    first = false;
                } else {
                    acc = is_max ? mx::maximum(acc, sl) : (acc + sl);
                }
            }
        }
        if (!is_max) {
            acc = acc * scalar_dt(1.0f / static_cast<float>(K * K));
        }
        return acc;
    };

    auto run_upsample_nchw = [&](const mx::array& x, int H_out, int W_out, const std::string& mode) -> mx::array {
        if (x.ndim() != 4) return x;
        int H = x.shape(2), W = x.shape(3);
        if (H_out <= 0) H_out = H;
        if (W_out <= 0) W_out = W;
        if (mode == "bilinear" && H > 1 && W > 1) {
            std::vector<int32_t> h0(static_cast<size_t>(H_out)), h1(static_cast<size_t>(H_out));
            std::vector<float> wh(static_cast<size_t>(H_out));
            for (int i = 0; i < H_out; ++i) {
                float src = (H_out > 1) ? (static_cast<float>(i) * (H - 1) / static_cast<float>(H_out - 1)) : 0.0f;
                int lo = std::clamp(static_cast<int>(std::floor(src)), 0, H - 1);
                int hi = std::min(lo + 1, H - 1);
                h0[static_cast<size_t>(i)] = lo;
                h1[static_cast<size_t>(i)] = hi;
                wh[static_cast<size_t>(i)] = src - static_cast<float>(lo);
            }
            std::vector<int32_t> w0(static_cast<size_t>(W_out)), w1(static_cast<size_t>(W_out));
            std::vector<float> ww(static_cast<size_t>(W_out));
            for (int j = 0; j < W_out; ++j) {
                float src = (W_out > 1) ? (static_cast<float>(j) * (W - 1) / static_cast<float>(W_out - 1)) : 0.0f;
                int lo = std::clamp(static_cast<int>(std::floor(src)), 0, W - 1);
                int hi = std::min(lo + 1, W - 1);
                w0[static_cast<size_t>(j)] = lo;
                w1[static_cast<size_t>(j)] = hi;
                ww[static_cast<size_t>(j)] = src - static_cast<float>(lo);
            }
            mx::array ah0(h0.data(), {H_out}, mx::int32), ah1(h1.data(), {H_out}, mx::int32);
            mx::array aw0(w0.data(), {W_out}, mx::int32), aw1(w1.data(), {W_out}, mx::int32);
            mx::array awh = to_dt(mx::array(wh.data(), {1, 1, H_out, 1}));
            mx::array aww = to_dt(mx::array(ww.data(), {1, 1, 1, W_out}));
            auto t0 = mx::take(x, ah0, 2);
            auto t1 = mx::take(x, ah1, 2);
            auto interp_h = t0 * (scalar_dt(1.0f) - awh) + t1 * awh;
            auto l0 = mx::take(interp_h, aw0, 3);
            auto l1 = mx::take(interp_h, aw1, 3);
            return l0 * (scalar_dt(1.0f) - aww) + l1 * aww;
        }
        std::vector<int32_t> ih(static_cast<size_t>(H_out)), iw(static_cast<size_t>(W_out));
        for (int i = 0; i < H_out; ++i) ih[static_cast<size_t>(i)] = std::min(H - 1, (i * H) / H_out);
        for (int j = 0; j < W_out; ++j) iw[static_cast<size_t>(j)] = std::min(W - 1, (j * W) / W_out);
        auto y_h = mx::take(x, mx::array(ih.data(), {H_out}, mx::int32), 2);
        return mx::take(y_h, mx::array(iw.data(), {W_out}, mx::int32), 3);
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

    auto run_rope_4d = [&](const mx::array& x, float theta) -> mx::array {
        // x: [B, H, T, head_dim]
        int B = x.shape(0), H = x.shape(1), T = x.shape(2), hd = x.shape(3);
        int half = hd / 2;
        if (half <= 0) return x;
        std::vector<float> cos_v(static_cast<size_t>(T * half));
        std::vector<float> sin_v(static_cast<size_t>(T * half));
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < half; ++i) {
                float freq = std::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(hd));
                float ang = static_cast<float>(t) * freq;
                cos_v[static_cast<size_t>(t * half + i)] = std::cos(ang);
                sin_v[static_cast<size_t>(t * half + i)] = std::sin(ang);
            }
        }
        mx::array cos_a = to_dt(mx::array(cos_v.data(), {1, 1, T, half}));
        mx::array sin_a = to_dt(mx::array(sin_v.data(), {1, 1, T, half}));
        auto x1 = mx::slice(x, {0, 0, 0, 0}, {B, H, T, half});
        auto x2 = mx::slice(x, {0, 0, 0, half}, {B, H, T, 2 * half});
        auto o1 = x1 * cos_a - x2 * sin_a;
        auto o2 = x1 * sin_a + x2 * cos_a;
        if (2 * half < hd) {
            return mx::concatenate({o1, o2, mx::slice(x, {0, 0, 0, 2 * half}, {B, H, T, hd})}, -1);
        }
        return mx::concatenate({o1, o2}, -1);
    };

    auto run_rope_3d = [&](const mx::array& x, int num_heads, float theta) -> mx::array {
        if (x.ndim() != 3) return x;
        int B = x.shape(0), Seq = x.shape(1), D = x.shape(2);
        int H = (num_heads > 1 && D % num_heads == 0) ? num_heads : 1;
        int hd = D / H;
        auto x4 = mx::transpose(mx::reshape(x, {B, Seq, H, hd}), {0, 2, 1, 3});
        auto r4 = run_rope_4d(x4, theta);
        return mx::reshape(mx::transpose(r4, {0, 2, 1, 3}), {B, Seq, D});
    };

    auto run_patch_merging = [&](const mx::array& cur, const mx::array& w, const Node& node) -> mx::array {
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
            x4 = mx::pad(x4, {{0, 0}, {0, pad_h}, {0, pad_w}, {0, 0}}, scalar_dt(0.0f));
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
        auto normed = (merged - mean) / mx::sqrt(var + scalar_dt(1e-5f));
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
        } else if (node.op == OpType::MaxPool2D || node.op == OpType::AvgPool2D) {
            int K = std::max(1, get_int_param(node, "kernel_size", 2));
            int S = std::max(1, get_int_param(node, "stride", K));
            int P = std::max(0, get_int_param(node, "padding", 0));
            out = run_pool2d_nchw(cur, K, S, P, node.op == OpType::MaxPool2D);
        } else if (node.op == OpType::Upsample) {
            if (cur.ndim() == 4) {
                float sf = get_float_param(node, "scale_factor", 2.0f);
                int oh = get_int_param(node, "out_h", 0);
                int ow = get_int_param(node, "out_w", 0);
                int H_out = (oh > 0) ? oh : std::max(1, static_cast<int>(std::round(cur.shape(2) * sf)));
                int W_out = (ow > 0) ? ow : std::max(1, static_cast<int>(std::round(cur.shape(3) * sf)));
                std::string mode = get_string_param(node, "mode", "nearest");
                out = run_upsample_nchw(cur, H_out, W_out, mode);
            }
        } else if (node.op == OpType::Embedding) {
            out = mx::take(w_list[weight_idxs.at(node.id)[0]], emb_token_ids.at(node.id), 0);
        } else if (node.op == OpType::PatchMerging) {
            out = run_patch_merging(cur, w_list[weight_idxs.at(node.id)[0]], node);
        } else if (node.op == OpType::Concat) {
            int axis = get_int_param(node, "axis", 1);
            std::vector<mx::array> parts;
            for (const auto& inp : node.inputs) parts.push_back(a_map.at(inp));
            out = mx::concatenate(parts, axis);
        } else if (node.op == OpType::Mul) {
            out = cur;
            for (size_t k = 1; k < node.inputs.size(); ++k) {
                mx::array rhs = a_map.at(node.inputs[k]);
                if (out.ndim() == 4 && rhs.ndim() == 2) {
                    rhs = mx::reshape(rhs, {rhs.shape(0), rhs.shape(1), 1, 1});
                } else if (out.ndim() == 2 && rhs.ndim() == 4) {
                    out = mx::reshape(out, {out.shape(0), out.shape(1), 1, 1});
                }
                out = out * rhs;
            }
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
                out = (cur - mean) / mx::sqrt(var + scalar_dt(1e-5f));
            } else {
                auto mean = mx::mean(cur, 0, true);
                auto var = mx::var(cur, 0, true);
                out = (cur - mean) / mx::sqrt(var + scalar_dt(1e-5f));
            }
        } else if (node.op == OpType::GroupNorm) {
            float eps = get_float_param(node, "eps", 1e-5f);
            if (cur.ndim() == 4) {
                int N = cur.shape(0), C = cur.shape(1), H = cur.shape(2), W = cur.shape(3);
                int req_g = std::clamp(get_int_param(node, "num_groups", 8), 1, C);
                int G = req_g;
                while (G > 1 && (C % G != 0)) --G;
                auto xg = mx::reshape(cur, {N, G, C / G, H, W});
                auto mean = mx::mean(xg, {2, 3, 4}, true);
                auto var = mx::var(xg, {2, 3, 4}, true);
                out = mx::reshape((xg - mean) / mx::sqrt(var + scalar_dt(eps)), {N, C, H, W});
            } else {
                auto mean = mx::mean(cur, -1, true);
                auto var = mx::var(cur, -1, true);
                out = (cur - mean) / mx::sqrt(var + scalar_dt(eps));
            }
        } else if (node.op == OpType::Linear) {
            out = mx::matmul(cur, w_list[weight_idxs.at(node.id)[0]]);
        } else if (node.op == OpType::LayerNorm) {
            auto mean = mx::mean(cur, -1, true);
            auto var = mx::var(cur, -1, true);
            out = (cur - mean) / mx::sqrt(var + scalar_dt(1e-5f));
        } else if (node.op == OpType::RMSNorm) {
            float eps = get_float_param(node, "eps", 1e-6f);
            auto ms = mx::mean(mx::square(cur), -1, true);
            out = cur / mx::sqrt(ms + scalar_dt(eps));
        } else if (node.op == OpType::ReLU) {
            out = mx::maximum(cur, scalar_dt(0.0f));
            if (diag_out) {
                auto dead = mx::astype(mx::mean(mx::less_equal(out, scalar_dt(0.0f))), mx::float32);
                mx::eval(dead);
                diag_out->dead_ratio = dead.item<float>();
            }
        } else if (node.op == OpType::GELU) {
            auto c = scalar_dt(0.7978845608f);
            out = scalar_dt(0.5f) * cur * (scalar_dt(1.0f) + mx::tanh(c * (cur + scalar_dt(0.044715f) * cur * cur * cur)));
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
            out = run_rope_3d(cur, heads, theta);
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
            if (scale != 1.0f) out = out * scalar_dt(scale);
            if (diag_out && node.inputs.size() >= 2) {
                auto a_f32 = mx::astype(cur, mx::float32);
                auto b_f32 = mx::astype(a_map.at(node.inputs[1]), mx::float32);
                auto norm_a = mx::sqrt(mx::sum(mx::square(a_f32)));
                auto norm_b = mx::sqrt(mx::sum(mx::square(b_f32)));
                mx::eval(norm_a, norm_b);
                diag_out->residual_ratio = norm_a.item<float>() / (norm_b.item<float>() + 1e-6f);
            }
        } else if (node.op == OpType::WindowAttention) {
            int B = cur.shape(0), Seq = cur.shape(1), D = cur.shape(2);
            int req_heads = std::max(1, get_int_param(node, "num_heads", 4));
            int H = (D % req_heads == 0) ? req_heads : 1;
            int head_dim = D / H;
            int req_kv = std::clamp(get_int_param(node, "num_kv_heads", H), 1, H);
            int H_kv = (H % req_kv == 0) ? req_kv : H;
            int kv_dim = H_kv * head_dim;

            int shift = get_int_param(node, "shift_size", 0);
            int win = get_int_param(node, "window_size", 0);
            int is_causal = get_int_param(node, "is_causal", 0);
            int use_rope = get_int_param(node, "use_rope", 0);
            float theta = get_float_param(node, "rope_theta", 10000.0f);
            float scale_override = get_float_param(node, "attn_scale", 1.0f / std::sqrt(static_cast<float>(head_dim)));

            mx::array x_attn = (shift != 0) ? run_cyclic_shift(cur, shift, 0, 0) : cur;
            int T = Seq;
            int B_eff = B;
            if (win > 0 && win * win < Seq && Seq % (win * win) == 0) {
                T = win * win;
                B_eff = B * (Seq / T);
                x_attn = mx::reshape(x_attn, {B_eff, T, D});
            }

            const auto& w_ids = weight_idxs.at(node.id);
            auto qkv = mx::matmul(x_attn, w_list[w_ids[0]]);
            auto q_flat = mx::slice(qkv, {0, 0, 0}, {B_eff, T, D});
            auto k_flat = mx::slice(qkv, {0, 0, D}, {B_eff, T, D + kv_dim});
            auto v_flat = mx::slice(qkv, {0, 0, D + kv_dim}, {B_eff, T, D + 2 * kv_dim});

            auto q = mx::transpose(mx::reshape(q_flat, {B_eff, T, H, head_dim}), {0, 2, 1, 3});
            auto k = mx::transpose(mx::reshape(k_flat, {B_eff, T, H_kv, head_dim}), {0, 2, 1, 3});
            auto v = mx::transpose(mx::reshape(v_flat, {B_eff, T, H_kv, head_dim}), {0, 2, 1, 3});

            if (use_rope != 0) {
                q = run_rope_4d(q, theta);
                k = run_rope_4d(k, theta);
            }

            if (H_kv < H) {
                int rep = H / H_kv;
                k = mx::reshape(mx::broadcast_to(mx::reshape(k, {B_eff, H_kv, 1, T, head_dim}), {B_eff, H_kv, rep, T, head_dim}), {B_eff, H, T, head_dim});
                v = mx::reshape(mx::broadcast_to(mx::reshape(v, {B_eff, H_kv, 1, T, head_dim}), {B_eff, H_kv, rep, T, head_dim}), {B_eff, H, T, head_dim});
            }

            auto logits = mx::matmul(q, mx::swapaxes(k, -1, -2)) * scalar_dt(scale_override);
            if (w_ids.size() > 2) {
                logits = logits + w_list[w_ids[2]];
            }
            if (is_causal != 0 && T > 1) {
                std::vector<float> mask_v(static_cast<size_t>(T * T), 0.0f);
                for (int i = 0; i < T; ++i) {
                    for (int j = i + 1; j < T; ++j) mask_v[static_cast<size_t>(i * T + j)] = -1e4f;
                }
                logits = logits + to_dt(mx::array(mask_v.data(), {1, 1, T, T}));
            }

            auto attn = mx::softmax(logits, -1);
            auto ctx = mx::matmul(attn, v); // [B_eff, H, T, head_dim]
            auto ctx_merged = mx::reshape(mx::transpose(ctx, {0, 2, 1, 3}), {B_eff, T, D});
            out = mx::matmul(ctx_merged, w_list[w_ids[1]]);
            if (B_eff != B) {
                out = mx::reshape(out, {B, Seq, D});
            }
            if (shift != 0) {
                out = run_cyclic_shift(out, -shift, 0, 0);
            }

            if (diag_out) {
                auto attn_f32 = mx::astype(attn, mx::float32);
                auto ent = -mx::sum(attn_f32 * mx::log(attn_f32 + 1e-9f), -1); // [B_eff, H, T]
                mx::array mean_ent = mx::array(0.0f);
                if (is_causal != 0 && T > 1) {
                    std::vector<float> inv_log(static_cast<size_t>(T - 1));
                    for (int i = 1; i < T; ++i) inv_log[static_cast<size_t>(i - 1)] = 1.0f / std::log(static_cast<float>(i + 1));
                    auto ent_tail = mx::slice(ent, {0, 0, 1}, {B_eff, H, T});
                    mean_ent = mx::mean(ent_tail * mx::array(inv_log.data(), {1, 1, T - 1}));
                } else {
                    mean_ent = mx::mean(ent) / std::log(static_cast<float>(std::max(2, T)));
                }

                auto out_f32 = mx::astype(out, mx::float32);
                auto tok = mx::squeeze(mx::slice(out_f32, {0, 0, 0}, {1, Seq, D}), 0);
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
        auto out_f32 = mx::astype(out, mx::float32);
        auto m = mx::mean(out_f32);
        auto v = mx::var(out_f32);
        auto ma = mx::max(mx::abs(out_f32));
        mx::eval(out, m, v, ma);
        node.diag.evaluated = true;
        node.diag.act_mean = m.item<float>();
        node.diag.act_var = v.item<float>();
        node.diag.max_abs = ma.item<float>();
        node.diag.fp16_overflow = (graph.dtype == DType::FP16) &&
                                  (!std::isfinite(node.diag.max_abs) || node.diag.max_abs > 65504.0f || !std::isfinite(node.diag.act_var));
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
            auto last_f32 = mx::astype(last_out, mx::float32);
            return mx::sum(last_f32) / std::sqrt(static_cast<float>(std::max<size_t>(1, last_out.size())));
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
                        auto g_f32 = mx::astype(grads[wi], mx::float32);
                        auto g_sq = mx::sum(mx::square(g_f32));
                        mx::eval(g_sq);
                        node_g2 += g_sq.item<float>();
                    }
                }
                node.diag.grad_norm = std::sqrt(node_g2);
                if (std::isfinite(node_g2)) total_g2 += node_g2;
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
