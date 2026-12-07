#include "symbolic_engine.hpp"
#include <nlohmann/json.hpp>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <queue>
#include <stdexcept>
#include <algorithm>

using json = nlohmann::json;

static OpType parse_op(const std::string& op_str) {
    if (op_str == "Conv2D" || op_str == "Conv2d") return OpType::Conv2D;
    if (op_str == "ConvTranspose2D" || op_str == "ConvTranspose2d") return OpType::ConvTranspose2D;
    if (op_str == "Linear") return OpType::Linear;
    if (op_str == "ReLU") return OpType::ReLU;
    if (op_str == "GELU") return OpType::GELU;
    if (op_str == "SiLU") return OpType::SiLU;
    if (op_str == "BatchNorm") return OpType::BatchNorm;
    if (op_str == "LayerNorm") return OpType::LayerNorm;
    if (op_str == "RMSNorm") return OpType::RMSNorm;
    if (op_str == "Add") return OpType::Add;
    if (op_str == "Concat") return OpType::Concat;
    if (op_str == "FlattenToTokens") return OpType::FlattenToTokens;
    if (op_str == "TokenSelect") return OpType::TokenSelect;
    if (op_str == "GlobalAvgPool") return OpType::GlobalAvgPool;
    if (op_str == "PatchMerging") return OpType::PatchMerging;
    if (op_str == "SwiGLU") return OpType::SwiGLU;
    if (op_str == "RoPE") return OpType::RoPE;
    if (op_str == "CyclicShift" || op_str == "Roll") return OpType::CyclicShift;
    if (op_str == "MatMul") return OpType::MatMul;
    if (op_str == "Softmax") return OpType::Softmax;
    if (op_str == "WindowAttention" || op_str == "MultiHeadAttention") return OpType::WindowAttention;
    throw std::runtime_error("Unsupported OpType: " + op_str);
}

static int get_int_param(const Node& node, const std::string& key, int default_val) {
    auto it = node.params.find(key);
    if (it != node.params.end() && std::holds_alternative<int>(it->second)) {
        return std::get<int>(it->second);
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

ComputeGraph SymbolicEngine::load_from_json(const std::string& filepath) {
    std::ifstream file(filepath);
    if (!file.is_open()) throw std::runtime_error("Cannot open file: " + filepath);

    json j;
    file >> j;

    ComputeGraph graph;
    graph.model_name = j.value("model_name", "UnnamedModel");
    graph.input_shape.dims = j.at("input_shape").get<std::vector<int64_t>>();

    for (const auto& jnode : j.at("nodes")) {
        Node node;
        node.id = jnode.at("id").get<std::string>();
        node.op = parse_op(jnode.at("op").get<std::string>());
        node.inputs = jnode.at("inputs").get<std::vector<std::string>>();

        if (jnode.contains("params")) {
            for (auto& [k, v] : jnode["params"].items()) {
                if (v.is_boolean()) node.params[k] = v.get<bool>() ? 1 : 0;
                else if (v.is_number_integer()) node.params[k] = v.get<int>();
                else if (v.is_number_float()) node.params[k] = v.get<float>();
                else if (v.is_string()) node.params[k] = v.get<std::string>();
            }
        }
        graph.nodes.push_back(std::move(node));
    }

    topological_sort(graph);
    return graph;
}

void SymbolicEngine::topological_sort(ComputeGraph& graph) {
    std::unordered_map<std::string, size_t> id_to_idx;
    for (size_t i = 0; i < graph.nodes.size(); ++i) id_to_idx[graph.nodes[i].id] = i;

    std::vector<int> in_degree(graph.nodes.size(), 0);
    std::vector<std::vector<size_t>> adj(graph.nodes.size());

    for (size_t i = 0; i < graph.nodes.size(); ++i) {
        for (const auto& inp : graph.nodes[i].inputs) {
            if (inp == "input") continue;
            auto it = id_to_idx.find(inp);
            if (it == id_to_idx.end()) throw std::runtime_error("Unknown input node: " + inp);
            adj[it->second].push_back(i);
            in_degree[i]++;
        }
    }

    std::queue<size_t> q;
    for (size_t i = 0; i < graph.nodes.size(); ++i) {
        if (in_degree[i] == 0) q.push(i);
    }

    std::vector<Node> sorted_nodes;
    sorted_nodes.reserve(graph.nodes.size());
    while (!q.empty()) {
        size_t u = q.front(); q.pop();
        sorted_nodes.push_back(std::move(graph.nodes[u]));
        for (size_t v : adj[u]) {
            if (--in_degree[v] == 0) q.push(v);
        }
    }

    if (sorted_nodes.size() != graph.nodes.size()) {
        throw std::runtime_error("Cycle detected in architecture graph.");
    }
    graph.nodes = std::move(sorted_nodes);
}

SymbolicReport SymbolicEngine::analyze(ComputeGraph& graph, int dtype_bytes) {
    std::unordered_map<std::string, TensorShape> shape_map;
    shape_map["input"] = graph.input_shape;

    std::unordered_map<std::string, size_t> last_use;
    for (size_t i = 0; i < graph.nodes.size(); ++i) {
        for (const auto& inp : graph.nodes[i].inputs) last_use[inp] = i;
    }

    SymbolicReport report;
    int64_t total_memory_traffic = 0;
    int64_t live_bytes = graph.input_shape.num_elements() * dtype_bytes;
    report.peak_activation_bytes = live_bytes;

    for (size_t idx = 0; idx < graph.nodes.size(); ++idx) {
        auto& node = graph.nodes[idx];
        const auto& in_shape = shape_map.at(node.inputs[0]);
        int64_t bytes_moved = 0;

        if (node.op == OpType::Conv2D) {
            int64_t N = in_shape.dims[0], C_in = in_shape.dims[1];
            int64_t H_in = in_shape.dims[2], W_in = in_shape.dims[3];
            int C_out = get_int_param(node, "out_channels", static_cast<int>(C_in));
            int K = get_int_param(node, "kernel_size", 3);
            int S = get_int_param(node, "stride", 1);
            int P = get_int_param(node, "padding", 0);
            int G = std::max(1, get_int_param(node, "groups", 1));
            int Dil = std::max(1, get_int_param(node, "dilation", 1));

            int64_t K_eff = static_cast<int64_t>(Dil) * (K - 1) + 1;
            int64_t H_out = std::max<int64_t>(1, (H_in + 2 * P - K_eff) / S + 1);
            int64_t W_out = std::max<int64_t>(1, (W_in + 2 * P - K_eff) / S + 1);
            int64_t c_in_g = std::max<int64_t>(1, C_in / G);

            node.output_shape.dims = {N, C_out, H_out, W_out};
            node.param_count = (C_out * c_in_g * K * K) + C_out;
            node.flops = 2LL * N * C_out * H_out * W_out * c_in_g * K * K;
            node.activation_bytes = node.output_shape.num_elements() * dtype_bytes;
            bytes_moved = (in_shape.num_elements() + node.param_count + node.output_shape.num_elements()) * dtype_bytes;
        }
        else if (node.op == OpType::ConvTranspose2D) {
            int64_t N = in_shape.dims[0], C_in = in_shape.dims[1];
            int64_t H_in = in_shape.dims[2], W_in = in_shape.dims[3];
            int C_out = get_int_param(node, "out_channels", static_cast<int>(C_in));
            int K = get_int_param(node, "kernel_size", 2);
            int S = get_int_param(node, "stride", 2);
            int P = get_int_param(node, "padding", 0);
            int OP = get_int_param(node, "output_padding", 0);
            int G = std::max(1, get_int_param(node, "groups", 1));
            int Dil = std::max(1, get_int_param(node, "dilation", 1));

            int64_t H_out = std::max<int64_t>(1, (H_in - 1) * S - 2 * P + static_cast<int64_t>(Dil) * (K - 1) + OP + 1);
            int64_t W_out = std::max<int64_t>(1, (W_in - 1) * S - 2 * P + static_cast<int64_t>(Dil) * (K - 1) + OP + 1);
            int64_t c_out_g = std::max<int64_t>(1, C_out / G);

            node.output_shape.dims = {N, C_out, H_out, W_out};
            node.param_count = (C_in * c_out_g * K * K) + C_out;
            node.flops = 2LL * N * H_in * W_in * C_in * c_out_g * K * K;
            node.activation_bytes = node.output_shape.num_elements() * dtype_bytes;
            bytes_moved = (in_shape.num_elements() + node.param_count + node.output_shape.num_elements()) * dtype_bytes;
        }
        else if (node.op == OpType::PatchMerging) {
            int64_t C = 1, tokens_out = 1, out_c = 1;
            if (in_shape.dims.size() == 3) {
                int64_t B = in_shape.dims[0], L = in_shape.dims[1];
                C = in_shape.dims[2];
                int H = get_int_param(node, "H", 0);
                int W = get_int_param(node, "W", 0);
                if (H <= 0 || W <= 0 || static_cast<int64_t>(H) * W != L) {
                    int s = static_cast<int>(std::round(std::sqrt(static_cast<double>(L))));
                    if (static_cast<int64_t>(s) * s == L) { H = s; W = s; }
                    else { H = 2; W = static_cast<int>(std::max<int64_t>(2, (L + 1) / 2)); }
                }
                int64_t H_out = std::max<int64_t>(1, (H + 1) / 2);
                int64_t W_out = std::max<int64_t>(1, (W + 1) / 2);
                out_c = get_int_param(node, "out_features", static_cast<int>(2 * C));
                node.output_shape.dims = {B, H_out * W_out, out_c};
                tokens_out = B * H_out * W_out;
            } else if (in_shape.dims.size() == 4) {
                std::string layout = get_string_param(node, "layout", "NCHW");
                if (layout == "NHWC") {
                    int64_t N = in_shape.dims[0], H = in_shape.dims[1], W = in_shape.dims[2];
                    C = in_shape.dims[3];
                    int64_t H_out = std::max<int64_t>(1, (H + 1) / 2);
                    int64_t W_out = std::max<int64_t>(1, (W + 1) / 2);
                    out_c = get_int_param(node, "out_features", static_cast<int>(2 * C));
                    node.output_shape.dims = {N, H_out, W_out, out_c};
                    tokens_out = N * H_out * W_out;
                } else {
                    int64_t N = in_shape.dims[0];
                    C = in_shape.dims[1];
                    int64_t H = in_shape.dims[2], W = in_shape.dims[3];
                    int64_t H_out = std::max<int64_t>(1, (H + 1) / 2);
                    int64_t W_out = std::max<int64_t>(1, (W + 1) / 2);
                    out_c = get_int_param(node, "out_features", static_cast<int>(2 * C));
                    node.output_shape.dims = {N, out_c, H_out, W_out};
                    tokens_out = N * H_out * W_out;
                }
            } else {
                node.output_shape = in_shape;
                C = in_shape.dims.back();
                out_c = get_int_param(node, "out_features", static_cast<int>(2 * C));
                node.output_shape.dims.back() = out_c;
                tokens_out = in_shape.num_elements() / std::max<int64_t>(1, C);
            }
            node.param_count = (4LL * C * out_c) + (8LL * C);
            node.flops = 2LL * tokens_out * (4LL * C) * out_c + 5LL * tokens_out * (4LL * C);
            node.activation_bytes = node.output_shape.num_elements() * dtype_bytes;
            bytes_moved = (in_shape.num_elements() + node.param_count + node.output_shape.num_elements()) * dtype_bytes;
        }
        else if (node.op == OpType::Concat) {
            int axis = get_int_param(node, "axis", 1);
            node.output_shape = in_shape;
            int64_t sum_dim = 0;
            int64_t total_in_elems = 0;
            for (const auto& inp : node.inputs) {
                const auto& s = shape_map.at(inp);
                if (axis < static_cast<int>(s.dims.size())) sum_dim += s.dims[axis];
                total_in_elems += s.num_elements();
            }
            if (axis < static_cast<int>(node.output_shape.dims.size())) {
                node.output_shape.dims[axis] = sum_dim;
            }
            node.param_count = 0;
            node.flops = 0;
            node.activation_bytes = node.output_shape.num_elements() * dtype_bytes;
            bytes_moved = (total_in_elems + node.output_shape.num_elements()) * dtype_bytes;
        }
        else if (node.op == OpType::FlattenToTokens) {
            // [N, C, H, W] -> [N, H*W, C]
            if (in_shape.dims.size() == 4) {
                node.output_shape.dims = {in_shape.dims[0], in_shape.dims[2] * in_shape.dims[3], in_shape.dims[1]};
            } else {
                node.output_shape = in_shape;
            }
            node.param_count = 0;
            node.flops = 0;
            node.activation_bytes = node.output_shape.num_elements() * dtype_bytes;
            bytes_moved = node.activation_bytes * 2;
        }
        else if (node.op == OpType::GlobalAvgPool) {
            // [N, C, H, W] -> [N, C]
            if (in_shape.dims.size() == 4) {
                node.output_shape.dims = {in_shape.dims[0], in_shape.dims[1]};
            } else {
                node.output_shape = in_shape;
            }
            node.param_count = 0;
            node.flops = in_shape.num_elements();
            node.activation_bytes = node.output_shape.num_elements() * dtype_bytes;
            bytes_moved = (in_shape.num_elements() + node.output_shape.num_elements()) * dtype_bytes;
        }
        else if (node.op == OpType::TokenSelect) {
            // [B, Seq, D] -> [B, D]
            if (in_shape.dims.size() == 3) {
                node.output_shape.dims = {in_shape.dims[0], in_shape.dims[2]};
            } else {
                node.output_shape = in_shape;
            }
            node.param_count = 0;
            node.flops = 0;
            node.activation_bytes = node.output_shape.num_elements() * dtype_bytes;
            bytes_moved = node.activation_bytes * 2;
        }
        else if (node.op == OpType::Linear) {
            int64_t in_f = in_shape.dims.back();
            int out_f = get_int_param(node, "out_features", static_cast<int>(in_f));
            int64_t tokens = in_shape.num_elements() / std::max<int64_t>(1, in_f);

            node.output_shape = in_shape;
            node.output_shape.dims.back() = out_f;
            node.param_count = (in_f * out_f) + out_f;
            node.flops = 2LL * tokens * in_f * out_f;
            node.activation_bytes = node.output_shape.num_elements() * dtype_bytes;
            bytes_moved = (in_shape.num_elements() + node.param_count + node.output_shape.num_elements()) * dtype_bytes;
        }
        else if (node.op == OpType::SwiGLU) {
            int64_t in_f = in_shape.dims.back();
            int64_t hid_f = get_int_param(node, "hidden_features", static_cast<int>(in_f * 4));
            int64_t out_f = get_int_param(node, "out_features", static_cast<int>(in_f));
            int64_t tokens = in_shape.num_elements() / std::max<int64_t>(1, in_f);

            node.output_shape = in_shape;
            node.output_shape.dims.back() = out_f;
            node.param_count = 2LL * in_f * hid_f + hid_f * out_f;
            node.flops = 2LL * tokens * (2LL * in_f * hid_f + hid_f * out_f) + 5LL * tokens * hid_f;
            node.activation_bytes = node.output_shape.num_elements() * dtype_bytes;
            bytes_moved = (in_shape.num_elements() + node.param_count + node.output_shape.num_elements() + 2LL * tokens * hid_f) * dtype_bytes;
        }
        else if (node.op == OpType::WindowAttention) {
            int64_t B = in_shape.dims[0];
            int64_t Seq = in_shape.dims[1];
            int64_t D = in_shape.dims[2];
            int heads = std::max(1, get_int_param(node, "num_heads", 4));
            int use_rpb = get_int_param(node, "use_rpb", 0);
            int win = std::max(1, get_int_param(node, "window_size", 7));
            int use_rope = get_int_param(node, "use_rope", 0);

            int64_t rpb_params = use_rpb ? static_cast<int64_t>(heads) * (2 * win - 1) * (2 * win - 1) : 0;
            int64_t rpb_flops = use_rpb ? (B * heads * Seq * Seq) : 0;
            int64_t rope_flops = use_rope ? (12LL * B * Seq * D) : 0;

            node.output_shape = in_shape;
            node.param_count = 4LL * D * D + 4LL * D + rpb_params;
            int64_t proj_flops = 2LL * B * Seq * (4LL * D * D);
            int64_t attn_flops = 4LL * B * Seq * Seq * D;
            node.flops = proj_flops + attn_flops + rpb_flops + rope_flops;
            node.activation_bytes = node.output_shape.num_elements() * dtype_bytes;
            bytes_moved = (in_shape.num_elements() * 2 + node.param_count + B * Seq * Seq) * dtype_bytes;
        }
        else if (node.op == OpType::RMSNorm) {
            node.output_shape = in_shape;
            int64_t norm_dim = in_shape.dims.back();
            node.param_count = norm_dim;
            node.flops = 4LL * in_shape.num_elements();
            node.activation_bytes = node.output_shape.num_elements() * dtype_bytes;
            bytes_moved = (in_shape.num_elements() * 2 + node.param_count) * dtype_bytes;
        }
        else if (node.op == OpType::LayerNorm || node.op == OpType::BatchNorm) {
            node.output_shape = in_shape;
            int64_t norm_dim = (node.op == OpType::LayerNorm) ? in_shape.dims.back() : in_shape.dims[1];
            node.param_count = 2LL * norm_dim;
            node.flops = 5LL * in_shape.num_elements();
            node.activation_bytes = node.output_shape.num_elements() * dtype_bytes;
            bytes_moved = (in_shape.num_elements() * 2 + node.param_count) * dtype_bytes;
        }
        else if (node.op == OpType::SiLU) {
            node.output_shape = in_shape;
            node.param_count = 0;
            node.flops = 4LL * in_shape.num_elements();
            node.activation_bytes = node.output_shape.num_elements() * dtype_bytes;
            bytes_moved = (in_shape.num_elements() * 2) * dtype_bytes;
        }
        else if (node.op == OpType::RoPE) {
            node.output_shape = in_shape;
            node.param_count = 0;
            node.flops = 6LL * in_shape.num_elements();
            node.activation_bytes = node.output_shape.num_elements() * dtype_bytes;
            bytes_moved = (in_shape.num_elements() * 2) * dtype_bytes;
        }
        else if (node.op == OpType::CyclicShift) {
            node.output_shape = in_shape;
            node.param_count = 0;
            node.flops = 0;
            node.activation_bytes = node.output_shape.num_elements() * dtype_bytes;
            bytes_moved = (in_shape.num_elements() * 2) * dtype_bytes;
        }
        else { // ReLU, GELU, Add, Softmax
            node.output_shape = in_shape;
            node.param_count = 0;
            node.flops = (node.op == OpType::Softmax) ? 5LL * in_shape.num_elements()
                       : (node.op == OpType::Add) ? static_cast<int64_t>(std::max<size_t>(1, node.inputs.size() - 1)) * in_shape.num_elements()
                       : in_shape.num_elements();
            node.activation_bytes = node.output_shape.num_elements() * dtype_bytes;
            bytes_moved = (in_shape.num_elements() * (node.op == OpType::Add ? static_cast<int64_t>(node.inputs.size() + 1) : 2)) * dtype_bytes;
        }

        if (bytes_moved > 0) {
            node.arithmetic_intensity = static_cast<double>(node.flops) / bytes_moved;
            total_memory_traffic += bytes_moved;
        }

        shape_map[node.id] = node.output_shape;
        report.total_flops += node.flops;
        report.total_params += node.param_count;
        report.total_activation_bytes += node.activation_bytes;

        live_bytes += node.activation_bytes;
        report.peak_activation_bytes = std::max(report.peak_activation_bytes, live_bytes);
        for (const auto& inp : node.inputs) {
            if (last_use[inp] == idx) {
                live_bytes -= shape_map.at(inp).num_elements() * dtype_bytes;
            }
        }
    }

    if (total_memory_traffic > 0) {
        report.avg_arithmetic_intensity = static_cast<double>(report.total_flops) / total_memory_traffic;
    }
    return report;
}

void SymbolicEngine::print_report(const ComputeGraph& graph, const SymbolicReport& report) {
    std::cout << "\n=== DanSim Symbolic Report: " << graph.model_name << " ===\n";
    std::cout << std::left << std::setw(22) << "Layer"
              << std::setw(18) << "Output Shape"
              << std::setw(12) << "Params"
              << std::setw(12) << "MFLOPs"
              << std::setw(12) << "AI (F/B)"
              << "Bound\n";
    std::cout << std::string(86, '-') << "\n";

    for (const auto& n : graph.nodes) {
        std::string shape_str = "[";
        for (size_t i = 0; i < n.output_shape.dims.size(); ++i) {
            shape_str += std::to_string(n.output_shape.dims[i]) + (i + 1 < n.output_shape.dims.size() ? "," : "");
        }
        shape_str += "]";
        std::string bound = (n.arithmetic_intensity < 10.0) ? "Mem-Bound" : "Compute-Bound";

        std::cout << std::left << std::setw(22) << n.id
                  << std::setw(18) << shape_str
                  << std::setw(12) << n.param_count
                  << std::setw(12) << std::fixed << std::setprecision(2) << (n.flops / 1e6)
                  << std::setw(12) << std::fixed << std::setprecision(1) << n.arithmetic_intensity
                  << bound << "\n";
    }

    std::cout << std::string(86, '-') << "\n";
    std::cout << "Total Params:    " << report.total_params << "\n";
    std::cout << "Total FLOPs:     " << std::fixed << std::setprecision(4) << (report.total_flops / 1e9) << " GFLOPs\n";
    std::cout << "Peak Act Mem:    " << std::fixed << std::setprecision(2) << (report.peak_activation_bytes / (1024.0 * 1024.0)) << " MB\n";
    std::cout << "Arith Intensity: " << std::fixed << std::setprecision(2) << report.avg_arithmetic_intensity << " FLOPs/Byte\n";
}
