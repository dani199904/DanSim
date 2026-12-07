#pragma once
#include <string>
#include <vector>
#include <unordered_map>
#include <variant>
#include <cstdint>

using ParamValue = std::variant<int, float, std::string, std::vector<int>>;

enum class OpType {
    Input,
    Conv2D,
    ConvTranspose2D,
    Linear,
    ReLU,
    GELU,
    SiLU,
    BatchNorm,
    LayerNorm,
    RMSNorm,
    Add,
    Concat,
    FlattenToTokens,
    TokenSelect,
    GlobalAvgPool,
    PatchMerging,
    SwiGLU,
    RoPE,
    CyclicShift,
    MatMul,
    Softmax,
    WindowAttention
};

struct TensorShape {
    std::vector<int64_t> dims; // e.g., [N, C, H, W] or [B, Seq, Dim]

    int64_t num_elements() const {
        if (dims.empty()) return 0;
        int64_t total = 1;
        for (auto d : dims) total *= d;
        return total;
    }
};

struct NodeDiagnostics {
    bool evaluated = false;
    float act_mean = 0.0f;
    float act_var = 0.0f;
    float dead_ratio = 0.0f;
    float grad_norm = -1.0f;
    float attn_entropy_norm = -1.0f;
    float token_cos_sim = -1.0f;
    float residual_ratio = -1.0f;
};

struct Node {
    std::string id;
    OpType op;
    std::vector<std::string> inputs;
    std::unordered_map<std::string, ParamValue> params;

    // Populated by Symbolic Engine
    TensorShape output_shape;
    int64_t flops = 0;
    int64_t param_count = 0;
    int64_t activation_bytes = 0;
    double arithmetic_intensity = 0.0;

    // Populated by Compute Backend
    NodeDiagnostics diag;
};

struct ComputeGraph {
    std::string model_name;
    TensorShape input_shape;
    std::vector<Node> nodes;
};
