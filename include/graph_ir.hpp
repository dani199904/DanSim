#pragma once
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

using ParamValue = std::variant<int, float, std::string, std::vector<int>>;

enum class DType {
    FP32,
    FP16,
    BF16
};

inline int dtype_size_bytes(DType dt) {
    return (dt == DType::FP32) ? 4 : 2;
}

inline std::string dtype_to_string(DType dt) {
    if (dt == DType::FP16) return "fp16";
    if (dt == DType::BF16) return "bf16";
    return "fp32";
}

inline DType parse_dtype(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (s == "fp16" || s == "float16" || s == "half") return DType::FP16;
    if (s == "bf16" || s == "bfloat16") return DType::BF16;
    return DType::FP32;
}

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
    GroupNorm,
    Add,
    Mul,
    Concat,
    FlattenToTokens,
    TokenSelect,
    GlobalAvgPool,
    MaxPool2D,
    AvgPool2D,
    Upsample,
    PatchMerging,
    SwiGLU,
    RoPE,
    CyclicShift,
    Embedding,
    MatMul,
    Softmax,
    WindowAttention
};

inline std::string op_type_to_string(OpType op) {
    switch (op) {
        case OpType::Input: return "Input";
        case OpType::Conv2D: return "Conv2D";
        case OpType::ConvTranspose2D: return "ConvTranspose2D";
        case OpType::Linear: return "Linear";
        case OpType::ReLU: return "ReLU";
        case OpType::GELU: return "GELU";
        case OpType::SiLU: return "SiLU";
        case OpType::BatchNorm: return "BatchNorm";
        case OpType::LayerNorm: return "LayerNorm";
        case OpType::RMSNorm: return "RMSNorm";
        case OpType::GroupNorm: return "GroupNorm";
        case OpType::Add: return "Add";
        case OpType::Mul: return "Mul";
        case OpType::Concat: return "Concat";
        case OpType::FlattenToTokens: return "FlattenToTokens";
        case OpType::TokenSelect: return "TokenSelect";
        case OpType::GlobalAvgPool: return "GlobalAvgPool";
        case OpType::MaxPool2D: return "MaxPool2D";
        case OpType::AvgPool2D: return "AvgPool2D";
        case OpType::Upsample: return "Upsample";
        case OpType::PatchMerging: return "PatchMerging";
        case OpType::SwiGLU: return "SwiGLU";
        case OpType::RoPE: return "RoPE";
        case OpType::CyclicShift: return "CyclicShift";
        case OpType::Embedding: return "Embedding";
        case OpType::MatMul: return "MatMul";
        case OpType::Softmax: return "Softmax";
        case OpType::WindowAttention: return "WindowAttention";
    }
    return "Unknown";
}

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
    float max_abs = 0.0f;
    bool fp16_overflow = false;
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
    DType dtype = DType::FP32;
    std::string hardware_preset = "apple_m5_pro";
};
