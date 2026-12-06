#pragma once
#include "graph_ir.hpp"
#include <memory>
#include <string>

enum class BackendType {
    AUTO,
    MLX_METAL,
    CPU,
    CUDA // Reserved for future NVIDIA CUDA plugin
};

struct DiagnosticSummary {
    std::string backend_name = "None";
    bool ran_on_gpu = false;
    double execution_ms = 0.0;
    float global_grad_norm = 0.0f;
    float avg_attn_entropy = -1.0f;
    float max_token_cos_sim = -1.0f;
    int health_score = 100; // 0 - 100 composite trainability score
};

class IComputeBackend {
public:
    virtual ~IComputeBackend() = default;
    virtual std::string name() const = 0;
    virtual bool is_available() const = 0;
    virtual DiagnosticSummary run_diagnostics(ComputeGraph& graph, int seed = 42) = 0;
};

class BackendFactory {
public:
    static std::unique_ptr<IComputeBackend> create(BackendType requested = BackendType::AUTO);
    static void print_diagnostics(const ComputeGraph& graph, const DiagnosticSummary& summary);
};
