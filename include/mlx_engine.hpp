#pragma once
#include "compute_backend.hpp"

class MLXEngine : public IComputeBackend {
public:
    std::string name() const override { return "Apple MLX (Metal GPU)"; }
    bool is_available() const override;
    DiagnosticSummary run_diagnostics(ComputeGraph& graph, int seed = 42) override;
};
