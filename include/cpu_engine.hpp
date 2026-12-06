#pragma once
#include "compute_backend.hpp"

class CPUEngine : public IComputeBackend {
public:
    std::string name() const override { return "Universal C++20 CPU"; }
    bool is_available() const override { return true; }
    DiagnosticSummary run_diagnostics(ComputeGraph& graph, int seed = 42) override;
};
