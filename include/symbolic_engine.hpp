#pragma once
#include "graph_ir.hpp"
#include <string>

struct SymbolicReport {
    int64_t total_flops = 0;
    int64_t total_params = 0;
    int64_t total_activation_bytes = 0;
    int64_t peak_activation_bytes = 0;
    double avg_arithmetic_intensity = 0.0;
};

class SymbolicEngine {
public:
    static ComputeGraph load_from_json(const std::string& filepath);
    static void topological_sort(ComputeGraph& graph);
    static SymbolicReport analyze(ComputeGraph& graph, int dtype_bytes = 4);
    static void print_report(const ComputeGraph& graph, const SymbolicReport& report);
};
