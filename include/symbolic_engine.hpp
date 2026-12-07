#pragma once
#include "graph_ir.hpp"
#include <cstdint>
#include <string>

struct HardwareSpec {
    std::string key;
    std::string name;
    double mem_bw_gbs;
    double fp32_tflops;
    double fp16_tflops;
};

struct SymbolicReport {
    int64_t total_flops = 0;
    int64_t total_params = 0;
    int64_t total_activation_bytes = 0;
    int64_t peak_activation_bytes = 0;
    double avg_arithmetic_intensity = 0.0;

    // v0.7.0 Precision, Training VRAM & Roofline Telemetry
    std::string dtype_name = "fp32";
    int dtype_bytes = 4;
    int64_t weight_bytes = 0;
    int64_t grad_bytes = 0;
    int64_t optimizer_state_bytes = 0;
    int64_t training_activation_bytes = 0;
    int64_t estimated_training_vram_bytes = 0;

    std::string hardware_key = "apple_m5_pro";
    std::string hardware_name = "Apple M5 Pro";
    double hardware_ridge_point = 46.7;
};

class SymbolicEngine {
public:
    static ComputeGraph load_from_json(const std::string& filepath);
    static void topological_sort(ComputeGraph& graph);
    static HardwareSpec get_hardware_spec(const std::string& preset_key);
    static SymbolicReport analyze(ComputeGraph& graph, int dtype_bytes = 0);
    static void print_report(const ComputeGraph& graph, const SymbolicReport& report);
};
