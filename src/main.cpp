#include "symbolic_engine.hpp"
#include "compute_backend.hpp"
#include "explainer_engine.hpp"
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char* argv[]) {
    BackendType backend_req = BackendType::AUTO;
    std::string dtype_arg;
    std::string hw_arg;
    bool json_mode = false;
    bool diff_mode = false;
    std::vector<std::string> positional;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--diff") diff_mode = true;
        else if (arg == "--json") json_mode = true;
        else if (arg == "--backend=cpu") backend_req = BackendType::CPU;
        else if (arg == "--backend=metal") backend_req = BackendType::MLX_METAL;
        else if (arg == "--backend=auto") backend_req = BackendType::AUTO;
        else if (arg.rfind("--dtype=", 0) == 0) dtype_arg = arg.substr(8);
        else if (arg.rfind("--hardware=", 0) == 0) hw_arg = arg.substr(11);
        else positional.push_back(arg);
    }

    if (positional.empty() || (diff_mode && positional.size() < 2)) {
        std::cerr << "Usage:\n"
                  << "  dansim [--backend=auto|metal|cpu] [--dtype=fp32|fp16|bf16] [--hardware=apple_m5_pro|apple_m4_pro|rtx_4090|a100|h100|cpu] [--json] <model_graph.json>\n"
                  << "  dansim --diff [--backend=auto|metal|cpu] [--dtype=fp32|fp16|bf16] [--hardware=...] [--json] <baseline.json> <modified.json>\n";
        return 1;
    }

    try {
        auto backend = BackendFactory::create(backend_req);

        auto apply_overrides = [&](ComputeGraph& g) {
            if (!dtype_arg.empty()) g.dtype = parse_dtype(dtype_arg);
            if (!hw_arg.empty()) g.hardware_preset = hw_arg;
        };

        if (diff_mode) {
            auto base_g = SymbolicEngine::load_from_json(positional[0]);
            apply_overrides(base_g);
            auto base_s = SymbolicEngine::analyze(base_g);
            auto base_d = backend->run_diagnostics(base_g);
            auto base_f = ExplainerEngine::explain(base_g, base_s, base_d);

            auto mod_g = SymbolicEngine::load_from_json(positional[1]);
            apply_overrides(mod_g);
            auto mod_s = SymbolicEngine::analyze(mod_g);
            auto mod_d = backend->run_diagnostics(mod_g);
            auto mod_f = ExplainerEngine::explain(mod_g, mod_s, mod_d);

            if (json_mode) {
                std::cout << ExplainerEngine::diff_to_json(base_g, base_s, base_d, base_f,
                                                           mod_g, mod_s, mod_d, mod_f) << "\n";
            } else {
                ExplainerEngine::print_diff(base_g, base_s, base_d, mod_g, mod_s, mod_d);
                ExplainerEngine::print_explanations(mod_f);
            }
        } else {
            auto graph = SymbolicEngine::load_from_json(positional[0]);
            apply_overrides(graph);
            auto sym = SymbolicEngine::analyze(graph);
            auto diag = backend->run_diagnostics(graph);
            auto findings = ExplainerEngine::explain(graph, sym, diag);

            if (json_mode) {
                std::cout << ExplainerEngine::to_json(graph, sym, diag, findings) << "\n";
            } else {
                SymbolicEngine::print_report(graph, sym);
                BackendFactory::print_diagnostics(graph, diag);
                ExplainerEngine::print_explanations(findings);
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
