#pragma once
#include "graph_ir.hpp"
#include "symbolic_engine.hpp"
#include "compute_backend.hpp"
#include <string>
#include <vector>

enum class Severity { INFO, WARNING, CRITICAL };

struct DiagnosticFinding {
    Severity severity;
    std::string layer_id;
    std::string title;
    std::string what;
    std::string cause;
    std::string effect;
    std::string fix;
};

class ExplainerEngine {
public:
    static int compute_health_score(const std::vector<DiagnosticFinding>& findings);
    static std::vector<DiagnosticFinding> explain(const ComputeGraph& graph,
                                                  const SymbolicReport& sym,
                                                  const DiagnosticSummary& diag);
    static void print_explanations(const std::vector<DiagnosticFinding>& findings);
    static void print_diff(const ComputeGraph& base_g, const SymbolicReport& base_s, const DiagnosticSummary& base_d,
                           const ComputeGraph& mod_g,  const SymbolicReport& mod_s,  const DiagnosticSummary& mod_d);
    static std::string to_json(const ComputeGraph& graph,
                               const SymbolicReport& sym,
                               const DiagnosticSummary& diag,
                               const std::vector<DiagnosticFinding>& findings);
    static std::string diff_to_json(const ComputeGraph& base_g, const SymbolicReport& base_s,
                                    const DiagnosticSummary& base_d, const std::vector<DiagnosticFinding>& base_f,
                                    const ComputeGraph& mod_g,  const SymbolicReport& mod_s,
                                    const DiagnosticSummary& mod_d,  const std::vector<DiagnosticFinding>& mod_f);
};
