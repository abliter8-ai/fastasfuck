#include "formats/convert_qwen35moe.hpp"

#include "formats/convert_common.hpp"

namespace faf {

ConvertResult convert_qwen35moe(const ConvertOptions &opt, const Qwen35MoeTextConfig &text) {
    detail::ConvertArchSpec spec;
    spec.arch = Arch::Qwen35Moe;
    spec.arch_name = "qwen35moe";
    spec.banner = "faf converter \u00b7 Qwen3.5-MoE (qwen35moe) -> faf v";
    spec.ht4_allows_experts = false;
    spec.use_prebuilt_in_plan = true;
    spec.extra_meta = {
        {"top_k", std::to_string(text.top_k)},
        {"trained_positions", std::to_string(text.trained_positions)},
        {"rope_theta", std::to_string(text.rope_theta)},
        {"partial_rotary_factor", std::to_string(text.partial_rotary_factor)},
        {"rms_norm_eps", std::to_string(text.rms_norm_eps)},
        {"gdn_gate_act", text.gdn_gate_act},
    };
    return detail::convert_qwen4_impl(opt, spec);
}

}  // namespace faf
