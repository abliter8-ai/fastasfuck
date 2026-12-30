#pragma once

// Offline converter: Qwen3.5-MoE / MiniCPM-o-5_5 (1-stream qwen3_5_moe_text) HF safetensors -> weights.faf.

#include "formats/convert_qwen4exp.hpp"

namespace faf {

struct Qwen35MoeTextConfig {
    int64_t top_k = 8;
    int64_t trained_positions = 262144;
    float rope_theta = 1e7f;
    float partial_rotary_factor = 0.25f;
    float rms_norm_eps = 1e-6f;
    std::string gdn_gate_act = "silu";
};

ConvertResult convert_qwen35moe(const ConvertOptions &opt, const Qwen35MoeTextConfig &text = {});

}  // namespace faf
