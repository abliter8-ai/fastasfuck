#pragma once

// Offline converter: Qwen3.5-MoE / MiniCPM-o-5_5 (1-stream qwen3_5_moe_text) HF safetensors -> weights.faf
// and (with --vision / --tower-only) MiniCPM-o 5.5 SigLIP + vit_merger + resampler -> vision.faf.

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

struct MiniCpmVisionConfig {
    bool present = false;
    int64_t depth = 27;
    int64_t hidden_size = 1152;
    int64_t num_heads = 16;
    int64_t intermediate_size = 4304;
    int64_t patch_size = 14;
    int64_t image_size = 980;
    int64_t insert_layer_id = 6;
    int64_t out_hidden_size = 2048;
    float layer_norm_eps = 1e-6f;
    std::string raw_json;
};

ConvertResult convert_qwen35moe(const ConvertOptions &opt, const Qwen35MoeTextConfig &text = {},
                                const MiniCpmVisionConfig &vision = {});

}  // namespace faf
