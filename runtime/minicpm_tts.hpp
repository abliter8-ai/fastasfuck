#pragma once

// Native HIP 20-layer Llama speech-token decoder for MiniCPM-o 5.5 (tts.faf).
// Zero Python/PyTorch dependencies; reuses faf's rmsnorm_standard, linear_bf16w, swiglu, residual_add.

#include "common/hip_runtime.hpp"
#include "kernels/norm.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/faf_loader.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace faf {

struct MiniCpmTtsDims {
    int64_t depth = 20;
    int64_t hidden = 768;
    int64_t inter = 3072;
    int64_t heads = 12;
    int64_t vocab_code = 6562;
    int64_t max_pos = 4096;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 10000.0f;
    int64_t head_dim() const { return hidden / heads; }
};

struct MiniCpmTtsState {
    DeviceBuffer<uint8_t> x;          // [max_t, hidden]
    DeviceBuffer<uint8_t> norm;       // [max_t, hidden]
    DeviceBuffer<uint8_t> qkv;        // [max_t, 3 * hidden]
    DeviceBuffer<uint8_t> attn_out;   // [max_t, hidden]
    DeviceBuffer<uint8_t> gate_up;    // [max_t, 2 * inter]
    DeviceBuffer<uint8_t> swi;        // [max_t, inter]
    DeviceBuffer<uint8_t> logits;     // [vocab_code] BF16 (last token)
    std::vector<DeviceBuffer<uint8_t>> k_cache;  // depth x [max_pos, hidden]
    std::vector<DeviceBuffer<uint8_t>> v_cache;  // depth x [max_pos, hidden]
    int64_t max_t = 0;
    int64_t past_len = 0;

    void ensure(const MiniCpmTtsDims &d, int64_t t_new, kernels::Act act);
    void reset() { past_len = 0; }
};

class MiniCpmTtsModel {
public:
    explicit MiniCpmTtsModel(const std::string &path, kernels::Act act = kernels::Act::BF16);

    const MiniCpmTtsDims &dims() const { return dims_; }
    kernels::Act act() const { return act_; }
    const std::string &path() const { return path_; }

    // Forward [t_new, hidden] BF16 embeddings on device through 20 Llama layers + final norm + head_code.
    // Writes final hidden states to st.x ([t_new, hidden]) and last-token logits to st.logits ([vocab_code] BF16).
    void forward_embeds(const uint16_t *embeds_dev, int64_t t_new, MiniCpmTtsState &st, hipStream_t stream) const;

    // Single-token audio-code decode step: looks up emb_code[token_id] on device and calls forward_embeds(..., 1).
    void forward_code_token(int32_t token_id, MiniCpmTtsState &st, hipStream_t stream) const;

private:
    struct LlamaBlock {
        const float *ln1_g = nullptr;
        const uint16_t *qkv_w = nullptr;
        const uint16_t *o_w = nullptr;
        const float *ln2_g = nullptr;
        const uint16_t *gu_w = nullptr;
        const uint16_t *down_w = nullptr;
    };

    float *upload_wide(const std::string &name, int64_t n);

    std::string path_;
    std::unique_ptr<FafDevice> w_;
    kernels::Act act_;
    MiniCpmTtsDims dims_;

    const uint16_t *emb_code_ = nullptr;
    const uint16_t *head_code_ = nullptr;
    std::vector<LlamaBlock> blocks_;
    const float *final_norm_g_ = nullptr;
    std::vector<DeviceBuffer<float>> widened_;
};

}  // namespace faf
