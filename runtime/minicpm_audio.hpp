#pragma once

// Native HIP Streaming Whisper + MultiModalProjector + AvgPool1d audio tower for MiniCPM-o 5.5 (audio.faf).
// Zero Python/PyTorch dependencies; Conv1d and all 24 Whisper transformer layers run on BF16 WMMA
// via kernels/vision.hpp with stateful per-layer streaming KV cache.

#include "common/hip_runtime.hpp"
#include "kernels/norm.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/faf_loader.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace faf {

struct MiniCpmAudioDims {
    int64_t depth = 24;
    int64_t d_model = 1024;
    int64_t heads = 16;
    int64_t ffn_dim = 4096;
    int64_t mel_bins = 80;
    int64_t max_pos = 1500;
    int64_t pool_step = 5;
    int64_t out_hidden = 2048;
    float layer_norm_eps = 1e-5f;
    int64_t head_dim() const { return d_model / heads; }
};

struct MiniCpmAudioDebug {
    void *conv2_out = nullptr; // [T_seq, d_model]
    void *apm_out = nullptr;   // [T_seq, d_model]
};

struct MiniCpmAudioState {
    DeviceBuffer<uint8_t> mel_raw;    // [mel_bins * T_mel] BF16
    DeviceBuffer<uint8_t> col1;       // [T_mel * mel_bins * 3] BF16
    DeviceBuffer<uint8_t> c1_out;     // [T_mel * d_model] BF16
    DeviceBuffer<uint8_t> col2;       // [T_seq * d_model * 3] BF16
    DeviceBuffer<uint8_t> x;          // [T_seq * d_model]
    DeviceBuffer<uint8_t> ln;         // [T_seq * d_model]
    DeviceBuffer<uint8_t> qkv;        // [T_seq * 3 * d_model]
    DeviceBuffer<uint8_t> proj;       // [T_seq * d_model]
    DeviceBuffer<uint8_t> ffn;        // [T_seq * ffn_dim]
    DeviceBuffer<uint8_t> mm1;        // [T_seq * out_hidden]
    DeviceBuffer<uint8_t> mm2;        // [T_seq * out_hidden]
    DeviceBuffer<uint8_t> out;        // [(T_seq / pool_step) * out_hidden]
    DeviceBuffer<int32_t> pos_ids;    // [T_seq]
    DeviceBuffer<float> pos_ones;     // [T_seq]
    std::vector<DeviceBuffer<uint8_t>> k_cache;  // depth x [max_pos * d_model]
    std::vector<DeviceBuffer<uint8_t>> v_cache;  // depth x [max_pos * d_model]
    int64_t max_t_mel = 0;
    int64_t past_len = 0;

    void ensure(const MiniCpmAudioDims &d, int64_t t_mel, kernels::Act act);
    void reset() { past_len = 0; }
};

class MiniCpmAudioTower {
public:
    explicit MiniCpmAudioTower(const std::string &path, kernels::Act act = kernels::Act::BF16);

    const MiniCpmAudioDims &dims() const { return dims_; }
    kernels::Act act() const { return act_; }
    const std::string &path() const { return path_; }

    // mel_dev: BF16 [mel_bins=80, t_mel] on device.
    // Returns number of pooled output audio tokens written to state.out ([n_out, out_hidden]).
    int64_t forward_chunk(const uint16_t *mel_dev, int64_t t_mel, MiniCpmAudioState &state,
                          hipStream_t stream, const MiniCpmAudioDebug *debug = nullptr,
                          int64_t prefix_trim = 0, int64_t suffix_trim = 0) const;

private:
    struct WhisperBlock {
        const float *ln1_g = nullptr, *ln1_b = nullptr;
        const uint16_t *qkv_w = nullptr, *qkv_b = nullptr;
        const uint16_t *out_w = nullptr, *out_b = nullptr;
        const float *ln2_g = nullptr, *ln2_b = nullptr;
        const uint16_t *fc1_w = nullptr, *fc1_b = nullptr;
        const uint16_t *fc2_w = nullptr, *fc2_b = nullptr;
    };

    float *upload_wide(const std::string &name, int64_t n);

    std::string path_;
    std::unique_ptr<FafDevice> w_;
    kernels::Act act_;
    MiniCpmAudioDims dims_;

    const uint16_t *conv1_w_ = nullptr, *conv1_b_ = nullptr;
    const uint16_t *conv2_w_ = nullptr, *conv2_b_ = nullptr;
    const uint16_t *pos_table_ = nullptr;
    std::vector<WhisperBlock> blocks_;
    const float *final_ln_g_ = nullptr, *final_ln_b_ = nullptr;
    const uint16_t *mm1_w_ = nullptr, *mm1_b_ = nullptr;
    const uint16_t *mm2_w_ = nullptr, *mm2_b_ = nullptr;

    std::vector<DeviceBuffer<float>> widened_;
};

}  // namespace faf
