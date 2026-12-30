#pragma once

// Native HIP CosyVoice2 Flow Matching (UpsampleConformerEncoderV2 + 16-layer DiT + 10-step CFG Euler)
// for MiniCPM-o 5.5 Token2Wav. Pure FP32 HIP, zero Python/PyTorch dependencies.

#include "common/hip_runtime.hpp"
#include "runtime/device_buffer.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace faf {

struct MiniCpmFlowState {
    static constexpr int64_t kMaxKv = 2048;
    static constexpr int64_t kSteps = 10;
    static constexpr int64_t kDiTDepth = 16;

    // Encoder caches
    DeviceBuffer<float> enc_cnn1;   // [2, 512]
    DeviceBuffer<float> enc_cnn2;   // [4, 512]
    std::array<DeviceBuffer<float>, 6> enc1_k, enc1_v;  // [kMaxKv, 512]
    std::array<DeviceBuffer<float>, 4> enc2_k, enc2_v;  // [kMaxKv, 512]
    int64_t enc1_past = 0;
    int64_t enc2_past = 0;
    bool enc_has_cache = false;

    // DiT caches (per Euler step 0..9, per block 0..15)
    std::vector<DeviceBuffer<float>> dit_cnn1;  // kSteps * kDiTDepth x [2, 2, 512]
    std::vector<DeviceBuffer<float>> dit_cnn2;  // kSteps * kDiTDepth x [2, 2, 512]
    std::vector<DeviceBuffer<float>> dit_k;     // kSteps * kDiTDepth x [2, kMaxKv, 512]
    std::vector<DeviceBuffer<float>> dit_v;     // kSteps * kDiTDepth x [2, kMaxKv, 512]
    int64_t dit_past = 0;
    bool dit_has_cache = false;

    // Working scratch
    DeviceBuffer<int32_t> tok_ids;
    DeviceBuffer<float> spk_raw, spk_proj;
    DeviceBuffer<float> enc_a, enc_b, enc_c, enc_q, enc_k, enc_v, enc_p, enc_ffn, enc_pos_emb, mu;
    DeviceBuffer<float> x_mel, cond_mel, dit_cfg, dit_x, dit_tmp, dit_tmp2, dit_q, dit_k_buf, dit_v_buf, dit_mlp;
    DeviceBuffer<float> dit_t_freq, dit_t_h, dit_t_emb, dit_t_silu, dit_ada, dit_dphi;
    DeviceBuffer<float> mel_out_ct;  // [80, T_out] (channel-first output matching HiFT!)
    DeviceBuffer<uint16_t> bf16_a, bf16_b;  // WMMA scratch for DiT dense + conv1d
    int64_t max_t_tok = 0;

    void ensure(int64_t t_tok);
    void reset() {
        enc1_past = enc2_past = dit_past = 0;
        enc_has_cache = dit_has_cache = false;
    }
};


struct MiniCpmFlowSnapshot {
    uint64_t key_hash = 0;
    int64_t enc1_past = 0;
    int64_t enc2_past = 0;
    int64_t dit_past = 0;
    bool enc_has_cache = false;
    bool dit_has_cache = false;

    DeviceBuffer<float> spk_proj;
    DeviceBuffer<float> enc_cnn1, enc_cnn2;
    std::array<DeviceBuffer<float>, 6> enc1_k, enc1_v;
    std::array<DeviceBuffer<float>, 4> enc2_k, enc2_v;
    std::vector<DeviceBuffer<float>> dit_cnn1, dit_cnn2;
    std::vector<DeviceBuffer<float>> dit_k, dit_v;

    void save(uint64_t hash, const MiniCpmFlowState &st, hipStream_t stream);
    void restore(MiniCpmFlowState &st, hipStream_t stream) const;
};

class MiniCpmFlowModel {
public:
    explicit MiniCpmFlowModel(const std::string &folded_safetensors_path);

    // Initialize streaming cache from reference voice prompt (prompt_token [T_pt], prompt_feat [T_pf, 80], spk [192]).
    // rand_noise: [80, >= T_pf + T_gen] channel-first FP32 on host.
    void setup_cache(const int32_t *prompt_tok_host, int64_t t_pt,
                     const float *prompt_feat_host, int64_t t_pf,
                     const float *spk_host, const float *rand_noise_host, int64_t noise_len,
                     MiniCpmFlowState &st, hipStream_t stream) const;

    // Synthesize mel spectrogram [80, T_mel] (channel-first in st.mel_out_ct) from speech tokens [t_tok].
    // Returns T_mel (number of mel frames).
    int64_t inference_chunk(const int32_t *tok_host, int64_t t_tok,
                            const float *spk_host, const float *rand_noise_host, int64_t noise_len,
                            bool last_chunk, MiniCpmFlowState &st, hipStream_t stream) const;

private:
    struct LinW { const float *w = nullptr, *b = nullptr; const uint16_t *w_bf16 = nullptr, *b_bf16 = nullptr; };
    struct LnW { const float *g = nullptr, *b = nullptr; };
    struct ConformerLayerW {
        LnW norm_mha, norm_ff;
        LinW lq, lk, lv, lout, lpos;
        const float *pos_u = nullptr, *pos_v = nullptr;
        LinW ff1, ff2;
    };
    struct DiTBlockW {
        LinW ada;
        LinW to_q, to_k, to_v, proj;
        LnW q_norm, k_norm;
        LinW conv1, conv2;
        LnW conv_ln;
        LinW fc1, fc2;
    };

    const float *upload_f32(const class SafetensorsFile &sf, const std::string &name);
    const uint16_t *upload_bf16(const class SafetensorsFile &sf, const std::string &name);
    void linear_wmma(const float *x, const LinW &lw, float *y, int64_t M, int64_t N, int64_t K,
                     MiniCpmFlowState &st, hipStream_t stream) const;
    void conv1d_wmma(const float *x, const float *cache_in, float *cache_out, const LinW &cw, float *y,
                     int64_t B, int64_t T, int64_t c_in, int64_t c_out, int64_t k,
                     int64_t pad_left, int64_t cache_out_len, MiniCpmFlowState &st, hipStream_t stream) const;
    LinW load_lin(const class SafetensorsFile &sf, const std::string &prefix, bool has_bias = true);
    LnW load_ln(const class SafetensorsFile &sf, const std::string &prefix);
    ConformerLayerW load_conformer(const class SafetensorsFile &sf, const std::string &prefix);
    DiTBlockW load_dit(const class SafetensorsFile &sf, const std::string &prefix);

    int64_t run_encoder(const int32_t *tok_host, int64_t t_tok, bool last_chunk,
                        MiniCpmFlowState &st, hipStream_t stream) const;
    void run_cfm(int64_t t_mel, const float *cond_dev, const float *rand_noise_host, int64_t noise_len,
                 MiniCpmFlowState &st, hipStream_t stream) const;
    void run_dit_step(int64_t step_idx, float t_val, int64_t t_mel, MiniCpmFlowState &st, hipStream_t stream) const;
    void compute_espnet_pos_emb(int64_t size, float *dev_out, hipStream_t stream) const;

    std::vector<DeviceBuffer<float>> storage_;
    std::vector<DeviceBuffer<uint16_t>> storage_bf16_;
    const float *input_emb_ = nullptr;
    LinW spk_affine_, enc_proj_;

    // UpsampleConformerEncoderV2
    LinW embed_lin_, up_embed_lin_;
    LnW embed_ln_, up_embed_ln_, enc_after_norm_;
    LinW pre_conv1_, pre_conv2_, up_conv_;
    std::array<ConformerLayerW, 6> enc1_;
    std::array<ConformerLayerW, 4> enc2_;

    // DiT
    LinW dit_in_proj_, dit_t_mlp0_, dit_t_mlp2_, dit_final_ada_, dit_final_lin_;
    std::array<DiTBlockW, 16> dit_blocks_;
};

}  // namespace faf
