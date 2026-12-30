#pragma once

// Native HIP kernels for MiniCPM-o 5.5 Token2Wav Flow Matching
// (UpsampleConformerEncoderV2 + 16-layer DiT + 10-step CFG CausalConditionalCFM).
// Pure FP32, zero external libraries, zero register spills.

#include "common/hip_runtime.hpp"

#include <cstdint>

namespace faf::kernels {

// Tiled FP32 linear: y[M, N] = x[M, K] @ W[N, K]^T + bias[N] (bias may be nullptr).
void flow_linear_bias_f32(const float *x, const float *w, const float *bias, float *y,
                          int64_t M, int64_t N, int64_t K, hipStream_t stream);

// Row-wise LayerNorm [rows, d] with optional affine (g, beta may be nullptr) and optional adaLN modulation
// (shift, scale per batch item: if shift != nullptr, batch_rows = rows / B, out = norm * (1 + scale[b]) + shift[b]).
void flow_layernorm_mod_f32(const float *x, const float *g, const float *beta,
                            const float *shift, const float *scale, float *out,
                            int64_t B, int64_t T, int64_t d, float eps, hipStream_t stream);

// Gated residual add: x[b, t, c] += gate[b, c] * y[b, t, c] (if gate == nullptr, gate = 1.0).
void flow_gated_add_f32(float *x, const float *y, const float *gate, int64_t B, int64_t T, int64_t d,
                        hipStream_t stream);

// Elementwise activations in-place: mode 0=SiLU, 1=GELU(Tanh), 2=Mish, 3=LeakyReLU(0.01)
void flow_act_f32(float *x, int64_t n, int mode, hipStream_t stream);

// CausalConv1d on row-major [B, T, C] with optional left cache [B, pad, C] (row-major!).
// Writes output [B, T_out, C_out] and optionally new_cache [B, cache_len, C] (last cache_len frames of [cache, x]).
// Note: weights are standard PyTorch Conv1d [C_out, C_in, K].
// If pad_left >= 0: prepends cache (or zeros if cache==nullptr) of length pad_left, runs valid conv (T_out = T + pad_left - K + 1).
void flow_causal_conv1d_btc_f32(const float *x, const float *cache_in, float *cache_out,
                                const float *w, const float *bias, float *out,
                                int64_t B, int64_t T, int64_t c_in, int64_t c_out, int64_t k,
                                int64_t pad_left, int64_t cache_out_len, hipStream_t stream);

// ESPnet RelPositionMultiHeadedAttention with KV cache:
// q, k, v: [T_new, d] (B=1), p: [2*T_kv - 1, d] (linear_pos(pos_emb)),
// pos_bias_u, pos_bias_v: [heads, hd], k_cache/v_cache: [max_kv, d] (appended at past_len).
// out: [T_new, d].
void flow_relpos_attn_f32(const float *q, const float *k, const float *v, const float *p,
                          const float *bias_u, const float *bias_v,
                          float *k_cache, float *v_cache, float *out,
                          int64_t t_new, int64_t past_len, int64_t heads, int64_t hd, hipStream_t stream);

// DiT QK-Norm + KV-cached bidirectional attention (B=2 for CFG!):
// q, k, v: [B, T_new, d], qn_g/b, kn_g/b: [hd], k_cache/v_cache: [B, max_kv, d].
// Appends normalized k and raw v into cache at [past_len .. past_len + T_new), computes bidirectional attention
// over [0 .. past_len + T_new) (order of keys is invariant in full bidirectional attention!).
void flow_dit_attn_f32(const float *q, const float *k, const float *v,
                       const float *qn_g, const float *qn_b, const float *kn_g, const float *kn_b,
                       float *k_cache, float *v_cache, float *out,
                       int64_t B, int64_t t_new, int64_t past_len, int64_t heads, int64_t hd, hipStream_t stream);

// Pack DiT CFG input [B=2, T, 320]:
// b=0: [x[t, 0..80], mu[t, 0..80], spk[0..80], cond[t, 0..80]]
// b=1: [x[t, 0..80], 0,            0,          0           ]
// All inputs are [T, 80] (spk is [80]).
void flow_pack_dit_cfg_f32(const float *x, const float *mu, const float *spk, const float *cond,
                           float *out_cfg, int64_t T, hipStream_t stream);

// CFG Euler step: x[t, c] += dt * ((1 + cfg) * dphi[0, t, c] - cfg * dphi[1, t, c])
void flow_euler_cfg_step_f32(float *x, const float *dphi_cfg, int64_t T, int64_t C,
                             float dt, float cfg_rate, hipStream_t stream);

// Embedding lookup [T] int32 -> [T, d] FP32
void flow_embed_lookup_f32(const int32_t *ids, const float *table, float *out, int64_t T, int64_t d,
                           hipStream_t stream);

// Upsample nearest [T, d] -> [T * scale, d]
void flow_upsample_btc_f32(const float *in, float *out, int64_t T, int64_t d, int64_t scale, hipStream_t stream);

// Scale in-place: x[i] *= s
void flow_scale_f32(float *x, int64_t n, float s, hipStream_t stream);


// BF16 WMMA bridge helpers for DiT dense + Conv1d matrix-core acceleration:
void flow_f32_to_bf16(const float *in, uint16_t *out, int64_t n, hipStream_t stream);
void flow_bf16_to_f32(const uint16_t *in, float *out, int64_t n, hipStream_t stream);
void flow_conv1d_im2col_bf16(const float *x, const float *cache_in, float *cache_out, uint16_t *col_out,
                             int64_t B, int64_t T, int64_t c_in, int64_t k,
                             int64_t pad_left, int64_t cache_out_len, hipStream_t stream);


// Generate ESPnet relative positional embedding [2*size-1, 512] directly on GPU (zero H2D/sync).
void flow_espnet_pos_emb_f32(int64_t size, float *out, hipStream_t stream);

// Generate sinusoidal DiT timestep embedding [2, 256] directly on GPU (zero H2D/sync).
void flow_timestep_emb_f32(float t_val, float *out, hipStream_t stream);

void flow_transpose_tc_to_ct_f32(const float *in_tc, float *out_ct, int64_t T, int64_t C, hipStream_t stream);

}  // namespace faf::kernels
