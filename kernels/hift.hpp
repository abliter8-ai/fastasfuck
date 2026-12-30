#pragma once

// Native HIP kernels for MiniCPM-o 5.5 CausalHiFTGenerator (Token2Wav 24 kHz vocoder).
// Pure FP32, zero external libraries, zero register spills.

#include "common/hip_runtime.hpp"

#include <cstdint>

namespace faf::kernels {

// General 1D convolution on [C_in, T_in] -> [C_out, T_out] (FP32, channel-first).
// pad_left / pad_right are zero-padding counts applied before conv.
// act_mode: 0 = none, 1 = ELU(alpha=1.0), 2 = LeakyReLU(0.1), 3 = LeakyReLU(0.01)
// If add_to_out is true, adds result into existing out buffer (for residual/sum accumulation).
void hift_conv1d_f32(const float *in, const float *weight, const float *bias, float *out,
                     int64_t c_in, int64_t t_in, int64_t c_out, int64_t k, int64_t stride,
                     int64_t dilation, int64_t pad_left, int64_t pad_right,
                     int act_mode, bool add_to_out, hipStream_t stream);

// Nearest-neighbor upsample: [C, T] -> [C, T * scale].
void hift_upsample_nearest_f32(const float *in, float *out, int64_t c, int64_t t_in, int64_t scale,
                               hipStream_t stream);

// Left reflection pad by 1: [C, T] -> [C, T + 1] (out[c, 0] = in[c, 1], out[c, t+1] = in[c, t]).
void hift_reflect_pad1_f32(const float *in, float *out, int64_t c, int64_t t_in, hipStream_t stream);

// Snake activation (alpha_logscale=false): out[c, t] = x + (1 / alpha[c]) * sin^2(alpha[c] * x).
void hift_snake_f32(const float *in, const float *alpha, float *out, int64_t c, int64_t t, hipStream_t stream);

// LeakyReLU in-place: x < 0 ? slope * x : x.
void hift_leaky_relu_f32(float *x, int64_t n, float slope, hipStream_t stream);

// Scale + add: dst[i] = scale * dst[i] + add_scale * src[i].
void hift_axpby_f32(float *dst, const float *src, int64_t n, float dst_scale, float src_scale, hipStream_t stream);

// F0 classifier head: [C=512, T] -> [T] = abs(dot(w, x[:, t]) + bias[0]).
void hift_f0_head_f32(const float *in, const float *w, const float *bias, float *out,
                      int64_t c, int64_t t, hipStream_t stream);

// 16-point Hann-windowed STFT (hop=4, center=True reflect pad 8): [T_wav] -> [18, T_wav/4 + 1] (9 real + 9 imag).
void hift_stft16_f32(const float *wav, float *stft_out, int64_t t_wav, hipStream_t stream);

// 16-point Hann-windowed ISTFT (hop=4, center=True) from conv_post [18, T_frames] -> [T_wav] clamped to [-limit, limit].
// Applies mag = min(exp(x[:9]), 100), phase = sin(x[9:]).
void hift_istft16_f32(const float *conv_post, float *wav_out, int64_t t_frames, int64_t t_wav,
                      float audio_limit, hipStream_t stream);


// BF16 WMMA bridge helpers for HiFT Conv1d acceleration:
// im2col: [c_in, t_in] FP32 -> [t_out, c_in * k] BF16 (row-major for vision_linear_bias).
void hift_conv1d_im2col_bf16(const float *in, uint16_t *col_out,
                             int64_t c_in, int64_t t_in, int64_t k, int64_t dilation,
                             int64_t pad_left, int64_t pad_right, hipStream_t stream);

// Transpose [t_out, c_out] BF16 -> [c_out, t_out] FP32 (with optional residual add_to_out).
void hift_bf16_tc_to_f32_ct(const uint16_t *in_tc, float *out_ct,
                            int64_t t_out, int64_t c_out, bool add_to_out, hipStream_t stream);

// Standalone Causal SineGen2 + SourceModuleHnNSF: f0 [t_mel] -> harmonic source s [t_mel * 480].
void hift_source_hn_nsf_f32(const float *f0, const float *l_w, const float *l_b, float *s_out,
                            int64_t t_mel, hipStream_t stream);

}  // namespace faf::kernels
