#pragma once

// Native mixed-rate FITQ 2.0 MoE kernels for Mistral 5 on gfx1151:
//   Each expert e in [0, E) reads its own Fitq2PartDesc (code_id, q_off, words_u32, centre, unit)
//   from w.parts[e], allowing mixed-rate experts (e.g. fq2/fq3/fq3p5/fq4 in 3.15bpw) in one tensor.

#include "kernels/linear_ht4.hpp"
#include "kernels/types.hpp"
#include "runtime/fitq2_device.hpp"

#include "common/hip_runtime.hpp"

#include <cstddef>
#include <cstdint>

namespace faf::kernels {

// Default prefill grouped WMMA threshold (override via env FAF_FITQ2_MOE_GROUPED_MIN_M).
inline constexpr int64_t kFitq2MoeGroupedMinM = 17;

// Solo / small-M gather + clamped squared-ReLU:
//   x [M, K], w1 [E * I, K] FITQ2, ids [M, A] -> h [M, A, I] (Act::BF16 or Act::F32)
void linear_fitq2_experts_gather_clamped_relu2(const void *x, const Fitq2DeviceView &w1, int64_t E,
                                               const int32_t *ids, int64_t M, int64_t A, void *h,
                                               Ht4Scratch &sc, float clamp_scale, Act act, uint32_t *err,
                                               hipStream_t stream);

// Small-M deduplicated gather + clamped squared-ReLU (uses moe_dedup_small workspace):
void linear_fitq2_experts_gather_clamped_relu2_dedup(const void *x, const Fitq2DeviceView &w1, int64_t E,
                                                     const int32_t *ids, const void *ws, size_t ws_bytes,
                                                     int64_t M, int64_t A, void *h, Ht4Scratch &sc,
                                                     float clamp_scale, Act act, uint32_t *err, hipStream_t stream);

// Multi-token grouped WMMA gather + clamped squared-ReLU (uses moe_group_routes workspace).
// Writes `h` in grouped slot order `s_idx * h_ld + col` (`h_ld = I` when 0) for `combine_grouped`.
void linear_fitq2_experts_gather_clamped_relu2_grouped(const void *x, const Fitq2DeviceView &w1, int64_t E,
                                                       const int32_t *ids, const void *ws, size_t ws_bytes,
                                                       int64_t M, int64_t A, void *h, Ht4Scratch &sc,
                                                       float clamp_scale, Act act, uint32_t *err,
                                                       hipStream_t stream, int64_t h_ld = 0);

// Solo / small-M weighted combine (+ optional RMSNorm):
//   h [M, A, I], w2 [E * K_out, I] FITQ2, ids [M, A], coef [M, A] -> y [M, K_out]
//   partial must hold >= M * A * K_out floats.
void linear_fitq2_experts_combine(const void *h, const Fitq2DeviceView &w2, int64_t E, const int32_t *ids,
                                  const float *coef, int64_t M, int64_t A, void *y, Ht4Scratch &sc, Act act,
                                  float *partial, uint32_t *err, hipStream_t stream,
                                  const float *norm_w = nullptr, float norm_eps = 1e-6f);

// Small-M deduplicated weighted combine (+ optional RMSNorm, uses moe_dedup_small workspace):
void linear_fitq2_experts_combine_dedup(const void *h, const Fitq2DeviceView &w2, int64_t E, const int32_t *ids,
                                        const float *coef, const void *ws, size_t ws_bytes, float *partial,
                                        int64_t M, int64_t A, void *y, Ht4Scratch &sc, Act act, uint32_t *err,
                                        hipStream_t stream, const float *norm_w = nullptr, float norm_eps = 1e-6f);

// Multi-token grouped WMMA weighted combine (+ optional RMSNorm, uses moe_group_routes workspace):
//   Reads `h` in grouped slot order (`s_idx * h_ld`, `h_ld = I` when 0) written by `gather_clamped_relu2_grouped`.
void linear_fitq2_experts_combine_grouped(const void *h, const Fitq2DeviceView &w2, int64_t E, const int32_t *ids,
                                          const float *coef, const void *ws, size_t ws_bytes, float *partial,
                                          int64_t M, int64_t A, void *y, Ht4Scratch &sc, Act act, uint32_t *err,
                                          hipStream_t stream, const float *norm_w = nullptr,
                                          float norm_eps = 1e-6f, int64_t h_ld = 0);

}  // namespace faf::kernels
