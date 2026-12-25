#pragma once

// Native FITQ 2.0 dense linear kernels for gfx1151:
//   For each part p in [0, w.n_parts):
//     x_rot = (1/sqrt(128)) * H_128 * (x * su_p)
//     y_rot[m, n] = (unit_p * srow[row_off + n]) * sum_k (u8(tile, n, k) - centre_p) * x_rot[m, k]
//     y[m, row_off + n] = sv[row_off + n] * ((1/sqrt(128)) * H_128 * y_rot[m, :])[n]
//
// Tile layout in `w.q + d.q_off`:
//   [d.rows / 16, K / 16, d.words_u32] uint32_t words (N-tile major, K-tile contiguous, 16-byte aligned).

#include "kernels/linear_ht4.hpp"
#include "kernels/types.hpp"
#include "runtime/fitq2_device.hpp"

#include "common/hip_runtime.hpp"

#include <cstdint>

namespace faf::kernels {

// Default batched crossover threshold (override via env FAF_FITQ2_WMMA_MIN_M).
inline constexpr int64_t kFitq2WmmaMinM = 32;

// End-to-end FITQ 2.0 dense linear across all parts of `w`:
//   x [M, K] (Act::BF16 or Act::F32, 16-byte aligned) -> y [M, N] (out_act, 16-byte aligned).
//   Uses decode GEMV when M < crossover and fused FITQ2-to-WMMA when M >= crossover.
void linear_fitq2(const void *x, const Fitq2DeviceView &w, void *y, Ht4Scratch &sc, int64_t M, Act act,
                  Act out_act, hipStream_t stream);

// Explicit decode-only path for part-level / micro-benchmark verification:
//   x [M, K] -> y [M, N] using split-K dot2 decode regardless of M (supports M <= 64).
void linear_fitq2_decode(const void *x, const Fitq2DeviceView &w, void *y, Ht4Scratch &sc, int64_t M, Act act,
                         Act out_act, hipStream_t stream);

// Explicit fused FITQ2-to-WMMA path (in-register SWAR -> bit-exact FP16 -> v_wmma_f32_16x16x16_f16 ->
// fused H_128 * sv epilogue) for any M >= 1.
void linear_fitq2_wmma(const void *x, const Fitq2DeviceView &w, void *y, Ht4Scratch &sc, int64_t M, Act act,
                       Act out_act, hipStream_t stream);

}  // namespace faf::kernels
