#pragma once

// FITQ 2.0 device view for native trellis weights (both dense single/concatenated matrices
// and mixed-rate stacked MoE experts).
//
// Tile layout in `.faf` (`FafEncoding::FITQ2 = 12`):
//   For each part `p` (`0 <= p < n_parts`, `rows_p` rows x `K` cols, both multiples of 128):
//   - `q + parts[p].q_off` stores `[rows_p / 16, K / 16, words_u32]` uint32_t words
//     (N-tile major, K-tile contiguous for coalesced streaming along K; 16-byte aligned).
//   - `su + p * K` stores FP32 input Rademacher signs `[K]` (pre-converted from safetensors `suh` F16).
//   - `sv + parts[p].row_off` stores FP32 output Rademacher signs `[rows_p]` (pre-converted from `svh` F16).
//   - `srow + parts[p].row_off` stores FP32 per-row scale `[rows_p]` (`fitq_srow`).
//
// Exact forward math for part `p`:
//   x_rot = (1/sqrt(128)) * H_128 * (x * su_p)
//   y_rot[n] = (unit_p * srow[n]) * sum_k ( (decode_u8(tile, n, k) - centre_p) * x_rot[k] )
//   y[n] = sv[n] * ((1/sqrt(128)) * H_128 * y_rot)[n]

#include <array>
#include <cstdint>

namespace faf {

struct Fitq2PartDesc {
    uint64_t q_off = 0;      // byte offset into Fitq2DeviceView::q (16-byte aligned)
    uint32_t row_off = 0;    // starting output row in [0, N)
    uint32_t rows = 0;       // output rows for this part (multiple of 128)
    int32_t code_id = 0;     // FITQ 2.0 code_id (e.g. 20150, 20175, 2020, 10325, 2030, 10235, 4, 10345, 1035, 10355, 1046, 8)
    uint32_t words_u32 = 0;  // uint32 words per 16x16 tile (2 * k_x4)
    float centre = 0.0f;     // 0.5f * centre_x2
    float unit = 1.0f;       // IEEE-754 unit step
};
static_assert(sizeof(Fitq2PartDesc) == 32, "Fitq2PartDesc must be 32 bytes");

struct Fitq2DeviceView {
    const uint8_t *q = nullptr;                 // packed FITQ2 trellis bytes across all parts
    const float *su = nullptr;                  // [n_parts, K] FP32 input Rademacher signs
    const float *sv = nullptr;                  // [N] FP32 output Rademacher signs
    const float *srow = nullptr;                // [N] FP32 per-row scales
    const Fitq2PartDesc *parts = nullptr;       // [n_parts] device descriptor table
    int64_t N = 0;                              // total output rows (multiple of 128)
    int64_t K = 0;                              // input columns (multiple of 128)
    int32_t n_parts = 0;                        // 1 (dense), 3 (qkv), 4 (gdp_in), or E (MoE)
    int32_t experts = 0;                        // 0 for dense, E (e.g. 512) for stacked MoE
    std::array<Fitq2PartDesc, 4> host_parts{};  // host copy when n_parts <= 4 (avoids D2H sync)
    bool fast_moe_codes = false;                // true iff all parts in {fq2p5, fq3, fq3p5, fq4}
};

}  // namespace faf
