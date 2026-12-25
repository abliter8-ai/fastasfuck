#include "kernels/linear_fitq2.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/fitq2_swar.h"
#include "kernels/fwht.hpp"
#include "kernels/fwht_device.hpp"
#include "kernels/ht4_device.hpp"
#include "kernels/wmma.hpp"

#include <cstdlib>
#include <cstdint>
#include <cstring>

namespace faf::kernels {

namespace {

__device__ __forceinline__ float fitq2_xor16_f32(float v) {
    const int i = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlanex16(i, i, 0x76543210u, 0xfedcba98u, true, false));
}

__device__ __forceinline__ uint4 fitq2_srow_pair(uint32_t w0, uint32_t w1, _Float16 ch) {
    typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
    const f16x2 c2 = {ch, ch};
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr uint32_t kF16Magic = 0x64006400u;
    const f16x2 m1024 = {(_Float16)1024.0f, (_Float16)1024.0f};
    auto unpack2 = [&](uint32_t w, uint32_t sel) -> uint32_t {
        const uint32_t bits = __builtin_amdgcn_perm(kF16Magic, w, sel);
        const f16x2 v = __builtin_bit_cast(f16x2, bits) - m1024;
        return __builtin_bit_cast(uint32_t, v - c2);
    };
    return make_uint4(unpack2(w0, 0x05010500u), unpack2(w0, 0x05030502u),
                      unpack2(w1, 0x05010500u), unpack2(w1, 0x05030502u));
#else
    const f16x2 p01 = {(_Float16)(int)(w0 & 0xFFu), (_Float16)(int)((w0 >> 8) & 0xFFu)};
    const f16x2 p23 = {(_Float16)(int)((w0 >> 16) & 0xFFu), (_Float16)(int)((w0 >> 24) & 0xFFu)};
    const f16x2 p45 = {(_Float16)(int)(w1 & 0xFFu), (_Float16)(int)((w1 >> 8) & 0xFFu)};
    const f16x2 p67 = {(_Float16)(int)((w1 >> 16) & 0xFFu), (_Float16)(int)((w1 >> 24) & 0xFFu)};
    return make_uint4(__builtin_bit_cast(uint32_t, p01 - c2),
                      __builtin_bit_cast(uint32_t, p23 - c2),
                      __builtin_bit_cast(uint32_t, p45 - c2),
                      __builtin_bit_cast(uint32_t, p67 - c2));
#endif
}

template <int CODE_ID>
__device__ __forceinline__ void fitq2_decode_row_ct(const uint32_t *__restrict__ tp, int32_t rt_code_id, int row,
                                                    uint32_t (&r4)[4]) {
    if constexpr (CODE_ID != 0) {
        fitq2::decode_row_by_id(CODE_ID, tp, row, r4);
    } else {
        fitq2::decode_row_by_id(rt_code_id, tp, row, r4);
    }
}

template <int CODE_ID>
__device__ __forceinline__ uint4 fitq2_decode_half_ct(const uint32_t *__restrict__ tp, int32_t rt_code_id,
                                                      int row, int half, _Float16 ch) {
    uint32_t w0, w1;
    if constexpr (CODE_ID != 0) {
        fitq2::decode_half_by_id(CODE_ID, tp, row, half, w0, w1);
    } else {
        fitq2::decode_half_by_id(rt_code_id, tp, row, half, w0, w1);
    }
    return fitq2_srow_pair(w0, w1, ch);
}

__device__ __forceinline__ wmma_f16x16 fitq2_wmma_swap_half(wmma_f16x16 v) {
    const wmma_u32x8 u = __builtin_bit_cast(wmma_u32x8, v);
    wmma_u32x8 o;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        o[k] = (uint32_t)__builtin_amdgcn_permlanex16((int)u[k], (int)u[k], 0x76543210u, 0xfedcba98u, true, false);
    }
    return __builtin_bit_cast(wmma_f16x16, o);
}

template <int CODE_ID>
__device__ __forceinline__ wmma_f16x16 fitq2_decode_wmma_b_ct(const uint32_t *__restrict__ tp, int32_t rt_code_id,
                                                              int row, _Float16 ch) {
    uint32_t r4[4];
    fitq2_decode_row_ct<CODE_ID>(tp, rt_code_id, row, r4);
    const uint4 lo = fitq2_srow_pair(r4[0], r4[1], ch);
    const uint4 hi = fitq2_srow_pair(r4[2], r4[3], ch);
    const wmma_u32x8 bv = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    return __builtin_bit_cast(wmma_f16x16, bv);
}

// ============================================================================
// Decode GEMV Kernel (M <= 16, split-K dot2 across KS waves, zero LDS bank conflicts)
// ============================================================================

template <int MR, int KS, int CODE_ID, bool ExactM = false>
__global__ void __launch_bounds__(KS * 32, (KS <= 8 ? 4 : 2)) HT4_CUMODE
    linear_fitq2_decode_kernel(const uint16_t *__restrict__ x_rot_f16, const uint32_t *__restrict__ q_u32,
                               const float *__restrict__ srow, float *__restrict__ y_rot,
                               int64_t M, int64_t N_part, int64_t K, int32_t rt_code_id,
                               uint32_t words_u32, float centre, float unit) {
    const int64_t n_tile = (int64_t)blockIdx.x;
    const int64_t m0 = (int64_t)blockIdx.y * MR;
    const int wave_id = ht4_uniform_i32((int)(threadIdx.x >> 5));
    const int lane = (int)(threadIdx.x & 31);
    const int row_in_tile = lane & 15;
    const int half = lane >> 4;
    const int64_t k_tiles = K >> 4;
    const uint32_t w_stride_u32 = words_u32;
    const _Float16 ch = (_Float16)centre;

    float acc[MR];
#pragma unroll
    for (int m = 0; m < MR; ++m) acc[m] = 0.0f;

    const uint32_t *w_ptr = ht4_uniform_ptr(q_u32 + (n_tile * k_tiles + wave_id) * w_stride_u32);
    const uint32_t x_lane_off = ht4_saddr_off(half ? 16u : 0u);
    const uint16_t *x_ptr[MR];
#pragma unroll
    for (int m = 0; m < MR; ++m) {
        if constexpr (ExactM) {
            x_ptr[m] = ht4_uniform_ptr(x_rot_f16 + (m0 + m) * K + ((int64_t)wave_id << 4));
        } else {
            x_ptr[m] = (m0 + m < M)
                           ? ht4_uniform_ptr(x_rot_f16 + (m0 + m) * K + ((int64_t)wave_id << 4))
                           : nullptr;
        }
    }

    for (int64_t tk = wave_id; tk < k_tiles; tk += KS) {
        uint4 xvs[MR];
#pragma unroll
        for (int m = 0; m < MR; ++m) {
            if constexpr (ExactM) {
                xvs[m] = ht4_load_u4_saddr(x_ptr[m], x_lane_off);
            } else if (x_ptr[m]) {
                xvs[m] = ht4_load_u4_saddr(x_ptr[m], x_lane_off);
            }
        }
        const uint4 wh = fitq2_decode_half_ct<CODE_ID>(w_ptr, rt_code_id, row_in_tile, half, ch);
#pragma unroll
        for (int m = 0; m < MR; ++m) {
            if (ExactM || x_ptr[m]) {
                acc[m] = ht4_fdot2_u32(wh.x, xvs[m].x, acc[m]);
                acc[m] = ht4_fdot2_u32(wh.y, xvs[m].y, acc[m]);
                acc[m] = ht4_fdot2_u32(wh.z, xvs[m].z, acc[m]);
                acc[m] = ht4_fdot2_u32(wh.w, xvs[m].w, acc[m]);
                x_ptr[m] = ht4_uniform_ptr(x_ptr[m] + KS * 16);
            }
        }
        w_ptr = ht4_uniform_ptr(w_ptr + (int64_t)KS * w_stride_u32);
    }

#pragma unroll
    for (int m = 0; m < MR; ++m) acc[m] += fitq2_xor16_f32(acc[m]);

    __shared__ float lds[KS][MR][16];
    if (lane < 16) {
#pragma unroll
        for (int m = 0; m < MR; ++m) lds[wave_id][m][lane] = acc[m];
    }
    __syncthreads();

    if (wave_id == 0 && lane < 16) {
        const int64_t n = n_tile * 16 + lane;
        const float row_scale = unit * srow[n];
#pragma unroll
        for (int m = 0; m < MR; ++m) {
            if (ExactM || (m0 + m < M)) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < KS; ++w) sum += lds[w][m][lane];
                y_rot[(m0 + m) * N_part + n] = sum * row_scale;
            }
        }
    }
}

// ============================================================================
// Strided FWHT-128 Output Epilogue (used after Decode GEMV)
// ============================================================================

template <typename OutT>
__global__ void __launch_bounds__(128, 4)
    fitq2_fwht128_out_strided_kernel(const float *__restrict__ y_rot, const float *__restrict__ sv,
                                     OutT *__restrict__ y_dst, int64_t M, int64_t N_part, int64_t y_ld,
                                     int64_t row_off) {
    const int64_t blk = (int64_t)blockIdx.x * 4 + (int64_t)(threadIdx.x >> 5);
    if (blk * 128 >= N_part) return;
    const int lane = (int)(threadIdx.x & 31);
    const int64_t col0 = blk * 128 + (int64_t)lane * 4;
    float4 sv4 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    if (sv != nullptr) sv4 = *reinterpret_cast<const float4 *>(sv + col0);

    for (int64_t m = (int64_t)blockIdx.y; m < M; m += (int64_t)gridDim.y) {
        const float4 raw = *reinterpret_cast<const float4 *>(y_rot + m * N_part + col0);
        float v0 = raw.x, v1 = raw.y, v2 = raw.z, v3 = raw.w;
        fwht128_wave(v0, v1, v2, v3, lane);
        v0 *= kInvSqrt128 * sv4.x;
        v1 *= kInvSqrt128 * sv4.y;
        v2 *= kInvSqrt128 * sv4.z;
        v3 *= kInvSqrt128 * sv4.w;
        OutT *yp = y_dst + m * y_ld + row_off + col0;
        if constexpr (sizeof(OutT) == 2) {
            uint2 out;
            out.x = (uint32_t)fwht_f32_to_bf16(v0) | ((uint32_t)fwht_f32_to_bf16(v1) << 16);
            out.y = (uint32_t)fwht_f32_to_bf16(v2) | ((uint32_t)fwht_f32_to_bf16(v3) << 16);
            *reinterpret_cast<uint2 *>(yp) = out;
        } else {
            *reinterpret_cast<float4 *>(yp) = make_float4(v0, v1, v2, v3);
        }
    }
}

// ============================================================================
// Fused FITQ2-to-WMMA Batched Kernel (BM=64, BN=128, BK=32, zero DRAM expansion)
// In-register SWAR -> FP16 wmma_f16x16 B fragment directly -> v_wmma_f32_16x16x16_f16 ->
// multiply by (unit * srow[n]) -> LDS 128-wide FWHT-128 * sv[n] -> strided y[M, y_ld].
// ============================================================================

template <int BM, int BK, typename OutT, int CODE_ID>
__global__ void __launch_bounds__(256, 2) HT4_CUMODE
    linear_fitq2_wmma_fused_kernel(const uint16_t *__restrict__ x_rot_f16, const uint32_t *__restrict__ q_u32,
                                   const float *__restrict__ srow, const float *__restrict__ sv,
                                   OutT *__restrict__ y_out, int64_t M, int64_t N_part, int64_t K,
                                   int64_t y_ld, int64_t row_off, int32_t rt_code_id, uint32_t words_u32,
                                   float centre, float unit) {
    static_assert(BM == 64 && BK == 32, "BM=64 BK=32");
    constexpr int BN = 128;
    constexpr int kLd = BK + 8;   // 40 (5120 B xs)
    constexpr int kFwLd = BN + 4; // 132 (8448 B fw)
    constexpr int TM = 2;
    constexpr int TN = 2;
    constexpr int kKTilesPerStep = BK / 16;  // 2
    constexpr int kXVecsPerRow = BK / 8;     // 4
    constexpr int kXPerThread = (BM * kXVecsPerRow) / 256;  // 1

    __shared__ union {
        __attribute__((aligned(16))) uint16_t xs[2][BM * kLd];
        float fw[16 * kFwLd];
    } smem;

    const int tid = (int)threadIdx.x;
    const int wave = ht4_uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int w_row = wave >> 2;  // 0..1
    const int w_col = wave & 3;   // 0..3

    const int64_t bm_base = (int64_t)blockIdx.y * BM;
    const int64_t bn_base = (int64_t)blockIdx.x * BN;
    const int wr0 = w_row * (TM * 16);
    const int wc0 = w_col * 32;
    const int row_in_tile = lane & 15;
    const int64_t k_tiles = K >> 4;
    const uint32_t w_stride = words_u32;
    const _Float16 ch = (_Float16)centre;

    wmma_f32x8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = wmma_f32x8{0, 0, 0, 0, 0, 0, 0, 0};

    const int64_t n_tile0 = (bn_base + wc0) >> 4;
    const int64_t n_tile1 = n_tile0 + 1;
    const uint32_t *wp0 = ht4_uniform_ptr(q_u32 + n_tile0 * k_tiles * w_stride);
    const uint32_t *wp1 = ht4_uniform_ptr(q_u32 + n_tile1 * k_tiles * w_stride);

    auto load_x_pf = [&](int64_t k_off, uint4 (&dst)[kXPerThread]) {
#pragma unroll
        for (int s = 0; s < kXPerThread; ++s) {
            const int idx = tid + s * 256;
            const int r = idx / kXVecsPerRow;
            const int c8 = (idx % kXVecsPerRow) * 8;
            dst[s] = (bm_base + r < M)
                         ? *reinterpret_cast<const uint4 *>(x_rot_f16 + (bm_base + r) * K + k_off + c8)
                         : make_uint4(0, 0, 0, 0);
        }
    };
    auto stage_x = [&](int buf, const uint4 (&src)[kXPerThread]) {
#pragma unroll
        for (int s = 0; s < kXPerThread; ++s) {
            const int idx = tid + s * 256;
            const int r = idx / kXVecsPerRow;
            const int c8 = (idx % kXVecsPerRow) * 8;
            *reinterpret_cast<uint4 *>(smem.xs[buf] + r * kLd + c8) = src[s];
        }
    };

    uint4 x_pf[kXPerThread];
    load_x_pf(0, x_pf);
    int buf = 0;
    stage_x(buf, x_pf);
    lds_barrier();

    for (int64_t k0 = 0; k0 < K; k0 += BK) {
        const bool has_next = (k0 + BK < K);
        if (has_next) load_x_pf(k0 + BK, x_pf);

        const int half = lane >> 4;
        const uint32_t *wp_mine = half ? wp1 : wp0;
#pragma unroll
        for (int kk = 0; kk < kKTilesPerStep; ++kk) {
            const wmma_f16x16 b_mine =
                fitq2_decode_wmma_b_ct<CODE_ID>(wp_mine + kk * w_stride, rt_code_id, row_in_tile, ch);
            const wmma_f16x16 b_other = fitq2_wmma_swap_half(b_mine);
            const wmma_f16x16 b0 = half ? b_other : b_mine;
            const wmma_f16x16 b1 = half ? b_mine : b_other;
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const wmma_f16x16 a = wmma_load_rows_a16_f16(smem.xs[buf] + (wr0 + 16 * i) * kLd + kk * 16, kLd);
                acc[i][0] = wmma_f16(a, b0, acc[i][0]);
                acc[i][1] = wmma_f16(a, b1, acc[i][1]);
            }
        }
        wp0 = ht4_uniform_ptr(wp0 + kKTilesPerStep * w_stride);
        wp1 = ht4_uniform_ptr(wp1 + kKTilesPerStep * w_stride);

        if (has_next) {
            buf ^= 1;
            stage_x(buf, x_pf);
            lds_barrier();
        }
    }

    // Scale accumulators once by unit * srow[n], then run 128-wide FWHT-128 * sv epilogue via smem.fw.
    const int col_in_tile = lane & 15;
    float rs0 = unit * srow[bn_base + wc0 + col_in_tile];
    float rs1 = unit * srow[bn_base + wc0 + 16 + col_in_tile];

    const int64_t fw_col0 = bn_base + (int64_t)lane * 4;
    float4 sv4 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    if (sv != nullptr) sv4 = *reinterpret_cast<const float4 *>(sv + fw_col0);

    lds_barrier();
    constexpr int kStrips = BM / 16;  // 4
#pragma unroll
    for (int cm = 0; cm < kStrips; ++cm) {
        const int target_w_row = cm / TM;
        const int target_i = cm % TM;
        if (w_row == target_w_row) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int lr = wmma_c_row(v);
                smem.fw[lr * kFwLd + wc0 + col_in_tile] = acc[target_i][0][v] * rs0;
                smem.fw[lr * kFwLd + wc0 + 16 + col_in_tile] = acc[target_i][1][v] * rs1;
            }
        }
        lds_barrier();

#pragma unroll
        for (int sr = 0; sr < 2; ++sr) {
            const int lr = wave * 2 + sr;
            const int64_t row = bm_base + cm * 16 + lr;
            if (row < M) {
                const float4 raw = *reinterpret_cast<const float4 *>(smem.fw + lr * kFwLd + lane * 4);
                float v0 = raw.x, v1 = raw.y, v2 = raw.z, v3 = raw.w;
                fwht128_wave(v0, v1, v2, v3, lane);
                v0 *= kInvSqrt128 * sv4.x;
                v1 *= kInvSqrt128 * sv4.y;
                v2 *= kInvSqrt128 * sv4.z;
                v3 *= kInvSqrt128 * sv4.w;
                OutT *yp = y_out + row * y_ld + row_off + fw_col0;
                if constexpr (sizeof(OutT) == 2) {
                    uint2 out;
                    out.x = (uint32_t)fwht_f32_to_bf16(v0) | ((uint32_t)fwht_f32_to_bf16(v1) << 16);
                    out.y = (uint32_t)fwht_f32_to_bf16(v2) | ((uint32_t)fwht_f32_to_bf16(v3) << 16);
                    *reinterpret_cast<uint2 *>(yp) = out;
                } else {
                    *reinterpret_cast<float4 *>(yp) = make_float4(v0, v1, v2, v3);
                }
            }
        }
        if (cm + 1 < kStrips) lds_barrier();
    }
}

template <typename Fn>
void dispatch_dense_code_id(int32_t code_id, Fn &&fn) {
    switch (code_id) {
        case fitq2::CODE_FQ4:    fn(std::integral_constant<int, fitq2::CODE_FQ4>{}); break;
        case fitq2::CODE_PLAIN8: fn(std::integral_constant<int, fitq2::CODE_PLAIN8>{}); break;
        case fitq2::CODE_FQ5:    fn(std::integral_constant<int, fitq2::CODE_FQ5>{}); break;
        case fitq2::CODE_FQ6:    fn(std::integral_constant<int, fitq2::CODE_FQ6>{}); break;
        case fitq2::CODE_FQ3:    fn(std::integral_constant<int, fitq2::CODE_FQ3>{}); break;
        case fitq2::CODE_FQ3P5:  fn(std::integral_constant<int, fitq2::CODE_FQ3P5>{}); break;
        case fitq2::CODE_FQ2P5:  fn(std::integral_constant<int, fitq2::CODE_FQ2P5>{}); break;
        case fitq2::CODE_FQ4P5:  fn(std::integral_constant<int, fitq2::CODE_FQ4P5>{}); break;
        case fitq2::CODE_FQ5P5:  fn(std::integral_constant<int, fitq2::CODE_FQ5P5>{}); break;
        default:                 fn(std::integral_constant<int, 0>{}); break;
    }
}

int64_t get_wmma_min_m() {
    static const int64_t val = []() -> int64_t {
        const char *e = std::getenv("FAF_FITQ2_WMMA_MIN_M");
        if (e != nullptr && *e != '\0') {
            int64_t v = std::atoi(e);
            if (v >= 1) return v;
        }
        return kFitq2WmmaMinM;
    }();
    return val;
}

void check_dense_args(const char *fn, const void *x, const Fitq2DeviceView &w, void *y, Ht4Scratch &sc,
                      int64_t M, Act act, Act out_act) {
    ht4_check_acts(fn, act, out_act);
    FAF_CHECK(w.N > 0 && (w.N % 128) == 0 && w.K > 0 && (w.K % 128) == 0,
              fn, ": bad dims [", w.N, ", ", w.K, "]");
    FAF_CHECK(w.n_parts >= 1 && w.n_parts <= 4 && w.experts == 0,
              fn, ": expected dense Fitq2DeviceView (n_parts 1..4, experts=0), got n_parts=", w.n_parts,
              " experts=", w.experts);
    FAF_CHECK(w.q != nullptr && w.su != nullptr && w.srow != nullptr, fn, ": null weight pointers");
    FAF_CHECK(M >= 1, fn, ": M=", M, " must be >= 1");
    ht4_check_aligned16(fn, "x", x);
    ht4_check_aligned16(fn, "y", y);
    const int64_t in_es = act == Act::BF16 ? 2 : 4;
    const int64_t out_es = out_act == Act::BF16 ? 2 : 4;
    ht4_check_no_overlap(fn, "y", y, M * w.N * out_es, "x", x, M * w.K * in_es);
    sc.ensure_x(M * w.K);
}

void launch_decode_part(const uint16_t *x_rot, const Fitq2DeviceView &w, const Fitq2PartDesc &d, void *y,
                        float *y_rot, int64_t M, Act out_act, hipStream_t stream) {
    const uint32_t *q_p = reinterpret_cast<const uint32_t *>(w.q + d.q_off);
    const float *srow_p = w.srow + d.row_off;
    const float *sv_p = w.sv ? (w.sv + d.row_off) : nullptr;
    const int64_t N_p = d.rows;
    const int64_t K = w.K;

    auto run_mr = [&](auto ks_c, auto mr_c, auto exact_c) {
        constexpr int KS = decltype(ks_c)::value;
        constexpr int MR = decltype(mr_c)::value;
        constexpr bool EXACT = decltype(exact_c)::value;
        const dim3 grid((unsigned int)(N_p / 16), (unsigned int)((M + MR - 1) / MR));
        dispatch_dense_code_id(d.code_id, [&](auto code_c) {
            constexpr int CID = decltype(code_c)::value;
            hipLaunchKernelGGL((linear_fitq2_decode_kernel<MR, KS, CID, EXACT>), grid, dim3(KS * 32), 0, stream,
                               x_rot, q_p, srow_p, y_rot, M, N_p, K, d.code_id, d.words_u32, d.centre, d.unit);
        });
    };
    if (M == 1) run_mr(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{}, std::true_type{});
    else if (M == 2) run_mr(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::true_type{});
    else if (M == 3) run_mr(std::integral_constant<int, 8>{}, std::integral_constant<int, 3>{}, std::true_type{});
    else if (M == 4) run_mr(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{}, std::true_type{});
    else if (M == 5) run_mr(std::integral_constant<int, 8>{}, std::integral_constant<int, 5>{}, std::true_type{});
    else if (M == 6) run_mr(std::integral_constant<int, 8>{}, std::integral_constant<int, 6>{}, std::true_type{});
    else if (M == 7) run_mr(std::integral_constant<int, 8>{}, std::integral_constant<int, 7>{}, std::true_type{});
    else if ((M % 8) == 0) run_mr(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{}, std::true_type{});
    else run_mr(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{}, std::false_type{});
    FAF_HIP_CHECK_LAUNCH("linear_fitq2_decode_kernel");

    const int64_t fw_blks = N_p / 128;
    const dim3 fgrid((unsigned int)((fw_blks + 3) / 4), (unsigned int)(M < 65535 ? M : 65535));
    if (out_act == Act::BF16) {
        hipLaunchKernelGGL(fitq2_fwht128_out_strided_kernel<uint16_t>, fgrid, dim3(128), 0, stream,
                           y_rot, sv_p, static_cast<uint16_t *>(y), M, N_p, w.N, (int64_t)d.row_off);
    } else {
        hipLaunchKernelGGL(fitq2_fwht128_out_strided_kernel<float>, fgrid, dim3(128), 0, stream,
                           y_rot, sv_p, static_cast<float *>(y), M, N_p, w.N, (int64_t)d.row_off);
    }
    FAF_HIP_CHECK_LAUNCH("fitq2_fwht128_out_strided_kernel");
}

void launch_wmma_part(const uint16_t *x_rot, const Fitq2DeviceView &w, const Fitq2PartDesc &d, void *y,
                      int64_t M, Act out_act, hipStream_t stream) {
    const uint32_t *q_p = reinterpret_cast<const uint32_t *>(w.q + d.q_off);
    const float *srow_p = w.srow + d.row_off;
    const float *sv_p = w.sv ? (w.sv + d.row_off) : nullptr;
    const int64_t N_p = d.rows;
    const dim3 grid((unsigned int)(N_p / 128), (unsigned int)((M + 63) / 64));
    dispatch_dense_code_id(d.code_id, [&](auto code_c) {
        constexpr int CID = decltype(code_c)::value;
        if (out_act == Act::BF16) {
            hipLaunchKernelGGL((linear_fitq2_wmma_fused_kernel<64, 32, uint16_t, CID>), grid, dim3(256), 0, stream,
                               x_rot, q_p, srow_p, sv_p, static_cast<uint16_t *>(y), M, N_p, w.K, w.N,
                               (int64_t)d.row_off, d.code_id, d.words_u32, d.centre, d.unit);
        } else {
            hipLaunchKernelGGL((linear_fitq2_wmma_fused_kernel<64, 32, float, CID>), grid, dim3(256), 0, stream,
                               x_rot, q_p, srow_p, sv_p, static_cast<float *>(y), M, N_p, w.K, w.N,
                               (int64_t)d.row_off, d.code_id, d.words_u32, d.centre, d.unit);
        }
    });
    FAF_HIP_CHECK_LAUNCH("linear_fitq2_wmma_fused_kernel");
}

}  // namespace

void linear_fitq2_decode(const void *x, const Fitq2DeviceView &w, void *y, Ht4Scratch &sc, int64_t M, Act act,
                         Act out_act, hipStream_t stream) {
    check_dense_args("linear_fitq2_decode", x, w, y, sc, M, act, out_act);
    int64_t max_part_n = 0;
    for (int32_t p = 0; p < w.n_parts; ++p) max_part_n = std::max<int64_t>(max_part_n, w.host_parts[p].rows);
    sc.ensure_y(M * max_part_n);
    for (int32_t p = 0; p < w.n_parts; ++p) {
        const Fitq2PartDesc &d = w.host_parts[p];
        fwht128_in_f16(x, w.su + static_cast<int64_t>(p) * w.K, sc.x_f16, M, w.K, act, stream);
        launch_decode_part(sc.x_f16, w, d, y, sc.y_f32, M, out_act, stream);
    }
}

void linear_fitq2_wmma(const void *x, const Fitq2DeviceView &w, void *y, Ht4Scratch &sc, int64_t M, Act act,
                       Act out_act, hipStream_t stream) {
    check_dense_args("linear_fitq2_wmma", x, w, y, sc, M, act, out_act);
    for (int32_t p = 0; p < w.n_parts; ++p) {
        const Fitq2PartDesc &d = w.host_parts[p];
        fwht128_in_f16(x, w.su + static_cast<int64_t>(p) * w.K, sc.x_f16, M, w.K, act, stream);
        launch_wmma_part(sc.x_f16, w, d, y, M, out_act, stream);
    }
}

void linear_fitq2(const void *x, const Fitq2DeviceView &w, void *y, Ht4Scratch &sc, int64_t M, Act act,
                  Act out_act, hipStream_t stream) {
    if (M < get_wmma_min_m()) {
        linear_fitq2_decode(x, w, y, sc, M, act, out_act, stream);
    } else {
        linear_fitq2_wmma(x, w, y, sc, M, act, out_act, stream);
    }
}

}  // namespace faf::kernels
