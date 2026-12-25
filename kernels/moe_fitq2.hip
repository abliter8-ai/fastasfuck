#include "kernels/moe_fitq2.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/fitq2_swar.h"
#include "kernels/fwht.hpp"
#include "kernels/fwht_device.hpp"
#include "kernels/ht4_device.hpp"
#include "kernels/linear_q4.hpp"
#include "kernels/moe_grouped.hpp"
#include "kernels/wmma.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace faf::kernels {

namespace {

// Must match RouteLayout in kernels/moe_grouped_impl.hiph.
struct Fitq2RouteLayout {
    int64_t S, E, Tmax, WTmax, XTmax;
    __host__ __device__ int64_t offsets() const { return 4; }
    __host__ __device__ int64_t slots() const { return offsets() + E + 2; }
    __host__ __device__ int64_t tile_bucket() const { return slots() + S; }
    __host__ __device__ int64_t tile_start() const { return tile_bucket() + Tmax; }
    __host__ __device__ int64_t wtile_bucket() const { return tile_start() + Tmax; }
    __host__ __device__ int64_t wtile_start() const { return wtile_bucket() + WTmax; }
};

__host__ __device__ inline Fitq2RouteLayout fitq2_route_layout(int64_t S, int64_t E) {
    const int64_t R = kMoeTileRows;
    const int64_t RW = kMoeWmmaTileRows;
    const int64_t RX = kMoeWmmaWideRows;
    const int64_t Tmax = S <= 0 ? 0 : (S < S / R + E + 2 ? S : S / R + E + 2);
    const int64_t WTmax = S <= 0 ? 0 : (S < S / RW + E + 2 ? S : S / RW + E + 2);
    const int64_t XTmax = S <= 0 ? 0 : (S < S / RX + E + 2 ? S : S / RX + E + 2);
    return {S, E, Tmax, WTmax, XTmax};
}

__device__ __forceinline__ float fitq2_moe_xor16(float v) {
    const int i = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlanex16(i, i, 0x76543210u, 0xfedcba98u, true, false));
}

__device__ __forceinline__ uint4 fitq2_moe_srow_pair(uint32_t w0, uint32_t w1, _Float16 ch) {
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
__device__ __forceinline__ uint4 moe_decode_half_ct(const uint32_t *__restrict__ tp, int32_t rt_code_id,
                                                    int row, int half, _Float16 ch) {
    uint32_t w0, w1;
    if constexpr (CODE_ID != 0) {
        fitq2::decode_half_by_id(CODE_ID, tp, row, half, w0, w1);
    } else {
        fitq2::decode_half_by_id(rt_code_id, tp, row, half, w0, w1);
    }
    return fitq2_moe_srow_pair(w0, w1, ch);
}

__device__ __forceinline__ wmma_f16x16 moe_wmma_swap_half(wmma_f16x16 v) {
    const wmma_u32x8 u = __builtin_bit_cast(wmma_u32x8, v);
    wmma_u32x8 o;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        o[k] = (uint32_t)__builtin_amdgcn_permlanex16((int)u[k], (int)u[k], 0x76543210u, 0xfedcba98u, true, false);
    }
    return __builtin_bit_cast(wmma_f16x16, o);
}

template <int CODE_ID>
__device__ __forceinline__ void moe_decode_row_ct(const uint32_t *__restrict__ tp, int32_t rt_code_id, int row,
                                                  uint32_t (&r4)[4]) {
    if constexpr (CODE_ID != 0) {
        fitq2::decode_row_by_id(CODE_ID, tp, row, r4);
    } else {
        fitq2::decode_row_by_id(rt_code_id, tp, row, r4);
    }
}

template <int CODE_ID>
__device__ __forceinline__ wmma_f16x16 moe_decode_wmma_b_ct(const uint32_t *__restrict__ tp, int32_t rt_code_id,
                                                            int row, _Float16 ch) {
    uint32_t r4[4];
    moe_decode_row_ct<CODE_ID>(tp, rt_code_id, row, r4);
    const uint4 lo = fitq2_moe_srow_pair(r4[0], r4[1], ch);
    const uint4 hi = fitq2_moe_srow_pair(r4[2], r4[3], ch);
    const wmma_u32x8 bv = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    return __builtin_bit_cast(wmma_f16x16, bv);
}

__device__ __forceinline__ float clamped_relu2_val(float x, float cs) {
    if (x <= 0.0f) return 0.0f;
    const float c = cs * tanhf(x / cs);
    const float r = fmaxf(0.0f, c);
    return r * r;
}

__device__ __forceinline__ float moe_wave32_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return v;
}

// ============================================================================
// Solo Raw Decode Kernel (M = 1 or small A): writes y_rot[slot, n] (FP32) * (unit * srow)
// ============================================================================

template <int KS, bool Fast4>
__global__ void __launch_bounds__(KS * 32, 4) HT4_CUMODE
    fitq2_experts_raw_decode_kernel(const uint16_t *__restrict__ x_rot_f16, const uint8_t *__restrict__ q_bytes,
                                    const float *__restrict__ srow, const Fitq2PartDesc *__restrict__ parts,
                                    const int32_t *__restrict__ ids, float *__restrict__ y_rot, int64_t E,
                                    int64_t N_e, int64_t K, int64_t A, uint32_t *__restrict__ err) {
    const int64_t n_tile = (int64_t)blockIdx.x;
    const int64_t slot = (int64_t)blockIdx.z * A + (int64_t)blockIdx.y;
    const int wave_id = ht4_uniform_i32((int)(threadIdx.x >> 5));
    const int lane = (int)(threadIdx.x & 31);
    const int32_t eid = ht4_uniform_i32(ids[slot]);

    if (eid < 0 || eid >= E) {
        if (n_tile == 0 && wave_id == 0 && lane == 0) ht4_record_bad_expert(err, eid, slot);
        if (wave_id == 0 && lane < 16) {
            y_rot[slot * N_e + n_tile * 16 + lane] = __int_as_float(0x7fc00000);
        }
        return;
    }

    const Fitq2PartDesc desc = parts[eid];
    const int32_t code_id = ht4_uniform_i32(desc.code_id);
    const uint32_t words_u32 = (uint32_t)ht4_uniform_i32((int)desc.words_u32);
    const _Float16 ch = (_Float16)desc.centre;
    const int64_t k_tiles = K >> 4;
    const int row_in_tile = lane & 15;
    const int half = lane >> 4;

    const uint32_t *w_base = reinterpret_cast<const uint32_t *>(q_bytes + desc.q_off);
    const uint32_t *w_ptr = ht4_uniform_ptr(w_base + (n_tile * k_tiles + wave_id) * words_u32);
    const uint32_t x_lane_off = ht4_saddr_off(half ? 16u : 0u);
    const uint16_t *x_ptr = ht4_uniform_ptr(x_rot_f16 + slot * K + ((int64_t)wave_id << 4));

    auto run_solo = [&](auto cid_c) -> float {
        constexpr int CID = decltype(cid_c)::value;
        float a = 0.0f;
        const uint32_t *wp = w_ptr;
        const uint16_t *xp = x_ptr;
        for (int64_t tk = wave_id; tk < k_tiles; tk += KS) {
            const uint4 xv = ht4_load_u4_saddr(xp, x_lane_off);
            const uint4 wh = moe_decode_half_ct<CID>(wp, code_id, row_in_tile, half, ch);
            a = ht4_fdot2_u32(wh.x, xv.x, a);
            a = ht4_fdot2_u32(wh.y, xv.y, a);
            a = ht4_fdot2_u32(wh.z, xv.z, a);
            a = ht4_fdot2_u32(wh.w, xv.w, a);
            wp = ht4_uniform_ptr(wp + (int64_t)KS * words_u32);
            xp = ht4_uniform_ptr(xp + KS * 16);
        }
        return a;
    };
    float acc = 0.0f;
    switch (code_id) {
        case fitq2::CODE_FQ2P5: acc = run_solo(std::integral_constant<int, fitq2::CODE_FQ2P5>{}); break;
        case fitq2::CODE_FQ3:   acc = run_solo(std::integral_constant<int, fitq2::CODE_FQ3>{}); break;
        case fitq2::CODE_FQ3P5: acc = run_solo(std::integral_constant<int, fitq2::CODE_FQ3P5>{}); break;
        case fitq2::CODE_FQ4:   acc = run_solo(std::integral_constant<int, fitq2::CODE_FQ4>{}); break;
        default:
            if constexpr (!Fast4) acc = run_solo(std::integral_constant<int, 0>{});
            break;
    }
    acc += fitq2_moe_xor16(acc);

    __shared__ float lds[KS][16];
    if (lane < 16) lds[wave_id][lane] = acc;
    __syncthreads();

    if (wave_id == 0 && lane < 16) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < KS; ++w) sum += lds[w][lane];
        const int64_t n = n_tile * 16 + lane;
        y_rot[slot * N_e + n] = sum * (desc.unit * srow[desc.row_off + n]);
    }
}

// ============================================================================
// Small-M Deduplicated Decode Kernel (SlotBatch=4, 0-ULP identical to solo M=1)
// ============================================================================

template <int KS, int CODE_ID, int SB = 4>
__device__ __forceinline__ void dedup_batch_loop(const uint16_t *__restrict__ x_rot_f16, const uint32_t *__restrict__ w_base,
                                                 const int32_t *__restrict__ slots, int r0, int batch, int64_t n_tile,
                                                 int64_t K, int wave_id, int lane, int32_t code_id, uint32_t words_u32,
                                                 _Float16 ch, const float row_scale, float *__restrict__ y_rot, int64_t N_e,
                                                 float (&lds)[KS][16]) {
    const int64_t k_tiles = K >> 4;
    const int row_in_tile = lane & 15;
    const int half = lane >> 4;
    const uint32_t x_lane_off = ht4_saddr_off(half ? 16u : 0u);
    const uint32_t *w_ptr = ht4_uniform_ptr(w_base + (n_tile * k_tiles + wave_id) * words_u32);

    const uint16_t *x_ptrs[SB];
#pragma unroll
    for (int b = 0; b < SB; ++b) {
        x_ptrs[b] = (b < batch)
                        ? ht4_uniform_ptr(x_rot_f16 + (int64_t)slots[r0 + b] * K + ((int64_t)wave_id << 4))
                        : nullptr;
    }

    float acc[SB];
#pragma unroll
    for (int b = 0; b < SB; ++b) acc[b] = 0.0f;

    for (int64_t tk = wave_id; tk < k_tiles; tk += KS) {
        uint4 xvs[SB];
#pragma unroll
        for (int b = 0; b < SB; ++b) {
            if (x_ptrs[b] != nullptr) {
                xvs[b] = ht4_load_u4_saddr(x_ptrs[b], x_lane_off);
            }
        }
        const uint4 wh = moe_decode_half_ct<CODE_ID>(w_ptr, code_id, row_in_tile, half, ch);
#pragma unroll
        for (int b = 0; b < SB; ++b) {
            if (x_ptrs[b] != nullptr) {
                acc[b] = ht4_fdot2_u32(wh.x, xvs[b].x, acc[b]);
                acc[b] = ht4_fdot2_u32(wh.y, xvs[b].y, acc[b]);
                acc[b] = ht4_fdot2_u32(wh.z, xvs[b].z, acc[b]);
                acc[b] = ht4_fdot2_u32(wh.w, xvs[b].w, acc[b]);
                x_ptrs[b] = ht4_uniform_ptr(x_ptrs[b] + KS * 16);
            }
        }
        w_ptr = ht4_uniform_ptr(w_ptr + (int64_t)KS * words_u32);
    }

    const int64_t n = n_tile * 16 + lane;
#pragma unroll
    for (int b = 0; b < SB; ++b) {
        if (b < batch) {
            acc[b] += fitq2_moe_xor16(acc[b]);
            if (lane < 16) lds[wave_id][lane] = acc[b];
            __syncthreads();
            if (wave_id == 0 && lane < 16) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < KS; ++w) sum += lds[w][lane];
                y_rot[(int64_t)slots[r0 + b] * N_e + n] = sum * row_scale;
            }
            if (b + 1 < batch) __syncthreads();
        }
    }
}

template <int KS, bool Fast4>
__global__ void __launch_bounds__(KS * 32, 4) HT4_CUMODE
    fitq2_experts_raw_dedup_kernel(const uint16_t *__restrict__ x_rot_f16, const uint8_t *__restrict__ q_bytes,
                                   const float *__restrict__ srow, const Fitq2PartDesc *__restrict__ parts,
                                   const int32_t *__restrict__ ws, float *__restrict__ y_rot, int64_t S, int64_t E,
                                   int64_t N_e, int64_t K) {
    const int32_t n_unique = ht4_uniform_i32(ws[0]);
    const int u = (int)blockIdx.y;
    if (u >= n_unique) return;

    const int32_t *u_expert = ws + 1;
    const int32_t *u_count = u_expert + S;
    const int32_t *u_slots = u_count + S;

    const int32_t eid = ht4_uniform_i32(u_expert[u]);
    const int cnt = ht4_uniform_i32(min((int)u_count[u], kSmallDedupMaxM));
    const int32_t *slots = u_slots + u * kSmallDedupMaxM;
    const int64_t n_tile = (int64_t)blockIdx.x;
    const int wave_id = ht4_uniform_i32((int)(threadIdx.x >> 5));
    const int lane = (int)(threadIdx.x & 31);

    if (eid < 0 || eid >= E) {
        if (wave_id == 0 && lane < 16) {
            const float qnan = __int_as_float(0x7fc00000);
            for (int r = 0; r < cnt; ++r) y_rot[(int64_t)slots[r] * N_e + n_tile * 16 + lane] = qnan;
        }
        return;
    }

    const Fitq2PartDesc desc = parts[eid];
    const int32_t code_id = ht4_uniform_i32(desc.code_id);
    const uint32_t words_u32 = (uint32_t)ht4_uniform_i32((int)desc.words_u32);
    const _Float16 ch = (_Float16)desc.centre;
    const uint32_t *w_base = reinterpret_cast<const uint32_t *>(q_bytes + desc.q_off);
    const int64_t n = n_tile * 16 + lane;
    const float rs = (lane < 16) ? (desc.unit * srow[desc.row_off + n]) : 0.0f;

    __shared__ float lds[KS][16];

    auto run_code = [&](auto cid_c) {
        constexpr int CID = decltype(cid_c)::value;
        if (cnt == 1) {
            dedup_batch_loop<KS, CID, 1>(x_rot_f16, w_base, slots, 0, 1, n_tile, K, wave_id, lane, code_id,
                                         words_u32, ch, rs, y_rot, N_e, lds);
            return;
        }
        for (int r0 = 0; r0 < cnt; r0 += 4) {
            const int batch = (cnt - r0 < 4) ? (cnt - r0) : 4;
            dedup_batch_loop<KS, CID, 4>(x_rot_f16, w_base, slots, r0, batch, n_tile, K, wave_id, lane, code_id,
                                         words_u32, ch, rs, y_rot, N_e, lds);
            if (r0 + 4 < cnt) __syncthreads();
        }
    };

    switch (code_id) {
        case fitq2::CODE_FQ4:   run_code(std::integral_constant<int, fitq2::CODE_FQ4>{}); break;
        case fitq2::CODE_FQ3:   run_code(std::integral_constant<int, fitq2::CODE_FQ3>{}); break;
        case fitq2::CODE_FQ3P5: run_code(std::integral_constant<int, fitq2::CODE_FQ3P5>{}); break;
        case fitq2::CODE_FQ2P5: run_code(std::integral_constant<int, fitq2::CODE_FQ2P5>{}); break;
        default:
            if constexpr (!Fast4) run_code(std::integral_constant<int, 0>{});
            break;
    }
}

// ============================================================================
// Slot Output Kernels for Solo & Dedup Paths
// ============================================================================

template <typename OutT, bool ClampedRelu2>
__global__ void __launch_bounds__(128, 4)
    fitq2_experts_fwht_out_slots_kernel(const float *__restrict__ y_rot, const float *__restrict__ sv,
                                        const int32_t *__restrict__ ids, int64_t E, OutT *__restrict__ y_out,
                                        int64_t S, int64_t N_e, float clamp_scale) {
    const int64_t blk = (int64_t)blockIdx.x * 4 + (int64_t)(threadIdx.x >> 5);
    if (blk * 128 >= N_e) return;
    const int lane = (int)(threadIdx.x & 31);
    const int64_t col0 = blk * 128 + (int64_t)lane * 4;

    for (int64_t slot = (int64_t)blockIdx.y; slot < S; slot += (int64_t)gridDim.y) {
        const int32_t eid = ids[slot];
        if (eid < 0 || eid >= E) continue;
        const float4 raw = *reinterpret_cast<const float4 *>(y_rot + slot * N_e + col0);
        float v0 = raw.x, v1 = raw.y, v2 = raw.z, v3 = raw.w;
        fwht128_wave(v0, v1, v2, v3, lane);
        float4 sv4 = sv ? *reinterpret_cast<const float4 *>(sv + (int64_t)eid * N_e + col0)
                        : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        v0 *= kInvSqrt128 * sv4.x;
        v1 *= kInvSqrt128 * sv4.y;
        v2 *= kInvSqrt128 * sv4.z;
        v3 *= kInvSqrt128 * sv4.w;
        OutT *yp = y_out + slot * N_e + col0;
        if constexpr (ClampedRelu2) {
            auto fn = [&](float x) {
                if constexpr (sizeof(OutT) == 2) x = fwht_bf16_to_f32(fwht_f32_to_bf16(x));
                return clamped_relu2_val(x, clamp_scale);
            };
            v0 = fn(v0); v1 = fn(v1); v2 = fn(v2); v3 = fn(v3);
        }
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
// Reduce (+ optional RMSNorm) after combine (matches moe_mxfp4.hip exactly)
// ============================================================================

template <typename PartialT>
__device__ __forceinline__ float load_partial_elem(const PartialT *p, int64_t idx) {
    if constexpr (sizeof(PartialT) == 2) {
        return __uint_as_float(static_cast<uint32_t>(p[idx]) << 16);
    } else {
        return p[idx];
    }
}

template <typename OutT, typename PartialT>
__launch_bounds__(256) __global__
    void fitq2_combine_reduce_kernel(const PartialT *__restrict__ partial, const int32_t *__restrict__ ids,
                                     const float *__restrict__ coef, int64_t E, int64_t M, int64_t A,
                                     int64_t K_out, OutT *__restrict__ y) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = M * K_out;
    if (idx >= total) return;
    const int64_t m = idx / K_out;
    const int64_t n = idx - m * K_out;
    float acc = 0.0f;
    for (int64_t a = 0; a < A; ++a) {
        const int64_t ma = m * A + a;
        const int32_t eid = ids[ma];
        const float c = coef[ma];
        if (eid >= 0 && eid < E && c != 0.0f) {
            acc += c * load_partial_elem(partial, ma * K_out + n);
        }
    }
    if constexpr (sizeof(OutT) == 2) {
        reinterpret_cast<uint16_t *>(y)[idx] = fwht_f32_to_bf16(acc);
    } else {
        reinterpret_cast<float *>(y)[idx] = acc;
    }
}

template <typename OutT, typename PartialT>
__launch_bounds__(256) __global__
    void fitq2_combine_reduce_rmsnorm_kernel(const PartialT *__restrict__ partial, const int32_t *__restrict__ ids,
                                             const float *__restrict__ coef, int64_t E, int64_t M, int64_t A,
                                             int64_t K_out, const float *__restrict__ norm_w, float eps,
                                             OutT *__restrict__ y) {
    __shared__ float s_red[8];
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float vals[8];
    float ss = 0.0f;
    int k = 0;
    for (int64_t n = tid; n < K_out; n += 256, ++k) {
        float acc = 0.0f;
        for (int64_t a = 0; a < A; ++a) {
            const int64_t ma = m * A + a;
            const int32_t eid = ids[ma];
            const float c = coef[ma];
            if (eid >= 0 && eid < E && c != 0.0f) {
                acc += c * load_partial_elem(partial, ma * K_out + n);
            }
        }
        const float v = (sizeof(OutT) == 2) ? fwht_bf16_to_f32(fwht_f32_to_bf16(acc)) : acc;
        vals[k] = v;
        ss += v * v;
    }
    ss = moe_wave32_sum(ss);
    if (lane == 0) s_red[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float s = (lane < 8) ? s_red[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) s += __shfl_down(s, off, 32);
        if (lane == 0) s_red[0] = rsqrtf(s / static_cast<float>(K_out) + eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    k = 0;
    for (int64_t n = tid; n < K_out; n += 256, ++k) {
        const float out_f = vals[k] * inv * norm_w[n];
        if constexpr (sizeof(OutT) == 2) {
            reinterpret_cast<uint16_t *>(y)[m * K_out + n] = fwht_f32_to_bf16(out_f);
        } else {
            reinterpret_cast<float *>(y)[m * K_out + n] = out_f;
        }
    }
}

template <typename PartialT>
void launch_fitq2_combine_reduce(const PartialT *partial, const int32_t *ids, const float *coef, int64_t E,
                                 int64_t M, int64_t A, int64_t K_out, void *y, Act act, const float *norm_w,
                                 float norm_eps, hipStream_t stream) {
    if (norm_w != nullptr) {
        FAF_CHECK(K_out <= 2048, "fitq2_combine_reduce: K_out=", K_out, " > 2048 with rmsnorm");
        if (act == Act::BF16) {
            hipLaunchKernelGGL((fitq2_combine_reduce_rmsnorm_kernel<uint16_t, PartialT>),
                               dim3((unsigned)M), dim3(256), 0, stream,
                               partial, ids, coef, E, M, A, K_out, norm_w, norm_eps, static_cast<uint16_t *>(y));
        } else {
            hipLaunchKernelGGL((fitq2_combine_reduce_rmsnorm_kernel<float, PartialT>),
                               dim3((unsigned)M), dim3(256), 0, stream,
                               partial, ids, coef, E, M, A, K_out, norm_w, norm_eps, static_cast<float *>(y));
        }
    } else {
        const dim3 grid((unsigned)((M * K_out + 255) / 256));
        if (act == Act::BF16) {
            hipLaunchKernelGGL((fitq2_combine_reduce_kernel<uint16_t, PartialT>), grid, dim3(256), 0, stream,
                               partial, ids, coef, E, M, A, K_out, static_cast<uint16_t *>(y));
        } else {
            hipLaunchKernelGGL((fitq2_combine_reduce_kernel<float, PartialT>), grid, dim3(256), 0, stream,
                               partial, ids, coef, E, M, A, K_out, static_cast<float *>(y));
        }
    }
    FAF_HIP_CHECK_LAUNCH("fitq2_combine_reduce");
}

// ============================================================================
// Grouped Activation Input FWHT-128 -> F16 (reads grouped `h[s_idx * h_ld]`)
// ============================================================================

template <typename InT>
__global__ void __launch_bounds__(128, 4)
    fitq2_fwht128_in_grouped_f16_kernel(const InT *__restrict__ h, const float *__restrict__ su,
                                        const int32_t *__restrict__ ids, const int32_t *__restrict__ ws,
                                        uint16_t *__restrict__ h_rot_f16, int64_t S, int64_t E, int64_t K,
                                        int64_t h_ld) {
    const int64_t blk = (int64_t)blockIdx.x * 4 + (int64_t)(threadIdx.x >> 5);
    if (blk * 128 >= K) return;
    const int lane = (int)(threadIdx.x & 31);
    const int64_t col0 = blk * 128 + (int64_t)lane * 4;
    const Fitq2RouteLayout L = fitq2_route_layout(S, E);
    const int32_t *slots = ws + L.slots();

    for (int64_t s_idx = (int64_t)blockIdx.y; s_idx < S; s_idx += (int64_t)gridDim.y) {
        const int32_t ma = slots[s_idx];
        const int32_t eid = ids[ma];
        if (eid < 0 || eid >= E) continue;
        const float4 s4 = *reinterpret_cast<const float4 *>(su + (int64_t)eid * K + col0);
        float v0, v1, v2, v3;
        if constexpr (sizeof(InT) == 2) {
            const uint2 raw = *reinterpret_cast<const uint2 *>(h + s_idx * h_ld + col0);
            v0 = fwht_bf16_to_f32((uint16_t)(raw.x & 0xFFFFu));
            v1 = fwht_bf16_to_f32((uint16_t)(raw.x >> 16));
            v2 = fwht_bf16_to_f32((uint16_t)(raw.y & 0xFFFFu));
            v3 = fwht_bf16_to_f32((uint16_t)(raw.y >> 16));
        } else {
            const float4 raw = *reinterpret_cast<const float4 *>(h + s_idx * h_ld + col0);
            v0 = raw.x; v1 = raw.y; v2 = raw.z; v3 = raw.w;
        }
        v0 *= s4.x; v1 *= s4.y; v2 *= s4.z; v3 *= s4.w;
        fwht128_wave(v0, v1, v2, v3, lane);
        v0 *= kInvSqrt128; v1 *= kInvSqrt128; v2 *= kInvSqrt128; v3 *= kInvSqrt128;
        uint2 out;
        out.x = (uint32_t)fwht_f32_to_f16(v0) | ((uint32_t)fwht_f32_to_f16(v1) << 16);
        out.y = (uint32_t)fwht_f32_to_f16(v2) | ((uint32_t)fwht_f32_to_f16(v3) << 16);
        *reinterpret_cast<uint2 *>(h_rot_f16 + s_idx * K + col0) = out;
    }
}

// ============================================================================
// Fused FITQ2-to-WMMA Grouped MoE Kernel (BM=64, BN=128, BK=32)
//   IsGather == true: reads x_rot_f16[slots[tile_s0 + r]], fuses H_128 * sv + clamped_relu2 -> out[(tile_s0 + r) * o_ld]
//   IsGather == false: reads h_rot_f16[tile_s0 + r], fuses H_128 * sv -> out[slots[tile_s0 + r] * N_e] (BF16/F32 partial)
// ============================================================================

template <int CODE_ID>
__device__ __forceinline__ void grouped_wmma_kloop(const uint16_t *__restrict__ xs_base, const uint32_t *__restrict__ w_base,
                                                     int64_t n_tile0, int64_t n_tile1, int64_t k_tiles, int64_t K,
                                                     uint32_t words_u32, int row_in_tile, _Float16 ch, int wr0, int tid,
                                                     const uint16_t *__restrict__ x_rot_f16, const int64_t *__restrict__ xoff,
                                                     int rows, int32_t code_id, uint16_t (*smem_xs)[64 * 40],
                                                     wmma_f32x8 (&acc)[2][2]) {
    (void)xs_base;
    constexpr int kLd = 40;
    constexpr int kKTilesPerStep = 2;
    const uint32_t *wp0 = ht4_uniform_ptr(w_base + n_tile0 * k_tiles * words_u32);
    const uint32_t *wp1 = ht4_uniform_ptr(w_base + n_tile1 * k_tiles * words_u32);

    const int xr = tid >> 2;         // 0..63
    const int xc8 = (tid & 3) * 8;   // 0, 8, 16, 24
    const int64_t xrow_off = (xr < rows) ? xoff[xr] : -1;

    uint4 x_pf = (xrow_off >= 0) ? *reinterpret_cast<const uint4 *>(x_rot_f16 + xrow_off + xc8)
                                 : make_uint4(0, 0, 0, 0);
    int buf = 0;
    *reinterpret_cast<uint4 *>(smem_xs[buf] + xr * kLd + xc8) = x_pf;
    lds_barrier();

    for (int64_t k0 = 0; k0 < K; k0 += 32) {
        const bool has_next = (k0 + 32 < K);
        if (has_next) {
            x_pf = (xrow_off >= 0) ? *reinterpret_cast<const uint4 *>(x_rot_f16 + xrow_off + k0 + 32 + xc8)
                                   : make_uint4(0, 0, 0, 0);
        }

        const int half = (int)(threadIdx.x & 31) >> 4;
        const uint32_t *wp_mine = half ? wp1 : wp0;
#pragma unroll
        for (int kk = 0; kk < kKTilesPerStep; ++kk) {
            const wmma_f16x16 b_mine =
                moe_decode_wmma_b_ct<CODE_ID>(wp_mine + kk * words_u32, code_id, row_in_tile, ch);
            const wmma_f16x16 b_other = moe_wmma_swap_half(b_mine);
            const wmma_f16x16 b0 = half ? b_other : b_mine;
            const wmma_f16x16 b1 = half ? b_mine : b_other;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const wmma_f16x16 a = wmma_load_rows_a16_f16(smem_xs[buf] + (wr0 + 16 * i) * kLd + kk * 16, kLd);
                acc[i][0] = wmma_f16(a, b0, acc[i][0]);
                acc[i][1] = wmma_f16(a, b1, acc[i][1]);
            }
        }
        wp0 = ht4_uniform_ptr(wp0 + kKTilesPerStep * words_u32);
        wp1 = ht4_uniform_ptr(wp1 + kKTilesPerStep * words_u32);

        if (has_next) {
            buf ^= 1;
            *reinterpret_cast<uint4 *>(smem_xs[buf] + xr * kLd + xc8) = x_pf;
            lds_barrier();
        }
    }
}

template <bool IsGather, typename OutT, bool Fast4>
__global__ void __launch_bounds__(256, 2) HT4_CUMODE
    fitq2_experts_wmma_grouped_kernel(const uint16_t *__restrict__ x_rot_f16, const uint8_t *__restrict__ q_bytes,
                                      const float *__restrict__ srow, const float *__restrict__ sv,
                                      const Fitq2PartDesc *__restrict__ parts, const int32_t *__restrict__ ws,
                                      int64_t M, int64_t A, int64_t N_e, int64_t K, int64_t o_ld,
                                      OutT *__restrict__ out_ptr, float clamp_scale) {
    constexpr int BM = kMoeWmmaTileRows;  // 64
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int kLd = BK + 8;   // 40
    constexpr int kFwLd = BN + 4; // 132

    const int32_t n_wtiles = ht4_uniform_i32(ws[3]);
    const int64_t wt = (int64_t)blockIdx.y;
    if (wt >= n_wtiles) return;

    const int32_t S = ws[1], E = ws[2];
    const Fitq2RouteLayout L = fitq2_route_layout(S, E);
    const int32_t *offsets = ws + L.offsets();
    const int32_t *slots = ws + L.slots();
    const int32_t *wt_bucket = ws + L.wtile_bucket();
    const int32_t *wt_start = ws + L.wtile_start();

    const int32_t bucket = ht4_uniform_i32(wt_bucket[wt]);
    const int32_t tile_s0 = ht4_uniform_i32(wt_start[wt]);
    const int32_t bucket_end = ht4_uniform_i32(offsets[bucket + 1]);
    const int rows = ht4_uniform_i32(min((int)(bucket_end - tile_s0), BM));
    if (rows <= 0) return;

    const int tid = (int)threadIdx.x;
    const int64_t bn_base = (int64_t)blockIdx.x * BN;
    if (bucket < 0 || bucket >= E) {
        if constexpr (IsGather) {
            for (int r = tid / 32; r < rows; r += 8) {
                const int col0 = (tid & 31) * 4;
                if constexpr (sizeof(OutT) == 2) {
                    *reinterpret_cast<uint2 *>(out_ptr + (int64_t)(tile_s0 + r) * o_ld + bn_base + col0) = make_uint2(0, 0);
                } else {
                    *reinterpret_cast<float4 *>(out_ptr + (int64_t)(tile_s0 + r) * o_ld + bn_base + col0) = make_float4(0, 0, 0, 0);
                }
            }
        }
        return;
    }

    __shared__ union {
        __attribute__((aligned(16))) uint16_t xs[2][BM * kLd];
        float fw[16 * kFwLd];
    } smem;
    __shared__ int64_t xoff[BM];
    __shared__ int32_t s_slot[BM];

    if (tid < rows) {
        const int32_t ma = slots[tile_s0 + tid];
        s_slot[tid] = ma;
        xoff[tid] = IsGather ? ((int64_t)ma * K) : ((int64_t)(tile_s0 + tid) * K);
    }
    lds_barrier();

    const Fitq2PartDesc desc = parts[bucket];
    const int32_t code_id = ht4_uniform_i32(desc.code_id);
    const uint32_t words_u32 = (uint32_t)ht4_uniform_i32((int)desc.words_u32);
    const _Float16 ch = (_Float16)desc.centre;
    const uint32_t *w_base = reinterpret_cast<const uint32_t *>(q_bytes + desc.q_off);

    const int wave = ht4_uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int w_row = wave >> 2;
    const int w_col = wave & 3;
    const int wr0 = w_row * 32;
    const int wc0 = w_col * 32;
    const int row_in_tile = lane & 15;
    const int64_t k_tiles = K >> 4;
    const int64_t n_tile0 = (bn_base + wc0) >> 4;
    const int64_t n_tile1 = n_tile0 + 1;

    wmma_f32x8 acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) acc[i][j] = wmma_f32x8{0, 0, 0, 0, 0, 0, 0, 0};

    switch (code_id) {
        case fitq2::CODE_FQ4:
            grouped_wmma_kloop<fitq2::CODE_FQ4>(nullptr, w_base, n_tile0, n_tile1, k_tiles, K, words_u32,
                                                row_in_tile, ch, wr0, tid, x_rot_f16, xoff, rows, code_id,
                                                smem.xs, acc);
            break;
        case fitq2::CODE_FQ3:
            grouped_wmma_kloop<fitq2::CODE_FQ3>(nullptr, w_base, n_tile0, n_tile1, k_tiles, K, words_u32,
                                                row_in_tile, ch, wr0, tid, x_rot_f16, xoff, rows, code_id,
                                                smem.xs, acc);
            break;
        case fitq2::CODE_FQ3P5:
            grouped_wmma_kloop<fitq2::CODE_FQ3P5>(nullptr, w_base, n_tile0, n_tile1, k_tiles, K, words_u32,
                                                  row_in_tile, ch, wr0, tid, x_rot_f16, xoff, rows, code_id,
                                                  smem.xs, acc);
            break;
        case fitq2::CODE_FQ2P5:
            grouped_wmma_kloop<fitq2::CODE_FQ2P5>(nullptr, w_base, n_tile0, n_tile1, k_tiles, K, words_u32,
                                                  row_in_tile, ch, wr0, tid, x_rot_f16, xoff, rows, code_id,
                                                  smem.xs, acc);
            break;
        default:
            if constexpr (!Fast4) {
                grouped_wmma_kloop<0>(nullptr, w_base, n_tile0, n_tile1, k_tiles, K, words_u32,
                                      row_in_tile, ch, wr0, tid, x_rot_f16, xoff, rows, code_id,
                                      smem.xs, acc);
            }
            break;
    }

    const int col_in_tile = lane & 15;
    const float rs0 = desc.unit * srow[desc.row_off + bn_base + wc0 + col_in_tile];
    const float rs1 = desc.unit * srow[desc.row_off + bn_base + wc0 + 16 + col_in_tile];

    const int64_t fw_col0 = bn_base + (int64_t)lane * 4;
    float4 sv4 = sv ? *reinterpret_cast<const float4 *>(sv + desc.row_off + fw_col0)
                    : make_float4(1.0f, 1.0f, 1.0f, 1.0f);

    lds_barrier();
    constexpr int kStrips = BM / 16;  // 4
#pragma unroll
    for (int cm = 0; cm < kStrips; ++cm) {
        if (cm * 16 >= rows) break;
        const int target_w_row = cm / 2;
        const int target_i = cm % 2;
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
            const int r = cm * 16 + lr;
            if (r < rows) {
                const float4 raw = *reinterpret_cast<const float4 *>(smem.fw + lr * kFwLd + lane * 4);
                float v0 = raw.x, v1 = raw.y, v2 = raw.z, v3 = raw.w;
                fwht128_wave(v0, v1, v2, v3, lane);
                v0 *= kInvSqrt128 * sv4.x;
                v1 *= kInvSqrt128 * sv4.y;
                v2 *= kInvSqrt128 * sv4.z;
                v3 *= kInvSqrt128 * sv4.w;
                if constexpr (IsGather) {
                    auto fn = [&](float x) {
                        if constexpr (sizeof(OutT) == 2) x = fwht_bf16_to_f32(fwht_f32_to_bf16(x));
                        return clamped_relu2_val(x, clamp_scale);
                    };
                    v0 = fn(v0); v1 = fn(v1); v2 = fn(v2); v3 = fn(v3);
                }
                const int64_t dst_row = IsGather ? (int64_t)(tile_s0 + r) : (int64_t)s_slot[r];
                OutT *yp = out_ptr + dst_row * o_ld + fw_col0;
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
        if (cm + 1 < kStrips && (cm + 1) * 16 < rows) lds_barrier();
    }
}


// ============================================================================
// 4-Wave (128-thread) Small-Bucket Grouped MoE WMMA Kernel (S/E < 24)
// Cuts redundant weight loads & SWAR decodes in half vs 8-wave kernel on
// sparse verify batches (e.g. B=16+MTP, M=48..64) and 512-tok prefill chunks.
// ============================================================================

template <int CODE_ID, int TM>
__device__ __forceinline__ void grouped_wmma_small_kloop(
    const uint32_t *__restrict__ w_base, int64_t n_tile0, int64_t n_tile1, int64_t k_tiles,
    int64_t K, uint32_t words_u32, int row_in_tile, _Float16 ch, int tid,
    const uint16_t *__restrict__ x_rot_f16, const int64_t *__restrict__ xoff,
    int r_base, int step_rows, int32_t code_id, uint16_t (*smem_xs)[32 * 40],
    wmma_f32x8 (&acc)[TM][2]) {
    constexpr int kLd = 40;
    constexpr int kKTilesPerStep = 2;
    const uint32_t *wp0 = ht4_uniform_ptr(w_base + n_tile0 * k_tiles * words_u32);
    const uint32_t *wp1 = ht4_uniform_ptr(w_base + n_tile1 * k_tiles * words_u32);

    const bool active_x = (TM == 2) || (tid < 64);
    const int xr = tid >> 2;
    const int xc8 = (tid & 3) * 8;
    const int64_t xrow_off = (active_x && xr < step_rows) ? xoff[r_base + xr] : -1;

    uint4 x_pf = (xrow_off >= 0) ? *reinterpret_cast<const uint4 *>(x_rot_f16 + xrow_off + xc8)
                                 : make_uint4(0, 0, 0, 0);
    int buf = 0;
    if (active_x) *reinterpret_cast<uint4 *>(smem_xs[buf] + xr * kLd + xc8) = x_pf;
    lds_barrier();

    const int half = (tid & 31) >> 4;
    for (int64_t k0 = 0; k0 < K; k0 += 32) {
        const bool has_next = (k0 + 32 < K);
        if (has_next && active_x) {
            x_pf = (xrow_off >= 0) ? *reinterpret_cast<const uint4 *>(x_rot_f16 + xrow_off + k0 + 32 + xc8)
                                   : make_uint4(0, 0, 0, 0);
        }
        const uint32_t *wp_mine = half ? wp1 : wp0;

#pragma unroll
        for (int kk = 0; kk < kKTilesPerStep; ++kk) {
            const wmma_f16x16 b_mine =
                moe_decode_wmma_b_ct<CODE_ID>(wp_mine + kk * words_u32, code_id, row_in_tile, ch);
            const wmma_f16x16 b_other = moe_wmma_swap_half(b_mine);
            const wmma_f16x16 b0 = half ? b_other : b_mine;
            const wmma_f16x16 b1 = half ? b_mine : b_other;
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const wmma_f16x16 a = wmma_load_rows_a16_f16(smem_xs[buf] + (16 * i) * kLd + kk * 16, kLd);
                acc[i][0] = wmma_f16(a, b0, acc[i][0]);
                acc[i][1] = wmma_f16(a, b1, acc[i][1]);
            }
        }
        wp0 = ht4_uniform_ptr(wp0 + kKTilesPerStep * words_u32);
        wp1 = ht4_uniform_ptr(wp1 + kKTilesPerStep * words_u32);

        if (has_next) {
            buf ^= 1;
            if (active_x) *reinterpret_cast<uint4 *>(smem_xs[buf] + xr * kLd + xc8) = x_pf;
            lds_barrier();
        }
    }
}

template <bool IsGather, typename OutT, bool Fast4>
__global__ void __launch_bounds__(128, 4) HT4_CUMODE
    fitq2_experts_wmma_grouped_small_kernel(const uint16_t *__restrict__ x_rot_f16, const uint8_t *__restrict__ q_bytes,
                                            const float *__restrict__ srow, const float *__restrict__ sv,
                                            const Fitq2PartDesc *__restrict__ parts, const int32_t *__restrict__ ws,
                                            int64_t M, int64_t A, int64_t N_e, int64_t K, int64_t o_ld,
                                            OutT *__restrict__ out_ptr, float clamp_scale) {
    (void)M; (void)A; (void)N_e;
    constexpr int BM = kMoeWmmaTileRows;  // 64
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int kLd = BK + 8;   // 40
    constexpr int kFwLd = BN + 4; // 132

    const int32_t n_wtiles = ht4_uniform_i32(ws[3]);
    const int64_t wt = (int64_t)blockIdx.y;
    if (wt >= n_wtiles) return;

    const int32_t S = ws[1], E = ws[2];
    const Fitq2RouteLayout L = fitq2_route_layout(S, E);
    const int32_t *offsets = ws + L.offsets();
    const int32_t *slots = ws + L.slots();
    const int32_t *wt_bucket = ws + L.wtile_bucket();
    const int32_t *wt_start = ws + L.wtile_start();

    const int32_t bucket = ht4_uniform_i32(wt_bucket[wt]);
    const int32_t tile_s0 = ht4_uniform_i32(wt_start[wt]);
    const int32_t bucket_end = ht4_uniform_i32(offsets[bucket + 1]);
    const int rows = ht4_uniform_i32(min((int)(bucket_end - tile_s0), BM));
    if (rows <= 0) return;

    const int tid = (int)threadIdx.x;
    const int64_t bn_base = (int64_t)blockIdx.x * BN;
    if (bucket < 0 || bucket >= E) {
        if constexpr (IsGather) {
            for (int r = tid / 32; r < rows; r += 4) {
                const int col0 = (tid & 31) * 4;
                if constexpr (sizeof(OutT) == 2) {
                    *reinterpret_cast<uint2 *>(out_ptr + (int64_t)(tile_s0 + r) * o_ld + bn_base + col0) = make_uint2(0, 0);
                } else {
                    *reinterpret_cast<float4 *>(out_ptr + (int64_t)(tile_s0 + r) * o_ld + bn_base + col0) = make_float4(0, 0, 0, 0);
                }
            }
        }
        return;
    }

    __shared__ union {
        __attribute__((aligned(16))) uint16_t xs[2][32 * kLd];
        float fw[16 * kFwLd];
    } smem;
    __shared__ int64_t xoff[BM];
    __shared__ int32_t s_slot[BM];

    if (tid < rows) {
        const int32_t ma = slots[tile_s0 + tid];
        s_slot[tid] = ma;
        xoff[tid] = IsGather ? ((int64_t)ma * K) : ((int64_t)(tile_s0 + tid) * K);
    }
    lds_barrier();

    const Fitq2PartDesc desc = parts[bucket];
    const int32_t code_id = ht4_uniform_i32(desc.code_id);
    const uint32_t words_u32 = (uint32_t)ht4_uniform_i32((int)desc.words_u32);
    const _Float16 ch = (_Float16)desc.centre;
    const uint32_t *w_base = reinterpret_cast<const uint32_t *>(q_bytes + desc.q_off);

    const int wave = ht4_uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int wc0 = wave * 32;
    const int row_in_tile = lane & 15;
    const int col_in_tile = lane & 15;
    const int64_t k_tiles = K >> 4;
    const int64_t n_tile0 = (bn_base + wc0) >> 4;
    const int64_t n_tile1 = n_tile0 + 1;

    const float rs0 = desc.unit * srow[desc.row_off + bn_base + wc0 + col_in_tile];
    const float rs1 = desc.unit * srow[desc.row_off + bn_base + wc0 + 16 + col_in_tile];
    const int64_t fw_col0 = bn_base + (int64_t)lane * 4;
    const float4 sv4 = sv ? *reinterpret_cast<const float4 *>(sv + desc.row_off + fw_col0)
                          : make_float4(1.0f, 1.0f, 1.0f, 1.0f);

    auto write_strip = [&](int r_base, int strip_rows, const wmma_f32x8 &c0, const wmma_f32x8 &c1) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int lr = wmma_c_row(v);
            smem.fw[lr * kFwLd + wc0 + col_in_tile] = c0[v] * rs0;
            smem.fw[lr * kFwLd + wc0 + 16 + col_in_tile] = c1[v] * rs1;
        }
        lds_barrier();
        for (int lr = wave; lr < strip_rows; lr += 4) {
            const int r = r_base + lr;
            const float4 raw = *reinterpret_cast<const float4 *>(smem.fw + lr * kFwLd + lane * 4);
            float v0 = raw.x, v1 = raw.y, v2 = raw.z, v3 = raw.w;
            fwht128_wave(v0, v1, v2, v3, lane);
            v0 *= kInvSqrt128 * sv4.x;
            v1 *= kInvSqrt128 * sv4.y;
            v2 *= kInvSqrt128 * sv4.z;
            v3 *= kInvSqrt128 * sv4.w;
            if constexpr (IsGather) {
                auto fn = [&](float x) {
                    if constexpr (sizeof(OutT) == 2) x = fwht_bf16_to_f32(fwht_f32_to_bf16(x));
                    return clamped_relu2_val(x, clamp_scale);
                };
                v0 = fn(v0); v1 = fn(v1); v2 = fn(v2); v3 = fn(v3);
            }
            const int64_t dst_row = IsGather ? (int64_t)(tile_s0 + r) : (int64_t)s_slot[r];
            OutT *yp = out_ptr + dst_row * o_ld + fw_col0;
            if constexpr (sizeof(OutT) == 2) {
                uint2 out;
                out.x = (uint32_t)fwht_f32_to_bf16(v0) | ((uint32_t)fwht_f32_to_bf16(v1) << 16);
                out.y = (uint32_t)fwht_f32_to_bf16(v2) | ((uint32_t)fwht_f32_to_bf16(v3) << 16);
                *reinterpret_cast<uint2 *>(yp) = out;
            } else {
                *reinterpret_cast<float4 *>(yp) = make_float4(v0, v1, v2, v3);
            }
        }
    };

    for (int r_base = 0; r_base < rows; r_base += 32) {
        const int step_rows = min(32, rows - r_base);
        if (step_rows <= 16) {
            wmma_f32x8 acc[1][2];
            acc[0][0] = wmma_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
            acc[0][1] = wmma_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
            switch (code_id) {
                case fitq2::CODE_FQ4:   grouped_wmma_small_kloop<fitq2::CODE_FQ4, 1>(w_base, n_tile0, n_tile1, k_tiles, K, words_u32, row_in_tile, ch, tid, x_rot_f16, xoff, r_base, step_rows, code_id, smem.xs, acc); break;
                case fitq2::CODE_FQ3:   grouped_wmma_small_kloop<fitq2::CODE_FQ3, 1>(w_base, n_tile0, n_tile1, k_tiles, K, words_u32, row_in_tile, ch, tid, x_rot_f16, xoff, r_base, step_rows, code_id, smem.xs, acc); break;
                case fitq2::CODE_FQ3P5: grouped_wmma_small_kloop<fitq2::CODE_FQ3P5, 1>(w_base, n_tile0, n_tile1, k_tiles, K, words_u32, row_in_tile, ch, tid, x_rot_f16, xoff, r_base, step_rows, code_id, smem.xs, acc); break;
                case fitq2::CODE_FQ2P5: grouped_wmma_small_kloop<fitq2::CODE_FQ2P5, 1>(w_base, n_tile0, n_tile1, k_tiles, K, words_u32, row_in_tile, ch, tid, x_rot_f16, xoff, r_base, step_rows, code_id, smem.xs, acc); break;
                default:
                    if constexpr (!Fast4) grouped_wmma_small_kloop<0, 1>(w_base, n_tile0, n_tile1, k_tiles, K, words_u32, row_in_tile, ch, tid, x_rot_f16, xoff, r_base, step_rows, code_id, smem.xs, acc);
                    break;
            }
            lds_barrier();
            write_strip(r_base, step_rows, acc[0][0], acc[0][1]);
        } else {
            wmma_f32x8 acc[2][2];
            acc[0][0] = wmma_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
            acc[0][1] = wmma_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
            acc[1][0] = wmma_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
            acc[1][1] = wmma_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
            switch (code_id) {
                case fitq2::CODE_FQ4:   grouped_wmma_small_kloop<fitq2::CODE_FQ4, 2>(w_base, n_tile0, n_tile1, k_tiles, K, words_u32, row_in_tile, ch, tid, x_rot_f16, xoff, r_base, step_rows, code_id, smem.xs, acc); break;
                case fitq2::CODE_FQ3:   grouped_wmma_small_kloop<fitq2::CODE_FQ3, 2>(w_base, n_tile0, n_tile1, k_tiles, K, words_u32, row_in_tile, ch, tid, x_rot_f16, xoff, r_base, step_rows, code_id, smem.xs, acc); break;
                case fitq2::CODE_FQ3P5: grouped_wmma_small_kloop<fitq2::CODE_FQ3P5, 2>(w_base, n_tile0, n_tile1, k_tiles, K, words_u32, row_in_tile, ch, tid, x_rot_f16, xoff, r_base, step_rows, code_id, smem.xs, acc); break;
                case fitq2::CODE_FQ2P5: grouped_wmma_small_kloop<fitq2::CODE_FQ2P5, 2>(w_base, n_tile0, n_tile1, k_tiles, K, words_u32, row_in_tile, ch, tid, x_rot_f16, xoff, r_base, step_rows, code_id, smem.xs, acc); break;
                default:
                    if constexpr (!Fast4) grouped_wmma_small_kloop<0, 2>(w_base, n_tile0, n_tile1, k_tiles, K, words_u32, row_in_tile, ch, tid, x_rot_f16, xoff, r_base, step_rows, code_id, smem.xs, acc);
                    break;
            }
            lds_barrier();
            write_strip(r_base, 16, acc[0][0], acc[0][1]);
            lds_barrier();
            write_strip(r_base + 16, step_rows - 16, acc[1][0], acc[1][1]);
        }
        if (r_base + 32 < rows) lds_barrier();
    }
}

void check_fitq2_moe_view(const char *fn, const Fitq2DeviceView &w, int64_t E) {
    FAF_CHECK(E >= 1 && w.experts == E && w.n_parts == E, fn, ": bad E=", E, " experts=", w.experts, " n_parts=", w.n_parts);
    FAF_CHECK(w.N > 0 && (w.N % E) == 0 && w.K > 0 && (w.K % 128) == 0, fn, ": bad shape [", w.N, ", ", w.K, "]");
    FAF_CHECK(((w.N / E) % 128) == 0, fn, ": rows/expert (", w.N / E, ") must be multiple of 128");
    FAF_CHECK(w.q != nullptr && w.su != nullptr && w.srow != nullptr && w.parts != nullptr, fn, ": null pointers");
}

}  // namespace

void linear_fitq2_experts_gather_clamped_relu2(const void *x, const Fitq2DeviceView &w1, int64_t E,
                                               const int32_t *ids, int64_t M, int64_t A, void *h,
                                               Ht4Scratch &sc, float clamp_scale, Act act, uint32_t *err,
                                               hipStream_t stream) {
    const char *fn = "linear_fitq2_experts_gather_clamped_relu2";
    check_fitq2_moe_view(fn, w1, E);
    FAF_CHECK(act == Act::BF16 || act == Act::F32, fn, ": bad act");
    FAF_CHECK(M >= 1 && A >= 1 && ids != nullptr && err != nullptr, fn, ": bad args");
    const int64_t I = w1.N / E, K = w1.K, S = M * A;
    sc.ensure_x(S * K);
    sc.ensure_y(S * I);
    fwht128_in_f16_experts(x, w1.su, E, ids, sc.x_f16, M, A, K, true, false, act, err, stream);

    const dim3 dgrid((unsigned)(I / 16), (unsigned)A, (unsigned)M);
    if (w1.fast_moe_codes) {
        hipLaunchKernelGGL((fitq2_experts_raw_decode_kernel<4, true>), dgrid, dim3(128), 0, stream,
                           sc.x_f16, w1.q, w1.srow, w1.parts, ids, sc.y_f32, E, I, K, A, err);
    } else {
        hipLaunchKernelGGL((fitq2_experts_raw_decode_kernel<4, false>), dgrid, dim3(128), 0, stream,
                           sc.x_f16, w1.q, w1.srow, w1.parts, ids, sc.y_f32, E, I, K, A, err);
    }
    FAF_HIP_CHECK_LAUNCH("fitq2_experts_raw_decode_kernel");

    const dim3 ogrid((unsigned)((I / 128 + 3) / 4), (unsigned)(S < 65535 ? S : 65535));
    if (act == Act::BF16) {
        hipLaunchKernelGGL((fitq2_experts_fwht_out_slots_kernel<uint16_t, true>), ogrid, dim3(128), 0, stream,
                           sc.y_f32, w1.sv, ids, E, static_cast<uint16_t *>(h), S, I, clamp_scale);
    } else {
        hipLaunchKernelGGL((fitq2_experts_fwht_out_slots_kernel<float, true>), ogrid, dim3(128), 0, stream,
                           sc.y_f32, w1.sv, ids, E, static_cast<float *>(h), S, I, clamp_scale);
    }
    FAF_HIP_CHECK_LAUNCH("fitq2_experts_fwht_out_slots_kernel");
}

void linear_fitq2_experts_gather_clamped_relu2_dedup(const void *x, const Fitq2DeviceView &w1, int64_t E,
                                                     const int32_t *ids, const void *ws, size_t ws_bytes,
                                                     int64_t M, int64_t A, void *h, Ht4Scratch &sc,
                                                     float clamp_scale, Act act, uint32_t *err,
                                                     hipStream_t stream) {
    const char *fn = "linear_fitq2_experts_gather_clamped_relu2_dedup";
    check_fitq2_moe_view(fn, w1, E);
    FAF_CHECK(ws != nullptr && ws_bytes >= moe_dedup_small_bytes(M, A), fn, ": bad dedup ws");
    const int64_t I = w1.N / E, K = w1.K, S = M * A;
    sc.ensure_x(S * K);
    sc.ensure_y(S * I);
    fwht128_in_f16_experts(x, w1.su, E, ids, sc.x_f16, M, A, K, true, false, act, err, stream);

    const dim3 dgrid((unsigned)(I / 16), (unsigned)S);
    if (w1.fast_moe_codes) {
        hipLaunchKernelGGL((fitq2_experts_raw_dedup_kernel<4, true>), dgrid, dim3(128), 0, stream,
                           sc.x_f16, w1.q, w1.srow, w1.parts, static_cast<const int32_t *>(ws), sc.y_f32, S, E, I, K);
    } else {
        hipLaunchKernelGGL((fitq2_experts_raw_dedup_kernel<4, false>), dgrid, dim3(128), 0, stream,
                           sc.x_f16, w1.q, w1.srow, w1.parts, static_cast<const int32_t *>(ws), sc.y_f32, S, E, I, K);
    }
    FAF_HIP_CHECK_LAUNCH("fitq2_experts_raw_dedup_kernel");

    const dim3 ogrid((unsigned)((I / 128 + 3) / 4), (unsigned)(S < 65535 ? S : 65535));
    if (act == Act::BF16) {
        hipLaunchKernelGGL((fitq2_experts_fwht_out_slots_kernel<uint16_t, true>), ogrid, dim3(128), 0, stream,
                           sc.y_f32, w1.sv, ids, E, static_cast<uint16_t *>(h), S, I, clamp_scale);
    } else {
        hipLaunchKernelGGL((fitq2_experts_fwht_out_slots_kernel<float, true>), ogrid, dim3(128), 0, stream,
                           sc.y_f32, w1.sv, ids, E, static_cast<float *>(h), S, I, clamp_scale);
    }
    FAF_HIP_CHECK_LAUNCH("fitq2_experts_fwht_out_slots_kernel");
}

void linear_fitq2_experts_gather_clamped_relu2_grouped(const void *x, const Fitq2DeviceView &w1, int64_t E,
                                                       const int32_t *ids, const void *ws, size_t ws_bytes,
                                                       int64_t M, int64_t A, void *h, Ht4Scratch &sc,
                                                       float clamp_scale, Act act, uint32_t *err,
                                                       hipStream_t stream, int64_t h_ld) {
    const char *fn = "linear_fitq2_experts_gather_clamped_relu2_grouped";
    check_fitq2_moe_view(fn, w1, E);
    FAF_CHECK(ws != nullptr && ws_bytes >= moe_route_workspace_bytes(M, A, E), fn, ": bad route ws");
    const int64_t I = w1.N / E, K = w1.K, S = M * A;
    if (h_ld == 0) h_ld = I;
    FAF_CHECK(h_ld >= I && (h_ld % 16) == 0, fn, ": bad h_ld=", h_ld);
    sc.ensure_x(S * K);
    fwht128_in_f16_experts(x, w1.su, E, ids, sc.x_f16, M, A, K, true, false, act, err, stream);

    const Fitq2RouteLayout L = fitq2_route_layout(S, E);
    const dim3 wgrid((unsigned)(I / 128), (unsigned)L.WTmax);
    const auto *ws_i32 = static_cast<const int32_t *>(ws);
    const bool use_small = (S / E < 24);
    if (act == Act::BF16) {
        if (use_small) {
            if (w1.fast_moe_codes) {
                hipLaunchKernelGGL((fitq2_experts_wmma_grouped_small_kernel<true, uint16_t, true>), wgrid, dim3(128), 0, stream,
                                   sc.x_f16, w1.q, w1.srow, w1.sv, w1.parts, ws_i32, M, A, I, K, h_ld,
                                   static_cast<uint16_t *>(h), clamp_scale);
            } else {
                hipLaunchKernelGGL((fitq2_experts_wmma_grouped_small_kernel<true, uint16_t, false>), wgrid, dim3(128), 0, stream,
                                   sc.x_f16, w1.q, w1.srow, w1.sv, w1.parts, ws_i32, M, A, I, K, h_ld,
                                   static_cast<uint16_t *>(h), clamp_scale);
            }
        } else if (w1.fast_moe_codes) {
            hipLaunchKernelGGL((fitq2_experts_wmma_grouped_kernel<true, uint16_t, true>), wgrid, dim3(256), 0, stream,
                               sc.x_f16, w1.q, w1.srow, w1.sv, w1.parts, ws_i32, M, A, I, K, h_ld,
                               static_cast<uint16_t *>(h), clamp_scale);
        } else {
            hipLaunchKernelGGL((fitq2_experts_wmma_grouped_kernel<true, uint16_t, false>), wgrid, dim3(256), 0, stream,
                               sc.x_f16, w1.q, w1.srow, w1.sv, w1.parts, ws_i32, M, A, I, K, h_ld,
                               static_cast<uint16_t *>(h), clamp_scale);
        }
    } else {
        if (use_small) {
            if (w1.fast_moe_codes) {
                hipLaunchKernelGGL((fitq2_experts_wmma_grouped_small_kernel<true, float, true>), wgrid, dim3(128), 0, stream,
                                   sc.x_f16, w1.q, w1.srow, w1.sv, w1.parts, ws_i32, M, A, I, K, h_ld,
                                   static_cast<float *>(h), clamp_scale);
            } else {
                hipLaunchKernelGGL((fitq2_experts_wmma_grouped_small_kernel<true, float, false>), wgrid, dim3(128), 0, stream,
                                   sc.x_f16, w1.q, w1.srow, w1.sv, w1.parts, ws_i32, M, A, I, K, h_ld,
                                   static_cast<float *>(h), clamp_scale);
            }
        } else if (w1.fast_moe_codes) {
            hipLaunchKernelGGL((fitq2_experts_wmma_grouped_kernel<true, float, true>), wgrid, dim3(256), 0, stream,
                               sc.x_f16, w1.q, w1.srow, w1.sv, w1.parts, ws_i32, M, A, I, K, h_ld,
                               static_cast<float *>(h), clamp_scale);
        } else {
            hipLaunchKernelGGL((fitq2_experts_wmma_grouped_kernel<true, float, false>), wgrid, dim3(256), 0, stream,
                               sc.x_f16, w1.q, w1.srow, w1.sv, w1.parts, ws_i32, M, A, I, K, h_ld,
                               static_cast<float *>(h), clamp_scale);
        }
    }
    FAF_HIP_CHECK_LAUNCH("fitq2_experts_wmma_grouped_kernel gather");
}

void linear_fitq2_experts_combine(const void *h, const Fitq2DeviceView &w2, int64_t E, const int32_t *ids,
                                  const float *coef, int64_t M, int64_t A, void *y, Ht4Scratch &sc, Act act,
                                  float *partial, uint32_t *err, hipStream_t stream,
                                  const float *norm_w, float norm_eps) {
    const char *fn = "linear_fitq2_experts_combine";
    check_fitq2_moe_view(fn, w2, E);
    FAF_CHECK(partial != nullptr && coef != nullptr && ids != nullptr && err != nullptr, fn, ": null args");
    const int64_t K_out = w2.N / E, I = w2.K, S = M * A;
    sc.ensure_x(S * I);
    sc.ensure_y(S * K_out);
    fwht128_in_f16_experts(h, w2.su, E, ids, sc.x_f16, M, A, I, true, true, act, err, stream);

    const dim3 dgrid((unsigned)(K_out / 16), (unsigned)A, (unsigned)M);
    if (w2.fast_moe_codes) {
        hipLaunchKernelGGL((fitq2_experts_raw_decode_kernel<4, true>), dgrid, dim3(128), 0, stream,
                           sc.x_f16, w2.q, w2.srow, w2.parts, ids, sc.y_f32, E, K_out, I, A, err);
    } else {
        hipLaunchKernelGGL((fitq2_experts_raw_decode_kernel<4, false>), dgrid, dim3(128), 0, stream,
                           sc.x_f16, w2.q, w2.srow, w2.parts, ids, sc.y_f32, E, K_out, I, A, err);
    }
    FAF_HIP_CHECK_LAUNCH("fitq2_experts_raw_decode_kernel combine");

    const dim3 ogrid((unsigned)((K_out / 128 + 3) / 4), (unsigned)(S < 65535 ? S : 65535));
    hipLaunchKernelGGL((fitq2_experts_fwht_out_slots_kernel<float, false>), ogrid, dim3(128), 0, stream,
                       sc.y_f32, w2.sv, ids, E, partial, S, K_out, 0.0f);
    FAF_HIP_CHECK_LAUNCH("fitq2_experts_fwht_out_slots_kernel combine");

    launch_fitq2_combine_reduce(partial, ids, coef, E, M, A, K_out, y, act, norm_w, norm_eps, stream);
}

void linear_fitq2_experts_combine_dedup(const void *h, const Fitq2DeviceView &w2, int64_t E, const int32_t *ids,
                                        const float *coef, const void *ws, size_t ws_bytes, float *partial,
                                        int64_t M, int64_t A, void *y, Ht4Scratch &sc, Act act, uint32_t *err,
                                        hipStream_t stream, const float *norm_w, float norm_eps) {
    const char *fn = "linear_fitq2_experts_combine_dedup";
    check_fitq2_moe_view(fn, w2, E);
    FAF_CHECK(partial != nullptr && ws != nullptr && ws_bytes >= moe_dedup_small_bytes(M, A), fn, ": bad args");
    const int64_t K_out = w2.N / E, I = w2.K, S = M * A;
    sc.ensure_x(S * I);
    sc.ensure_y(S * K_out);
    fwht128_in_f16_experts(h, w2.su, E, ids, sc.x_f16, M, A, I, true, true, act, err, stream);

    const dim3 dgrid((unsigned)(K_out / 16), (unsigned)S);
    if (w2.fast_moe_codes) {
        hipLaunchKernelGGL((fitq2_experts_raw_dedup_kernel<4, true>), dgrid, dim3(128), 0, stream,
                           sc.x_f16, w2.q, w2.srow, w2.parts, static_cast<const int32_t *>(ws), sc.y_f32, S, E, K_out, I);
    } else {
        hipLaunchKernelGGL((fitq2_experts_raw_dedup_kernel<4, false>), dgrid, dim3(128), 0, stream,
                           sc.x_f16, w2.q, w2.srow, w2.parts, static_cast<const int32_t *>(ws), sc.y_f32, S, E, K_out, I);
    }
    FAF_HIP_CHECK_LAUNCH("fitq2_experts_raw_dedup_kernel combine");

    const dim3 ogrid((unsigned)((K_out / 128 + 3) / 4), (unsigned)(S < 65535 ? S : 65535));
    hipLaunchKernelGGL((fitq2_experts_fwht_out_slots_kernel<float, false>), ogrid, dim3(128), 0, stream,
                       sc.y_f32, w2.sv, ids, E, partial, S, K_out, 0.0f);
    FAF_HIP_CHECK_LAUNCH("fitq2_experts_fwht_out_slots_kernel combine");

    launch_fitq2_combine_reduce(partial, ids, coef, E, M, A, K_out, y, act, norm_w, norm_eps, stream);
}

void linear_fitq2_experts_combine_grouped(const void *h, const Fitq2DeviceView &w2, int64_t E, const int32_t *ids,
                                          const float *coef, const void *ws, size_t ws_bytes, float *partial,
                                          int64_t M, int64_t A, void *y, Ht4Scratch &sc, Act act, uint32_t *err,
                                          hipStream_t stream, const float *norm_w, float norm_eps, int64_t h_ld) {
    (void)err;
    const char *fn = "linear_fitq2_experts_combine_grouped";
    check_fitq2_moe_view(fn, w2, E);
    FAF_CHECK(partial != nullptr && ws != nullptr && ws_bytes >= moe_route_workspace_bytes(M, A, E), fn, ": bad args");
    const int64_t K_out = w2.N / E, I = w2.K, S = M * A;
    if (h_ld == 0) h_ld = I;
    FAF_CHECK(h_ld >= I && (h_ld % 16) == 0, fn, ": bad h_ld=", h_ld);
    sc.ensure_x(S * I);

    const auto *ws_i32 = static_cast<const int32_t *>(ws);
    const dim3 igrid((unsigned)((I / 128 + 3) / 4), (unsigned)(S < 65535 ? S : 65535));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(fitq2_fwht128_in_grouped_f16_kernel<uint16_t>, igrid, dim3(128), 0, stream,
                           static_cast<const uint16_t *>(h), w2.su, ids, ws_i32, sc.x_f16, S, E, I, h_ld);
    } else {
        hipLaunchKernelGGL(fitq2_fwht128_in_grouped_f16_kernel<float>, igrid, dim3(128), 0, stream,
                           static_cast<const float *>(h), w2.su, ids, ws_i32, sc.x_f16, S, E, I, h_ld);
    }
    FAF_HIP_CHECK_LAUNCH("fitq2_fwht128_in_grouped_f16_kernel");

    const Fitq2RouteLayout L = fitq2_route_layout(S, E);
    const dim3 wgrid((unsigned)(K_out / 128), (unsigned)L.WTmax);
    const bool use_small = (S / E < 24);
    if (act == Act::BF16) {
        if (use_small) {
            if (w2.fast_moe_codes) {
                hipLaunchKernelGGL((fitq2_experts_wmma_grouped_small_kernel<false, uint16_t, true>), wgrid, dim3(128), 0, stream,
                                   sc.x_f16, w2.q, w2.srow, w2.sv, w2.parts, ws_i32, M, A, K_out, I, K_out,
                                   reinterpret_cast<uint16_t *>(partial), 0.0f);
            } else {
                hipLaunchKernelGGL((fitq2_experts_wmma_grouped_small_kernel<false, uint16_t, false>), wgrid, dim3(128), 0, stream,
                                   sc.x_f16, w2.q, w2.srow, w2.sv, w2.parts, ws_i32, M, A, K_out, I, K_out,
                                   reinterpret_cast<uint16_t *>(partial), 0.0f);
            }
        } else if (w2.fast_moe_codes) {
            hipLaunchKernelGGL((fitq2_experts_wmma_grouped_kernel<false, uint16_t, true>), wgrid, dim3(256), 0, stream,
                               sc.x_f16, w2.q, w2.srow, w2.sv, w2.parts, ws_i32, M, A, K_out, I, K_out,
                               reinterpret_cast<uint16_t *>(partial), 0.0f);
        } else {
            hipLaunchKernelGGL((fitq2_experts_wmma_grouped_kernel<false, uint16_t, false>), wgrid, dim3(256), 0, stream,
                               sc.x_f16, w2.q, w2.srow, w2.sv, w2.parts, ws_i32, M, A, K_out, I, K_out,
                               reinterpret_cast<uint16_t *>(partial), 0.0f);
        }
        FAF_HIP_CHECK_LAUNCH("fitq2_experts_wmma_grouped_kernel combine bf16");
        launch_fitq2_combine_reduce(reinterpret_cast<const uint16_t *>(partial), ids, coef, E, M, A, K_out, y, act,
                                    norm_w, norm_eps, stream);
    } else {
        if (use_small) {
            if (w2.fast_moe_codes) {
                hipLaunchKernelGGL((fitq2_experts_wmma_grouped_small_kernel<false, float, true>), wgrid, dim3(128), 0, stream,
                                   sc.x_f16, w2.q, w2.srow, w2.sv, w2.parts, ws_i32, M, A, K_out, I, K_out,
                                   partial, 0.0f);
            } else {
                hipLaunchKernelGGL((fitq2_experts_wmma_grouped_small_kernel<false, float, false>), wgrid, dim3(128), 0, stream,
                                   sc.x_f16, w2.q, w2.srow, w2.sv, w2.parts, ws_i32, M, A, K_out, I, K_out,
                                   partial, 0.0f);
            }
        } else if (w2.fast_moe_codes) {
            hipLaunchKernelGGL((fitq2_experts_wmma_grouped_kernel<false, float, true>), wgrid, dim3(256), 0, stream,
                               sc.x_f16, w2.q, w2.srow, w2.sv, w2.parts, ws_i32, M, A, K_out, I, K_out,
                               partial, 0.0f);
        } else {
            hipLaunchKernelGGL((fitq2_experts_wmma_grouped_kernel<false, float, false>), wgrid, dim3(256), 0, stream,
                               sc.x_f16, w2.q, w2.srow, w2.sv, w2.parts, ws_i32, M, A, K_out, I, K_out,
                               partial, 0.0f);
        }
        FAF_HIP_CHECK_LAUNCH("fitq2_experts_wmma_grouped_kernel combine f32");
        launch_fitq2_combine_reduce(partial, ids, coef, E, M, A, K_out, y, act, norm_w, norm_eps, stream);
    }
}

}  // namespace faf::kernels
