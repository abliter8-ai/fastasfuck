#include "kernels/vision.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/math_utils.hpp"
#include "kernels/wmma.hpp"

#include <cmath>
#include <cstdint>

namespace faf::kernels {

namespace {

template <typename T> __device__ inline float load_as_f32(const T *p);
template <> __device__ inline float load_as_f32<float>(const float *p) { return *p; }
template <> __device__ inline float load_as_f32<uint16_t>(const uint16_t *p) { return bf16_bits_to_f32(*p); }
template <typename T> __device__ inline void store_f32(T *p, float v);
template <> __device__ inline void store_f32<float>(float *p, float v) { *p = v; }
template <> __device__ inline void store_f32<uint16_t>(uint16_t *p, float v) { *p = f32_to_bf16_bits(v); }

constexpr int kThreads = 256;

// ---------------------------------------------------------------- layernorm
// One block per row; FP32 stats (block reduce), write back after the reads of the row are done.
template <typename T>
__global__ void __launch_bounds__(kThreads) layernorm_kernel(const T *x, const float *g, const float *beta, T *out,
                                                             int64_t d, float eps) {
    const int64_t row = blockIdx.x;
    const T *xr = x + row * d;
    __shared__ float swarp[2][kThreads / 32];
    __shared__ float s_mean, s_inv;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nwarp = kThreads / 32;
    // Two-pass (mean, then central second moment) like torch's layer_norm: one-pass E[x^2] - mean^2
    // cancels on the ViT's outlier columns (values in the thousands).
    float sum = 0;
    for (int64_t k = threadIdx.x; k < d; k += kThreads) sum += load_as_f32(xr + k);
    for (int o = 16; o; o >>= 1) sum += __shfl_down_sync(~0ull, sum, o);
    if (lane == 0) swarp[0][wid] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0;
        for (int i = 0; i < nwarp; ++i) m += swarp[0][i];
        s_mean = m / (float)d;
    }
    __syncthreads();
    const float mean = s_mean;
    float sq = 0;
    for (int64_t k = threadIdx.x; k < d; k += kThreads) {
        const float c = load_as_f32(xr + k) - mean;
        sq += c * c;
    }
    for (int o = 16; o; o >>= 1) sq += __shfl_down_sync(~0ull, sq, o);
    if (lane == 0) swarp[1][wid] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float q = 0;
        for (int i = 0; i < nwarp; ++i) q += swarp[1][i];
        s_inv = rsqrtf(q / (float)d + eps);
    }
    __syncthreads();
    const float inv = s_inv;
    T *orow = out + row * d;
    for (int64_t k = threadIdx.x; k < d; k += kThreads)
        store_f32(orow + k, (load_as_f32(xr + k) - mean) * inv * g[k] + beta[k]);
}

// ---------------------------------------------------------------- gelu
__device__ inline float gelu_one(float x, bool tanh_form) {
    if (tanh_form) return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
}

template <typename T>
__global__ void __launch_bounds__(kThreads) gelu_kernel(T *x, int64_t n, bool tanh_form) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x)
        store_f32(x + i, gelu_one(load_as_f32(x + i), tanh_form));
}

// ---------------------------------------------------------------- position-table resample add
template <typename T>
__global__ void __launch_bounds__(kThreads) pos_add_kernel(const T *in, const uint16_t *table, const int32_t *idx,
                                                           const float *w, T *out, int64_t d, int64_t taps) {
    const int64_t row = blockIdx.x;
    const T *xr = in + row * d;
    const int32_t *ir = idx + row * taps;
    const float *wr = w + row * taps;
    float wt[4];
    const uint16_t *tp[4];
    const int nt = (int)taps;
    for (int t = 0; t < nt && t < 4; ++t) { wt[t] = wr[t]; tp[t] = table + (int64_t)ir[t] * d; }
    T *orow = out + row * d;
    for (int64_t k = threadIdx.x; k < d; k += kThreads) {
        float acc = load_as_f32(xr + k);
        for (int t = 0; t < nt && t < 4; ++t) acc += wt[t] * bf16_bits_to_f32(tp[t][k]);
        store_f32(orow + k, acc);
    }
}

// ---------------------------------------------------------------- rope (q, k slices of fused qkv)
// Row -> (h, w) from the grid in merge-block order (the tower's patch order).
__device__ inline void grid_hw(int64_t r, int64_t grid_h, int64_t grid_w, int64_t merge, int64_t &h, int64_t &w) {
    const int64_t blocks_w = grid_w / merge, m2 = merge * merge;
    const int64_t blk = r / m2, sub = r % m2;
    h = (blk / blocks_w) * merge + sub / merge;
    w = (blk % blocks_w) * merge + sub % merge;
}

template <typename T>
__global__ void __launch_bounds__(kThreads) rope_qk_kernel(T *qkv, int64_t n, int64_t heads, int64_t hd,
                                                           int64_t grid_h, int64_t grid_w, int64_t merge,
                                                           float theta) {
    const int64_t row = blockIdx.x;
    if (row >= n) return;
    int64_t h, w;
    grid_hw(row, grid_h, grid_w, merge, h, w);
    const int64_t spatial = hd / 2, nf = spatial / 2;  // 36, 18
    const float step = 1.0f / spatial;
    T *qrow = qkv + row * (3 * heads * hd);
    // One thread owns a full rotate_half PAIR (d, d + spatial) - never a single element - so no thread can
    // read a partner another thread already rotated. q columns [0, heads*hd), k columns [heads*hd, 2*).
    for (int64_t e = threadIdx.x; e < 2 * heads * spatial; e += kThreads) {
        const int64_t d = e % spatial, head = e / spatial;  // head counts q|k slices (2 * heads)
        const int64_t col = head * hd + d;                 // contiguous across the q and k slices
        const int64_t fi = d >= 2 * nf ? d - 2 * nf : d;  // [h | w | h | w]: the second half mirrors
        const bool use_w = fi >= nf && fi < 2 * nf;
        const float pos = (float)(use_w ? w : h);
        const float freq = powf(theta, -(float)(2 * (fi % nf)) * step);
        const float ang = pos * freq;
        const float c = cosf(ang), s = sinf(ang);
        const float a = load_as_f32(qrow + col), b = load_as_f32(qrow + col + spatial);
        store_f32(qrow + col, a * c - b * s);
        store_f32(qrow + col + spatial, b * c + a * s);
    }
}

// ---------------------------------------------------------------- GEMM + bias (single-rounding epilogue)
// One thread per output element y[m, n] = dot(x[m, :], W[n, :]) + bias[n]: dev-stage simple form (the ViT
// runs once per image; the x row is shared by the block and the W rows are L2-resident across m). The
// tuned path can later swap under the same contract.
template <typename T>
__global__ void __launch_bounds__(kThreads) linear_bias_kernel(const T *x, const uint16_t *w, const T *bias, T *y,
                                                              int64_t M, int64_t N, int64_t K) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    const int64_t m = idx / N, n = idx % N;
    const T *xr = x + m * K;
    const uint16_t *wr = w + n * K;
    float acc = 0.f;
    for (int64_t k = 0; k < K; ++k) acc += load_as_f32(xr + k) * bf16_bits_to_f32(wr[k]);
    store_f32(y + idx, acc + load_as_f32(bias + n));
}

// ---------------------------------------------------------------- GEMM + bias, BF16 activations (WMMA)
// y[m, n] = dot(x[m, :], W[n, :]) + bias[n] on the matrix cores: block 64 x-rows by 128 W-rows, 8 waves as 2 x 4,
// each wave 32 x 32 = 2 x 2 16x16 tiles. A K slice of 64 of both tiles is staged in LDS (rows padded to 72 so the
// 16-byte fragment reads spread over banks); x and W are both BF16, so the fragments are the stored values - no
// extra rounding, FP32 accumulation. Rows past M / N and K past the end are zero-filled; the host requires
// K % 16 == 0 (every tower K is) and 16-byte aligned x / w, so a 16-wide K run is all in or all out. The bias is
// added to the FP32 accumulator before the one rounding, as in linear_bias_kernel.
constexpr int kGemmBM = 64, kGemmBN = 128, kGemmBK = 64, kGemmLd = kGemmBK + 8;

__global__ void __launch_bounds__(kThreads) linear_bias_wmma_kernel(const uint16_t *x, const uint16_t *w,
                                                                   const uint16_t *bias, uint16_t *y, int64_t M,
                                                                   int64_t N, int64_t K) {
    __shared__ __attribute__((aligned(16))) uint16_t xs[kGemmBM * kGemmLd];
    __shared__ __attribute__((aligned(16))) uint16_t ws[kGemmBN * kGemmLd];
    const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
    const int wm = wave / 4, wn = wave % 4;  // wave's 32 x 32 sub-tile
    const int64_t m0 = (int64_t)blockIdx.y * kGemmBM, n0 = (int64_t)blockIdx.x * kGemmBN;
    wmma_f32x8 acc[2][2] = {};
    for (int64_t k0 = 0; k0 < K; k0 += kGemmBK) {
        wmma_f32x8 part[2][2] = {};  // this K slice's sum, added to acc with IEEE FP32 adds (see below)
        // Stage: 8 BF16 (one uint4) per load; x tile 64 x 64 = 512 loads, W tile 128 x 64 = 1024 loads.
        for (int i = tid; i < (kGemmBM + kGemmBN) * (kGemmBK / 8); i += kThreads) {
            const int r = i / (kGemmBK / 8), c = (i % (kGemmBK / 8)) * 8;
            const bool is_x = r < kGemmBM;
            const int rr = is_x ? r : r - kGemmBM;
            const int64_t grow = (is_x ? m0 : n0) + rr, gk = k0 + c;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (grow < (is_x ? M : N) && gk < K)
                v = *reinterpret_cast<const uint4 *>((is_x ? x : w) + grow * K + gk);
            *reinterpret_cast<uint4 *>((is_x ? xs : ws) + rr * kGemmLd + c) = v;
        }
        __syncthreads();
        const int kn = (int)min<int64_t>(kGemmBK, K - k0);  // a multiple of 16
        for (int kk = 0; kk < kn; kk += 16) {
            wmma_bf16x16 a[2], b[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) a[i] = wmma_load_rows_a16(xs + (wm * 32 + i * 16) * kGemmLd + kk, kGemmLd);
#pragma unroll
            for (int j = 0; j < 2; ++j) b[j] = wmma_load_rows_a16(ws + (wn * 32 + j * 16) * kGemmLd + kk, kGemmLd);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) part[i][j] += wmma_bf16(a[i], b[j], wmma_f32x8{});
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j) acc[i][j] += part[i][j];
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int64_t n = n0 + wn * 32 + j * 16 + lane % 16;
            if (n >= N) continue;
            const float bn = bf16_bits_to_f32(bias[n]);
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int64_t m = m0 + wm * 32 + i * 16 + wmma_c_row(v);
                if (m < M) y[m * N + n] = f32_to_bf16_bits(acc[i][j][v] + bn);
            }
        }
}

// ---------------------------------------------------------------- merge regroup (pure permutation)
template <typename T>
__global__ void __launch_bounds__(kThreads) merge_regroup_kernel(const T *in, T *out, int64_t d, int64_t m2,
                                                                int64_t total) {
    for (int64_t o = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; o < total; o += (int64_t)gridDim.x * blockDim.x) {
        const int64_t md = m2 * d;
        const int64_t u = o / md, rem = o % md, slot = rem / d, c = rem % d;
        store_f32(out + o, load_as_f32(in + (u * m2 + slot) * d + c));
    }
}
// ---------------------------------------------------------------- embedding-row scatter (pure copy)
// One block per image row: copies*d consecutive elements (stream copy c at offset c * d) of the merged
// row, written at the target row's stride out_ts (>= copies * d).
template <typename T>
__global__ void __launch_bounds__(kThreads) embedding_scatter_kernel(T *x, const int32_t *row_dev, const T *merged,
                                                                    int64_t d, int64_t out_ts, int64_t width) {
    const int64_t r = blockIdx.x;
    T *dst = x + (int64_t)row_dev[r] * out_ts;
    const T *src = merged + r * d;
    for (int64_t e = threadIdx.x; e < width; e += kThreads) store_f32(dst + e, load_as_f32(src + e % d));
}

// ---------------------------------------------------------------- attention, BF16 (WMMA, online softmax)
// Block (128 query rows, head), 8 waves of 16 rows; keys in tiles of 64. Per tile: K [64 keys x hd] and V transposed
// [hd x 64 keys] staged in LDS (head dim zero-padded to kAttnD = 80, 5 WMMA K steps), S = Q K^T on the matrix cores
// (fresh accumulator per 16-wide step, summed with FP32 adds - as the GEMM), scaled, keys past n masked, running max
// / sum per row in FP32 with exp2 on log2e-prescaled scores, P rounded to BF16 (via LDS, accumulator -> A-fragment layout) for O += P V.
// Accumulator element v of lane l is row 2v + l / 16, column l % 16, so a row's 16 columns sit in one half-wave and
// its max / sum reduce over xor 1, 2, 4, 8. The host requires hd % 8 == 0, hd <= kAttnD, 16-byte aligned qkv rows.
constexpr int kAttnRows = 128, kAttnKeys = 64, kAttnD = 80, kAttnLd = kAttnD + 8, kAttnKLd = kAttnKeys + 8;
constexpr int kAttnThreads = 256;  // 8 waves x 16 rows

__global__ void __launch_bounds__(kAttnThreads) attn_wmma_kernel(const uint16_t *qkv, uint16_t *out, int64_t n,
                                                                 int64_t heads, int64_t hd, float scale) {
    __shared__ __attribute__((aligned(16))) uint16_t qs[kAttnRows * kAttnLd];
    __shared__ __attribute__((aligned(16))) uint16_t ks[kAttnKeys * kAttnLd];
    __shared__ __attribute__((aligned(16))) uint16_t vt[kAttnD * kAttnKLd];
    const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
    const int64_t q0 = (int64_t)blockIdx.x * kAttnRows, hh = blockIdx.y, stride = 3 * heads * hd;
    const int dv = (int)hd / 8;  // uint4 loads per row
    // Scores in the log2 domain: exp(x * scale) = exp2(x * scale * log2 e) - the hardware exp2, ~1 ulp.
    const float scale_log2e = scale * 1.4426950408889634f;
    // Q rows (zero past n and past hd).
    for (int i = tid; i < kAttnRows * (kAttnD / 8); i += kAttnThreads) {
        const int r = i / (kAttnD / 8), c = i % (kAttnD / 8);
        uint4 v = make_uint4(0, 0, 0, 0);
        if (q0 + r < n && c < dv) v = *reinterpret_cast<const uint4 *>(qkv + (q0 + r) * stride + hh * hd + c * 8);
        *reinterpret_cast<uint4 *>(qs + r * kAttnLd + c * 8) = v;
    }
    __syncthreads();
    wmma_bf16x16 qa[kAttnD / 16];
#pragma unroll
    for (int d = 0; d < kAttnD / 16; ++d) qa[d] = wmma_load_rows_a16(qs + wave * 16 * kAttnLd + d * 16, kAttnLd);
    wmma_f32x8 o[kAttnD / 16] = {};
    float mrow[8], lrow[8];
#pragma unroll
    for (int v = 0; v < 8; ++v) mrow[v] = -INFINITY, lrow[v] = 0.f;
    // P reuses the Q staging rows: every wave holds its Q fragments in registers before the loop's first barrier.
    static_assert(kAttnThreads / 32 * 16 * kAttnKLd <= kAttnRows * kAttnLd, "P must fit in the Q staging area");
    uint16_t *pw = qs + wave * 16 * kAttnKLd;
    for (int64_t k0 = 0; k0 < n; k0 += kAttnKeys) {
        __syncthreads();  // the previous tile's K / V reads are done
        for (int i = tid; i < kAttnKeys * (kAttnD / 8); i += kAttnThreads) {
            const int r = i / (kAttnD / 8), c = i % (kAttnD / 8);
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (k0 + r < n && c < dv) {
                const uint16_t *row = qkv + (k0 + r) * stride + hh * hd + c * 8;
                kv = *reinterpret_cast<const uint4 *>(row + heads * hd);
                vv = *reinterpret_cast<const uint4 *>(row + 2 * heads * hd);
            }
            *reinterpret_cast<uint4 *>(ks + r * kAttnLd + c * 8) = kv;
            const uint16_t *ve = reinterpret_cast<const uint16_t *>(&vv);
#pragma unroll
            for (int e = 0; e < 8; ++e) vt[(c * 8 + e) * kAttnKLd + r] = ve[e];
        }
        __syncthreads();
        // S for this wave's 16 rows x 64 keys: 4 tiles of 16 keys.
        wmma_f32x8 sc[kAttnKeys / 16];
#pragma unroll
        for (int t = 0; t < kAttnKeys / 16; ++t) {
            sc[t] = wmma_f32x8{};
#pragma unroll
            for (int d = 0; d < kAttnD / 16; ++d)
                sc[t] = wmma_bf16(qa[d], wmma_load_rows_a16(ks + t * 16 * kAttnLd + d * 16, kAttnLd), sc[t]);  // K = 80: short chain
            const bool masked = k0 + t * 16 + lane % 16 >= n;
#pragma unroll
            for (int v = 0; v < 8; ++v) sc[t][v] = masked ? -INFINITY : sc[t][v] * scale_log2e;
        }
        // Online softmax per row (v), over the half-wave's 16 lanes.
        float alpha[8];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            float mx = fmaxf(fmaxf(sc[0][v], sc[1][v]), fmaxf(sc[2][v], sc[3][v]));
#pragma unroll
            for (int o2 = 1; o2 < 16; o2 <<= 1) mx = fmaxf(mx, __shfl_xor(mx, o2, 32));
            const float mnew = fmaxf(mrow[v], mx);
            alpha[v] = exp2f(mrow[v] - mnew);  // exp2(-inf) = 0 on the first tile
            float sum = 0.f;
#pragma unroll
            for (int t = 0; t < kAttnKeys / 16; ++t) {
                const float pv = exp2f(sc[t][v] - mnew);
                sum += pv;
                pw[wmma_c_row(v) * kAttnKLd + t * 16 + lane % 16] = f32_to_bf16_bits(pv);
            }
#pragma unroll
            for (int o2 = 1; o2 < 16; o2 <<= 1) sum += __shfl_xor(sum, o2, 32);
            lrow[v] = lrow[v] * alpha[v] + sum;
            mrow[v] = mnew;
        }
#pragma unroll
        for (int d = 0; d < kAttnD / 16; ++d)
#pragma unroll
            for (int v = 0; v < 8; ++v) o[d][v] *= alpha[v];
        __syncthreads();  // P written (each wave reads only its own rows, but the block shares the barrier)
        // P V for this tile chained over its 64 keys on the matrix core, then added to O with FP32 adds (the long
        // accumulation over all keys stays IEEE, as the GEMM's).
        wmma_f32x8 op[kAttnD / 16] = {};
#pragma unroll
        for (int t = 0; t < kAttnKeys / 16; ++t) {
            const wmma_bf16x16 pa = wmma_load_rows_a16(pw + t * 16, kAttnKLd);
#pragma unroll
            for (int d = 0; d < kAttnD / 16; ++d)
                op[d] = wmma_bf16(pa, wmma_load_rows_a16(vt + d * 16 * kAttnKLd + t * 16, kAttnKLd), op[d]);
        }
#pragma unroll
        for (int d = 0; d < kAttnD / 16; ++d) o[d] += op[d];
    }
#pragma unroll
    for (int d = 0; d < kAttnD / 16; ++d) {
        const int64_t col = d * 16 + lane % 16;
        if (col >= hd) continue;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int64_t row = q0 + wave * 16 + wmma_c_row(v);
            if (row < n) out[row * heads * hd + hh * hd + col] = f32_to_bf16_bits(o[d][v] / lrow[v]);
        }
    }
}

// ---------------------------------------------------------------- attention (one segment, dense, non-causal)
// Block (row, head): 72-wide q in shared, scores over all keys in shared, softmax, PV.
template <typename T>
__global__ void __launch_bounds__(kThreads) attn_kernel(const T *qkv, T *out, int64_t n, int64_t heads, int64_t hd,
                                                        float scale) {
    const int64_t row = blockIdx.x, hh = blockIdx.y;
    const int64_t stride = 3 * heads * hd;
    const T *qbase = qkv + hh * hd, *vbase = qkv + (2 * heads * hd) + hh * hd;
    extern __shared__ float smem[];               // [n] scores, then [hd] q
    float *scores = smem;
    float *qs = smem + n;
    for (int64_t d = threadIdx.x; d < hd; d += kThreads) qs[d] = load_as_f32(qbase + row * stride + d);
    __syncthreads();
    float local_max = -INFINITY;
    for (int64_t j = threadIdx.x; j < n; j += kThreads) {
        const T *kj = qkv + heads * hd + hh * hd + j * stride;
        float dot = 0.f;
        for (int64_t d = 0; d < hd; ++d) dot += qs[d] * load_as_f32(kj + d);
        scores[j] = dot * scale;
        local_max = fmaxf(local_max, scores[j]);
    }
    // block max
    __shared__ float sred[kThreads / 32];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nwarp = kThreads / 32;
    for (int o = 16; o; o >>= 1) local_max = fmaxf(local_max, __shfl_down_sync(~0ull, local_max, o));
    if (lane == 0) sred[wid] = local_max;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = -INFINITY;
        for (int i = 0; i < nwarp; ++i) m = fmaxf(m, sred[i]);
        sred[0] = m;
    }
    __syncthreads();
    const float mx = sred[0];
    float lsum = 0.f;
    for (int64_t j = threadIdx.x; j < n; j += kThreads) {
        scores[j] = expf(scores[j] - mx);  // precise expf: the dev-stage reference parity beats the fast one
        lsum += scores[j];
    }
    float sm = lsum;
    for (int o = 16; o; o >>= 1) sm += __shfl_down_sync(~0ull, sm, o);
    __shared__ float sred2[kThreads / 32];
    if (lane == 0) sred2[wid] = sm;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < nwarp; ++i) s += sred2[i];
        sred2[0] = s;
    }
    __syncthreads();
    const float inv = 1.0f / sred2[0];
    // PV: one accumulator per output dim per thread group; threads cover hd columns, stride over keys.
    for (int64_t d = threadIdx.x; d < hd; d += kThreads) {
        float acc = 0.f;
        for (int64_t j = 0; j < n; ++j) acc += scores[j] * inv * load_as_f32(vbase + j * stride + d);
        store_f32(out + row * (heads * hd) + hh * hd + d, acc);
    }
}

}  // namespace

// ---------------------------------------------------------------- host launchers

namespace {

constexpr int64_t kElemsCap = 1ll << 40;

void check_aligned(const void *p, size_t es, const char *fn, const char *what) {
    FAF_CHECK(p != nullptr, fn, ": null ", what);
    FAF_CHECK(reinterpret_cast<uintptr_t>(p) % es == 0, fn, ": ", what, " = ", p, " not ", es, "-byte aligned");
}
dim3 grid_for(int64_t units, unsigned block = kThreads) {
    const int64_t blocks = (units + block - 1) / block;
    FAF_CHECK(blocks <= 2147483647ll, "kernel grid units ", units, " exceed the grid limit");
    return dim3((unsigned)blocks);
}

// For the one-block-per-row kernels (layernorm, pos_add, rope): grid.x = rows.
dim3 grid_rows(int64_t rows) {
    FAF_CHECK(rows <= 2147483647ll, "kernel rows ", rows, " exceed the grid limit");
    return dim3((unsigned)rows);
}

}  // namespace

void vision_layernorm(const void *x, const float *g, const float *beta, void *out, int64_t rows, int64_t d,
                      float eps, Act act, hipStream_t stream) {
    const char *fn = "vision_layernorm";
    FAF_CHECK(rows >= 1 && d >= 1, fn, ": rows = ", rows, ", d = ", d);
    FAF_CHECK(std::isfinite(eps) && eps > 0.f, fn, ": eps = ", eps);
    const size_t es = act_elem_size(fn, act);
    check_aligned(x, es, fn, "x");
    check_aligned(out, es, fn, "out");
    check_aligned(g, 4, fn, "g");
    check_aligned(beta, 4, fn, "beta");
    if (act == Act::F32)
        layernorm_kernel<float><<<grid_rows(rows), kThreads, 0, stream>>>((const float *)x, g, beta, (float *)out, d,
                                                                         eps);
    else
        layernorm_kernel<uint16_t><<<grid_rows(rows), kThreads, 0, stream>>>((const uint16_t *)x, g, beta,
                                                                            (uint16_t *)out, d, eps);
    FAF_HIP_CHECK_LAUNCH(fn, " rows=", rows, " d=", d, " ", act_name(act));
}

void vision_gelu(void *x, int64_t n, VisionGelu gelu, Act act, hipStream_t stream) {
    const char *fn = "vision_gelu";
    FAF_CHECK(n >= 1 && n <= kElemsCap, fn, ": n = ", n);
    const size_t es = act_elem_size(fn, act);
    check_aligned(x, es, fn, "x");
    const bool tanh_form = gelu == VisionGelu::Tanh;
    if (act == Act::F32)
        gelu_kernel<float><<<grid_for(n), kThreads, 0, stream>>>((float *)x, n, tanh_form);
    else
        gelu_kernel<uint16_t><<<grid_for(n), kThreads, 0, stream>>>((uint16_t *)x, n, tanh_form);
    FAF_HIP_CHECK_LAUNCH(fn, " n=", n, " ", act_name(act));
}

void vision_pos_add(const void *in, const uint16_t *table, const int32_t *idx, const float *w, void *out,
                    int64_t rows, int64_t d, int64_t taps, Act act, hipStream_t stream) {
    const char *fn = "vision_pos_add";
    FAF_CHECK(rows >= 1 && d >= 1, fn, ": rows = ", rows, ", d = ", d);
    FAF_CHECK(taps >= 1 && taps <= 4, fn, ": taps = ", taps, ", expected 1..4 (bilinear)");
    const size_t es = act_elem_size(fn, act);
    check_aligned(in, es, fn, "in");
    check_aligned(out, es, fn, "out");
    check_aligned(table, 2, fn, "table");
    check_aligned(idx, 4, fn, "idx");
    check_aligned(w, 4, fn, "w");
    if (act == Act::F32)
        pos_add_kernel<float><<<grid_rows(rows), kThreads, 0, stream>>>((const float *)in, table, idx, w,
                                                                        (float *)out, d, (int)taps);
    else
        pos_add_kernel<uint16_t><<<grid_rows(rows), kThreads, 0, stream>>>((const uint16_t *)in, table, idx, w,
                                                                           (uint16_t *)out, d, (int)taps);
    FAF_HIP_CHECK_LAUNCH(fn, " rows=", rows, " d=", d, " ", act_name(act));
}

void vision_rope_qk(void *qkv, int64_t n, int64_t heads, int64_t hd, int64_t grid_h, int64_t grid_w,
                    int64_t merge, float theta, Act act, hipStream_t stream) {
    const char *fn = "vision_rope_qk";
    FAF_CHECK(n >= 1 && heads >= 1, fn, ": n = ", n, ", heads = ", heads);
    FAF_CHECK(hd >= 2 && hd % 2 == 0 && (hd / 2) % 2 == 0, fn, ": head_dim ", hd,
                " must be even with an even half (freq pairs)");
    FAF_CHECK(grid_h >= 1 && grid_w >= 1 && merge >= 1 && grid_h % merge == 0 && grid_w % merge == 0,
                fn, ": grid ", grid_h, "x", grid_w, " merge ", merge);
    FAF_CHECK(n == grid_h * grid_w, fn, ": rows ", n, " != grid cells ", grid_h * grid_w);
    FAF_CHECK(std::isfinite(theta) && theta > 0.f, fn, ": theta = ", theta);
    const size_t es = act_elem_size(fn, act);
    check_aligned(qkv, es, fn, "qkv");
    if (act == Act::F32)
        rope_qk_kernel<float><<<grid_rows(n), kThreads, 0, stream>>>((float *)qkv, n, heads, hd, grid_h, grid_w,
                                                                    merge, theta);
    else
        rope_qk_kernel<uint16_t><<<grid_rows(n), kThreads, 0, stream>>>((uint16_t *)qkv, n, heads, hd, grid_h,
                                                                       grid_w, merge, theta);
    FAF_HIP_CHECK_LAUNCH(fn, " n=", n, " ", act_name(act));
}

void vision_attn(const void *qkv, void *out, int64_t n, int64_t heads, int64_t hd, Act act, hipStream_t stream) {
    const char *fn = "vision_attn";
    FAF_CHECK(n >= 1 && n <= kMaxVisionSeq, fn, ": n = ", n, ", expected 1..", kMaxVisionSeq,
                " (per-segment length; one image = one segment)");
    FAF_CHECK(heads >= 1 && hd >= 1 && heads * hd <= kElemsCap, fn, ": heads x head_dim = ", heads, " x ", hd);
    const size_t es = act_elem_size(fn, act);
    check_aligned(qkv, es, fn, "qkv");
    check_aligned(out, es, fn, "out");
    FAF_CHECK(!buffers_overlap(out, (size_t)(n * heads * hd) * es, qkv, (size_t)(n * 3 * heads * hd) * es),
                fn, ": out [", out, ", +", n * heads * hd * (int64_t)es,
                " B) overlaps qkv [", qkv, ", +", n * 3 * heads * hd * (int64_t)es,
                " B) - rows are read across all outputs (two buffers)");
    const float scale = (float)(1.0 / std::sqrt((double)hd));
    dim3 grid((unsigned)n, (unsigned)heads);
    const size_t smem = sizeof(float) * ((size_t)n + hd);
    FAF_CHECK(smem <= 64 * 1024, fn, ": shared memory ", smem, " exceeds the 64 KiB static cap");
    if (act == Act::F32)
        attn_kernel<float><<<grid, kThreads, smem, stream>>>((const float *)qkv, (float *)out, n, heads, hd, scale);
    else {
        // The WMMA path's preconditions: whole 16-byte loads of a head's columns, head dim within the padded tile.
        FAF_CHECK(hd % 8 == 0 && hd <= kAttnD, fn, ": BF16 needs head_dim % 8 == 0 and <= ", kAttnD, ", got ", hd);
        FAF_CHECK(reinterpret_cast<uintptr_t>(qkv) % 16 == 0, fn, ": BF16 needs 16-byte aligned qkv, got ", qkv);
        const dim3 g((unsigned)((n + kAttnRows - 1) / kAttnRows), (unsigned)heads);
        attn_wmma_kernel<<<g, kAttnThreads, 0, stream>>>((const uint16_t *)qkv, (uint16_t *)out, n, heads, hd, scale);
    }
    FAF_HIP_CHECK_LAUNCH(fn, " n=", n, " heads=", heads, " ", act_name(act));
}

void vision_linear_bias(const void *x, const uint16_t *w, const void *bias, void *y, int64_t M, int64_t N,
                        int64_t K, Act act, hipStream_t stream) {
    const char *fn = "vision_linear_bias";
    FAF_CHECK(M >= 1 && N >= 1 && K >= 1, fn, ": M,N,K = ", M, ", ", N, ", ", K);
    const size_t es = act_elem_size(fn, act);
    check_aligned(x, es, fn, "x");
    check_aligned(w, 2, fn, "w");
    check_aligned(bias, es, fn, "bias");
    check_aligned(y, es, fn, "y");
    FAF_CHECK(!buffers_overlap(y, (size_t)(M * N) * es, x, (size_t)(M * K) * es),
                fn, ": y overlaps x (in-place isn't supported)");
    const int64_t total = M * N;
    if (act == Act::F32)
        linear_bias_kernel<float><<<grid_for(total), kThreads, 0, stream>>>((const float *)x, w,
                                                                            (const float *)bias, (float *)y, M, N, K);
    else {
        // The WMMA path's preconditions: whole 16-wide K runs and 16-byte row loads.
        FAF_CHECK(K % 16 == 0, fn, ": BF16 needs K % 16 == 0, got K = ", K);
        FAF_CHECK(reinterpret_cast<uintptr_t>(x) % 16 == 0 && reinterpret_cast<uintptr_t>(w) % 16 == 0, fn,
                    ": BF16 needs 16-byte aligned x and w, got x = ", x, ", w = ", static_cast<const void *>(w));
        FAF_CHECK((N + kGemmBN - 1) / kGemmBN <= INT32_MAX && (M + kGemmBM - 1) / kGemmBM <= 65535, fn,
                    ": grid too large for M = ", M, ", N = ", N);
        const dim3 grid((unsigned)((N + kGemmBN - 1) / kGemmBN), (unsigned)((M + kGemmBM - 1) / kGemmBM));
        linear_bias_wmma_kernel<<<grid, kThreads, 0, stream>>>((const uint16_t *)x, w, (const uint16_t *)bias,
                                                               (uint16_t *)y, M, N, K);
    }
    FAF_HIP_CHECK_LAUNCH(fn, " M=", M, " N=", N, " K=", K, " ", act_name(act));
}

void vision_merge_regroup(const void *in, void *out, int64_t rows, int64_t d, int64_t merge, Act act,
                          hipStream_t stream) {
    const char *fn = "vision_merge_regroup";
    const int64_t m2 = merge * merge;
    FAF_CHECK(rows >= m2 && rows % m2 == 0 && d >= 1, fn, ": rows = ", rows, ", merge^2 = ", m2, ", d = ", d);
    const size_t es = act_elem_size(fn, act);
    check_aligned(in, es, fn, "in");
    check_aligned(out, es, fn, "out");
    const int64_t total = rows * d;
    if (act == Act::F32)
        merge_regroup_kernel<float><<<grid_for(total), kThreads, 0, stream>>>((const float *)in, (float *)out, d,
                                                                              m2, total);
    else
        merge_regroup_kernel<uint16_t><<<grid_for(total), kThreads, 0, stream>>>((const uint16_t *)in,
                                                                                 (uint16_t *)out, d, m2, total);
    FAF_HIP_CHECK_LAUNCH(fn, " rows=", rows, " d=", d, " ", act_name(act));
}

void vision_embedding_scatter(void *x, const int32_t *row_dev, int64_t rows, const void *merged, int64_t d,
                              int64_t total_rows, int64_t copies, int64_t out_ts, Act act, hipStream_t stream) {
    const char *fn = "vision_embedding_scatter";
    FAF_CHECK(rows >= 1 && d >= 1, fn, ": rows = ", rows, ", d = ", d);
    FAF_CHECK(copies >= 1 && out_ts >= copies * d, fn, ": copies = ", copies, ", out_ts = ", out_ts,
                ", expected out_ts >= copies * d = ", copies * d);
    FAF_CHECK(total_rows >= 1, fn, ": total_rows = ", total_rows);
    const size_t es = act_elem_size(fn, act);
    check_aligned(x, es, fn, "x");
    check_aligned(row_dev, 4, fn, "row_dev");
    check_aligned(merged, es, fn, "merged");
    // The row bounds live on the device - the caller (the session's image forward, which derives the
    // indices from its own host-side id list) validates them before the upload.
    if (act == Act::F32)
        embedding_scatter_kernel<float><<<grid_rows(rows), kThreads, 0, stream>>>(
            (float *)x, row_dev, (const float *)merged, d, out_ts, copies * d);
    else
        embedding_scatter_kernel<uint16_t><<<grid_rows(rows), kThreads, 0, stream>>>(
            (uint16_t *)x, row_dev, (const uint16_t *)merged, d, out_ts, copies * d);
    FAF_HIP_CHECK_LAUNCH(fn, " rows=", rows, " d=", d, " ", act_name(act));
}

namespace {

template <typename T>
__global__ void __launch_bounds__(kThreads)
    silu_mul_kernel(const T *gate, const T *up, T *out, int64_t n) {
    const int64_t idx = (int64_t)blockIdx.x * kThreads + threadIdx.x;
    if (idx >= n) return;
    const float g = load_as_f32(gate + idx);
    const float u = load_as_f32(up + idx);
    const float s = g / (1.0f + expf(-g));
    store_f32(out + idx, s * u);
}

template <typename T>
__global__ void __launch_bounds__(kThreads)
    pixtral_patch_embed_kernel(const T *pixels, const uint16_t *w, T *out, int64_t out_d, int64_t patch_in) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int64_t o = (int64_t)blockIdx.x * (kThreads / 32) + wid;
    const int64_t p = blockIdx.y;
    if (o >= out_d) return;
    const T *px = pixels + p * patch_in;
    const uint16_t *wr = w + o * patch_in;
    float acc = 0.0f;
    for (int64_t k = lane; k < patch_in; k += 32) {
        acc += load_as_f32(px + k) * bf16_bits_to_f32(wr[k]);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(~0ull, acc, off);
    if (lane == 0) store_f32(out + p * out_d + o, acc);
}

template <typename T>
__global__ void __launch_bounds__(kThreads)
    pixtral_rope_qk_kernel(T *q, T *k, int64_t n_patches, int64_t heads, int64_t hd, int64_t grid_w, float theta) {
    const int64_t half = hd / 2;
    const int64_t qtr = hd / 4;
    const int64_t pairs_per_row = heads * half;
    const int64_t gid = (int64_t)blockIdx.x * kThreads + threadIdx.x;
    if (gid >= n_patches * pairs_per_row) return;
    const int64_t p = gid / pairs_per_row;
    const int64_t rem = gid % pairs_per_row;
    const int64_t h_idx = rem / half;
    const int64_t i = rem % half;
    const int64_t gh = p / grid_w;
    const int64_t gw = p % grid_w;
    const float angle = (i < qtr) ? ((float)gh * powf(theta, -4.0f * (float)i / (float)hd))
                                  : ((float)gw * powf(theta, -(4.0f * (float)(i - qtr) + 2.0f) / (float)hd));
    const float c = cosf(angle);
    const float s = sinf(angle);
    const int64_t base = (p * heads + h_idx) * hd + 2 * i;
    auto rot = [&](T *buf) {
        const float a = load_as_f32(buf + base);
        const float b = load_as_f32(buf + base + 1);
        store_f32(buf + base, a * c - b * s);
        store_f32(buf + base + 1, a * s + b * c);
    };
    rot(q);
    rot(k);
}

// Fast WMMA FlashAttention for Pixtral vision (hd = 128, separate q/k/v BF16 [n, heads * 128]).
// 27,648 B LDS (fits in 32 KiB CU-mode): 32 query rows x 32 keys per tile, 2 waves x 16 rows.
constexpr int kPxRows = 32, kPxKeys = 32, kPxD = 128, kPxLd = kPxD + 8, kPxKLd = kPxKeys + 8;
constexpr int kPxThreads = 64;  // 2 waves x 16 rows

__global__ void __launch_bounds__(kPxThreads)
    pixtral_attn_hd128_wmma_kernel(const uint16_t *__restrict__ q, const uint16_t *__restrict__ k,
                                   const uint16_t *__restrict__ v, uint16_t *__restrict__ out, int64_t n,
                                   int64_t heads, float scale) {
    __shared__ __attribute__((aligned(16))) uint16_t qs[kPxRows * kPxLd];
    __shared__ __attribute__((aligned(16))) uint16_t ks[kPxKeys * kPxLd];
    __shared__ __attribute__((aligned(16))) uint16_t vt[kPxD * kPxKLd];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int64_t q0 = (int64_t)blockIdx.x * kPxRows, hh = blockIdx.y;
    const int64_t stride = heads * kPxD;
    const float scale_log2e = scale * 1.4426950408889634f;

    // Load Q rows [32, 128] (zero past n).
    for (int i = tid; i < kPxRows * (kPxD / 8); i += kPxThreads) {
        const int r = i / (kPxD / 8), c = i % (kPxD / 8);
        uint4 qv = make_uint4(0, 0, 0, 0);
        if (q0 + r < n) qv = *reinterpret_cast<const uint4 *>(q + (q0 + r) * stride + hh * kPxD + c * 8);
        *reinterpret_cast<uint4 *>(qs + r * kPxLd + c * 8) = qv;
    }
    __syncthreads();

    wmma_bf16x16 qa[kPxD / 16];
#pragma unroll
    for (int d = 0; d < kPxD / 16; ++d) qa[d] = wmma_load_rows_a16(qs + wave * 16 * kPxLd + d * 16, kPxLd);

    wmma_f32x8 o[kPxD / 16] = {};
    float mrow[8], lrow[8];
#pragma unroll
    for (int idx = 0; idx < 8; ++idx) mrow[idx] = -INFINITY, lrow[idx] = 0.f;

    static_assert((kPxThreads / 32) * 16 * kPxKLd <= kPxRows * kPxLd, "P must fit in Q staging area");
    uint16_t *pw = qs + wave * 16 * kPxKLd;

    for (int64_t k0 = 0; k0 < n; k0 += kPxKeys) {
        __syncthreads();
        for (int i = tid; i < kPxKeys * (kPxD / 8); i += kPxThreads) {
            const int r = i / (kPxD / 8), c = i % (kPxD / 8);
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (k0 + r < n) {
                const int64_t off = (k0 + r) * stride + hh * kPxD + c * 8;
                kv = *reinterpret_cast<const uint4 *>(k + off);
                vv = *reinterpret_cast<const uint4 *>(v + off);
            }
            *reinterpret_cast<uint4 *>(ks + r * kPxLd + c * 8) = kv;
            const uint16_t *ve = reinterpret_cast<const uint16_t *>(&vv);
#pragma unroll
            for (int e = 0; e < 8; ++e) vt[(c * 8 + e) * kPxKLd + r] = ve[e];
        }
        __syncthreads();

        // S for this wave's 16 rows x 32 keys: 2 tiles of 16 keys.
        wmma_f32x8 sc[kPxKeys / 16];
#pragma unroll
        for (int t = 0; t < kPxKeys / 16; ++t) {
            sc[t] = wmma_f32x8{};
#pragma unroll
            for (int d = 0; d < kPxD / 16; ++d)
                sc[t] = wmma_bf16(qa[d], wmma_load_rows_a16(ks + t * 16 * kPxLd + d * 16, kPxLd), sc[t]);
            const bool masked = k0 + t * 16 + (lane & 15) >= n;
#pragma unroll
            for (int idx = 0; idx < 8; ++idx) sc[t][idx] = masked ? -INFINITY : sc[t][idx] * scale_log2e;
        }

        // Online softmax per row over the half-wave's 16 lanes.
        float alpha[8];
#pragma unroll
        for (int idx = 0; idx < 8; ++idx) {
            float mx = fmaxf(sc[0][idx], sc[1][idx]);
#pragma unroll
            for (int o2 = 1; o2 < 16; o2 <<= 1) mx = fmaxf(mx, __shfl_xor(mx, o2, 32));
            const float mnew = fmaxf(mrow[idx], mx);
            alpha[idx] = exp2f(mrow[idx] - mnew);
            float sum = 0.f;
#pragma unroll
            for (int t = 0; t < kPxKeys / 16; ++t) {
                const float pv = exp2f(sc[t][idx] - mnew);
                sum += pv;
                pw[wmma_c_row(idx) * kPxKLd + t * 16 + (lane & 15)] = f32_to_bf16_bits(pv);
            }
#pragma unroll
            for (int o2 = 1; o2 < 16; o2 <<= 1) sum += __shfl_xor(sum, o2, 32);
            lrow[idx] = lrow[idx] * alpha[idx] + sum;
            mrow[idx] = mnew;
        }
#pragma unroll
        for (int d = 0; d < kPxD / 16; ++d)
#pragma unroll
            for (int idx = 0; idx < 8; ++idx) o[d][idx] *= alpha[idx];
        __syncthreads();

        // P V for this tile accumulated straight into FP32 o[d] (zero extra op[] VGPRs -> 0 spills).
#pragma unroll
        for (int t = 0; t < kPxKeys / 16; ++t) {
            const wmma_bf16x16 pa = wmma_load_rows_a16(pw + t * 16, kPxKLd);
#pragma unroll
            for (int d = 0; d < kPxD / 16; ++d)
                o[d] = wmma_bf16(pa, wmma_load_rows_a16(vt + d * 16 * kPxKLd + t * 16, kPxKLd), o[d]);
        }
    }

#pragma unroll
    for (int d = 0; d < kPxD / 16; ++d) {
        const int64_t col = d * 16 + (lane & 15);
#pragma unroll
        for (int idx = 0; idx < 8; ++idx) {
            const int64_t row = q0 + wave * 16 + wmma_c_row(idx);
            if (row < n) out[row * stride + hh * kPxD + col] = f32_to_bf16_bits(o[d][idx] / lrow[idx]);
        }
    }
}

template <typename T>
__global__ void __launch_bounds__(32)
    pixtral_attn_hd128_kernel(const T *q, const T *k, const T *v, T *out, int64_t n, int64_t heads, float scale) {
    const int lane = threadIdx.x & 31;
    const int64_t row = blockIdx.x;
    const int64_t h = blockIdx.y;
    const int64_t stride = heads * 128;
    const T *q_ptr = q + row * stride + h * 128 + lane * 4;
    float q_reg[4], acc[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        q_reg[e] = load_as_f32(q_ptr + e);
        acc[e] = 0.0f;
    }
    float m_i = -1e30f;
    float l_i = 0.0f;
    for (int64_t j = 0; j < n; ++j) {
        const T *k_ptr = k + j * stride + h * 128 + lane * 4;
        const T *v_ptr = v + j * stride + h * 128 + lane * 4;
        float dot = 0.0f;
#pragma unroll
        for (int e = 0; e < 4; ++e) dot += q_reg[e] * load_as_f32(k_ptr + e);
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(~0ull, dot, off);
        const float sc = dot * scale;
        const float m_new = fmaxf(m_i, sc);
        const float alpha = expf(m_i - m_new);
        const float p = expf(sc - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[e] = acc[e] * alpha + p * load_as_f32(v_ptr + e);
    }
    const float inv_l = 1.0f / l_i;
    T *out_ptr = out + row * stride + h * 128 + lane * 4;
#pragma unroll
    for (int e = 0; e < 4; ++e) store_f32(out_ptr + e, acc[e] * inv_l);
}

template <typename T>
__global__ void __launch_bounds__(kThreads)
    pixtral_patch_merger_unfold_kernel(const T *in, T *out, int64_t grid_w, int64_t mh, int64_t mw, int64_t d,
                                       int64_t merge) {
    const int64_t m2 = merge * merge;
    const int64_t out_d = d * m2;
    const int64_t total = mh * mw * out_d;
    const int64_t gid = (int64_t)blockIdx.x * kThreads + threadIdx.x;
    if (gid >= total) return;
    const int64_t u = gid / out_d;
    const int64_t col = gid % out_d;
    const int64_t bh = u / mw, bw = u % mw;
    const int64_t c = col / m2;
    const int64_t sub = col % m2;
    const int64_t dh = sub / merge, dw = sub % merge;
    const int64_t in_row = (bh * merge + dh) * grid_w + (bw * merge + dw);
    out[gid] = in[in_row * d + c];
}

}  // namespace

void vision_silu_mul(const void *gate, const void *up, void *out, int64_t n, Act act, hipStream_t stream) {
    const char *fn = "vision_silu_mul";
    FAF_CHECK(n >= 1, fn, ": n = ", n);
    const size_t es = act_elem_size(fn, act);
    check_aligned(gate, es, fn, "gate");
    check_aligned(up, es, fn, "up");
    check_aligned(out, es, fn, "out");
    if (act == Act::F32)
        silu_mul_kernel<float><<<grid_for(n), kThreads, 0, stream>>>((const float *)gate, (const float *)up,
                                                                     (float *)out, n);
    else
        silu_mul_kernel<uint16_t><<<grid_for(n), kThreads, 0, stream>>>((const uint16_t *)gate, (const uint16_t *)up,
                                                                        (uint16_t *)out, n);
    FAF_HIP_CHECK_LAUNCH(fn, " n=", n);
}

void pixtral_patch_embed(const void *pixels, const uint16_t *w, void *out, int64_t n_patches, int64_t out_d,
                         int64_t patch_in, Act act, hipStream_t stream) {
    const char *fn = "pixtral_patch_embed";
    FAF_CHECK(n_patches >= 1 && out_d >= 1 && patch_in >= 1, fn, ": bad dims");
    const size_t es = act_elem_size(fn, act);
    check_aligned(pixels, es, fn, "pixels");
    check_aligned(w, 2, fn, "w");
    check_aligned(out, es, fn, "out");
    const dim3 grid((unsigned)((out_d + 7) / 8), (unsigned)n_patches);
    if (act == Act::F32)
        pixtral_patch_embed_kernel<float><<<grid, kThreads, 0, stream>>>((const float *)pixels, w, (float *)out,
                                                                         out_d, patch_in);
    else
        pixtral_patch_embed_kernel<uint16_t><<<grid, kThreads, 0, stream>>>((const uint16_t *)pixels, w,
                                                                            (uint16_t *)out, out_d, patch_in);
    FAF_HIP_CHECK_LAUNCH(fn, " n_patches=", n_patches);
}

void pixtral_rope_qk(void *q, void *k, int64_t n_patches, int64_t heads, int64_t hd, int64_t grid_h, int64_t grid_w,
                     float theta, Act act, hipStream_t stream) {
    const char *fn = "pixtral_rope_qk";
    FAF_CHECK(n_patches == grid_h * grid_w && hd % 4 == 0, fn, ": bad dims");
    const size_t es = act_elem_size(fn, act);
    check_aligned(q, es, fn, "q");
    check_aligned(k, es, fn, "k");
    const int64_t total = n_patches * heads * (hd / 2);
    if (act == Act::F32)
        pixtral_rope_qk_kernel<float><<<grid_for(total), kThreads, 0, stream>>>((float *)q, (float *)k, n_patches,
                                                                                heads, hd, grid_w, theta);
    else
        pixtral_rope_qk_kernel<uint16_t><<<grid_for(total), kThreads, 0, stream>>>((uint16_t *)q, (uint16_t *)k,
                                                                                   n_patches, heads, hd, grid_w, theta);
    FAF_HIP_CHECK_LAUNCH(fn, " n_patches=", n_patches);
}

void pixtral_vision_attn(const void *q, const void *k, const void *v, void *out, int64_t n, int64_t heads, int64_t hd,
                         Act act, hipStream_t stream) {
    const char *fn = "pixtral_vision_attn";
    FAF_CHECK(n >= 1 && heads >= 1 && hd == 128, fn, ": expected hd=128, got ", hd);
    const size_t es = act_elem_size(fn, act);
    check_aligned(q, es, fn, "q");
    check_aligned(k, es, fn, "k");
    check_aligned(v, es, fn, "v");
    check_aligned(out, es, fn, "out");
    const float scale = (float)(1.0 / std::sqrt((double)hd));
    if (act == Act::BF16 && n >= 32 && ((uintptr_t)q % 16 == 0) && ((uintptr_t)k % 16 == 0) &&
        ((uintptr_t)v % 16 == 0)) {
        const dim3 grid((unsigned)((n + kPxRows - 1) / kPxRows), (unsigned)heads);
        pixtral_attn_hd128_wmma_kernel<<<grid, dim3(kPxThreads), 0, stream>>>(
            (const uint16_t *)q, (const uint16_t *)k, (const uint16_t *)v, (uint16_t *)out, n, heads, scale);
    } else if (act == Act::F32) {
        const dim3 grid((unsigned)n, (unsigned)heads);
        pixtral_attn_hd128_kernel<float><<<grid, dim3(32), 0, stream>>>((const float *)q, (const float *)k,
                                                                        (const float *)v, (float *)out, n, heads, scale);
    } else {
        const dim3 grid((unsigned)n, (unsigned)heads);
        pixtral_attn_hd128_kernel<uint16_t><<<grid, dim3(32), 0, stream>>>(
            (const uint16_t *)q, (const uint16_t *)k, (const uint16_t *)v, (uint16_t *)out, n, heads, scale);
    }
    FAF_HIP_CHECK_LAUNCH(fn, " n=", n);
}

void pixtral_patch_merger_unfold(const void *in, void *out, int64_t grid_h, int64_t grid_w, int64_t d, int64_t merge,
                                 Act act, hipStream_t stream) {
    const char *fn = "pixtral_patch_merger_unfold";
    FAF_CHECK(grid_h % merge == 0 && grid_w % merge == 0 && d >= 1, fn, ": bad grid");
    const size_t es = act_elem_size(fn, act);
    check_aligned(in, es, fn, "in");
    check_aligned(out, es, fn, "out");
    const int64_t mh = grid_h / merge, mw = grid_w / merge;
    const int64_t total = mh * mw * d * merge * merge;
    if (act == Act::F32)
        pixtral_patch_merger_unfold_kernel<float><<<grid_for(total), kThreads, 0, stream>>>(
            (const float *)in, (float *)out, grid_w, mh, mw, d, merge);
    else
        pixtral_patch_merger_unfold_kernel<uint16_t><<<grid_for(total), kThreads, 0, stream>>>(
            (const uint16_t *)in, (uint16_t *)out, grid_w, mh, mw, d, merge);
    FAF_HIP_CHECK_LAUNCH(fn, " mh=", mh, " mw=", mw);
}


// ------------------------------------------------------------------ MiniCPM-o 5.5 vision helpers

__global__ void minicpm_patch_unfold_pad_kernel(const uint16_t *__restrict__ pv, uint16_t *__restrict__ out,
                                                int64_t n_patches, int64_t P, int64_t pad_k) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = n_patches * pad_k;
    if (idx >= total) return;
    const int64_t p = idx / pad_k;
    const int64_t k = idx - p * pad_k;
    const int64_t pp = P * P;
    if (k >= 3 * pp) {
        out[idx] = 0;
        return;
    }
    const int64_t c = k / pp;
    const int64_t rem = k - c * pp;
    const int64_t r = rem / P;
    const int64_t col = rem - r * P;
    const int64_t w_in = n_patches * P;
    out[idx] = pv[(c * P + r) * w_in + p * P + col];
}

template <typename T>
__global__ void minicpm_window_2x2_regroup_kernel(const T *__restrict__ in, T *__restrict__ out,
                                                  int64_t grid_w, int64_t mw, int64_t total_out, int64_t d) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_out) return;
    const int64_t row = idx / d;
    const int64_t col = idx - row * d;
    const int64_t win = row >> 2;
    const int64_t slot = row & 3;
    const int64_t bh = win / mw;
    const int64_t bw = win - bh * mw;
    const int64_t dh = slot >> 1;
    const int64_t dw = slot & 1;
    const int64_t src_row = (bh * 2 + dh) * grid_w + (bw * 2 + dw);
    out[idx] = in[src_row * d + col];
}

template <typename T>
__global__ void minicpm_mean4_kernel(const T *__restrict__ in, T *__restrict__ out, int64_t num_win, int64_t d) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = num_win * d;
    if (idx >= total) return;
    const int64_t w = idx / d;
    const int64_t c = idx - w * d;
    const int64_t base = (w * 4) * d + c;
    const float s = load_as_f32(in + base) + load_as_f32(in + base + d) + load_as_f32(in + base + 2 * d) +
                    load_as_f32(in + base + 3 * d);
    store_f32(out + idx, 0.25f * s);
}

template <typename T>
__global__ void minicpm_window4_attn_kernel(const T *__restrict__ qkv, T *__restrict__ out,
                                            int64_t heads, int64_t hd, float scale) {
    const int64_t win = (int64_t)blockIdx.x;
    const int64_t h = (int64_t)blockIdx.y;
    const int lane = (int)threadIdx.x;
    const int64_t d = heads * hd;
    const int64_t row_stride = 3 * d;
    const int64_t base_win = win * 4;
    const int64_t h_off = h * hd;

    for (int r = 0; r < 4; ++r) {
        const T *q_row = qkv + (base_win + r) * row_stride + h_off;
        float s[4];
        float m = -1e30f;
        for (int c = 0; c < 4; ++c) {
            const T *k_row = qkv + (base_win + c) * row_stride + d + h_off;
            float dot = 0.0f;
            for (int64_t i = lane; i < hd; i += 32) {
                dot += load_as_f32(q_row + i) * load_as_f32(k_row + i);
            }
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor(dot, off, 32);
            }
            s[c] = dot * scale;
            if (s[c] > m) m = s[c];
        }
        float e0 = expf(s[0] - m), e1 = expf(s[1] - m), e2 = expf(s[2] - m), e3 = expf(s[3] - m);
        float inv = 1.0f / (e0 + e1 + e2 + e3);
        e0 *= inv; e1 *= inv; e2 *= inv; e3 *= inv;

        const T *v0 = qkv + (base_win + 0) * row_stride + 2 * d + h_off;
        const T *v1 = qkv + (base_win + 1) * row_stride + 2 * d + h_off;
        const T *v2 = qkv + (base_win + 2) * row_stride + 2 * d + h_off;
        const T *v3 = qkv + (base_win + 3) * row_stride + 2 * d + h_off;
        T *o_row = out + (base_win + r) * d + h_off;
        for (int64_t i = lane; i < hd; i += 32) {
            const float val = e0 * load_as_f32(v0 + i) + e1 * load_as_f32(v1 + i) +
                              e2 * load_as_f32(v2 + i) + e3 * load_as_f32(v3 + i);
            store_f32(o_row + i, val);
        }
    }
}

void minicpm_patch_unfold_pad(const uint16_t *pixel_values, uint16_t *out, int64_t n_patches,
                              int64_t patch_size, int64_t pad_k, hipStream_t stream) {
    const char *fn = "minicpm_patch_unfold_pad";
    FAF_CHECK(n_patches >= 1 && patch_size >= 1 && pad_k >= 3 * patch_size * patch_size, fn, ": bad dims");
    const int64_t total = n_patches * pad_k;
    minicpm_patch_unfold_pad_kernel<<<grid_for(total), kThreads, 0, stream>>>(
        pixel_values, out, n_patches, patch_size, pad_k);
    FAF_HIP_CHECK_LAUNCH(fn, " n_patches=", n_patches);
}

void minicpm_window_2x2_regroup(const void *in, void *out, int64_t grid_h, int64_t grid_w, int64_t d,
                                Act act, hipStream_t stream) {
    const char *fn = "minicpm_window_2x2_regroup";
    FAF_CHECK(grid_h >= 2 && grid_w >= 2 && (grid_h % 2) == 0 && (grid_w % 2) == 0 && d >= 1, fn, ": bad grid");
    const size_t es = act_elem_size(fn, act);
    check_aligned(in, es, fn, "in");
    check_aligned(out, es, fn, "out");
    const int64_t mw = grid_w / 2;
    const int64_t total = grid_h * grid_w * d;
    if (act == Act::F32)
        minicpm_window_2x2_regroup_kernel<float><<<grid_for(total), kThreads, 0, stream>>>(
            (const float *)in, (float *)out, grid_w, mw, total, d);
    else
        minicpm_window_2x2_regroup_kernel<uint16_t><<<grid_for(total), kThreads, 0, stream>>>(
            (const uint16_t *)in, (uint16_t *)out, grid_w, mw, total, d);
    FAF_HIP_CHECK_LAUNCH(fn, " grid=", grid_h, "x", grid_w);
}

void minicpm_mean4(const void *in, void *out, int64_t num_win, int64_t d, Act act, hipStream_t stream) {
    const char *fn = "minicpm_mean4";
    FAF_CHECK(num_win >= 1 && d >= 1, fn, ": bad dims");
    const size_t es = act_elem_size(fn, act);
    check_aligned(in, es, fn, "in");
    check_aligned(out, es, fn, "out");
    const int64_t total = num_win * d;
    if (act == Act::F32)
        minicpm_mean4_kernel<float><<<grid_for(total), kThreads, 0, stream>>>(
            (const float *)in, (float *)out, num_win, d);
    else
        minicpm_mean4_kernel<uint16_t><<<grid_for(total), kThreads, 0, stream>>>(
            (const uint16_t *)in, (uint16_t *)out, num_win, d);
    FAF_HIP_CHECK_LAUNCH(fn, " num_win=", num_win);
}

void minicpm_window4_attn(const void *qkv, void *out, int64_t num_win, int64_t heads, int64_t hd,
                          Act act, hipStream_t stream) {
    const char *fn = "minicpm_window4_attn";
    FAF_CHECK(num_win >= 1 && heads >= 1 && hd >= 1, fn, ": bad dims");
    const size_t es = act_elem_size(fn, act);
    check_aligned(qkv, es, fn, "qkv");
    check_aligned(out, es, fn, "out");
    const float scale = (float)(1.0 / std::sqrt((double)hd));
    const dim3 grid((unsigned)num_win, (unsigned)heads);
    if (act == Act::F32)
        minicpm_window4_attn_kernel<float><<<grid, dim3(32), 0, stream>>>(
            (const float *)qkv, (float *)out, heads, hd, scale);
    else
        minicpm_window4_attn_kernel<uint16_t><<<grid, dim3(32), 0, stream>>>(
            (const uint16_t *)qkv, (uint16_t *)out, heads, hd, scale);
    FAF_HIP_CHECK_LAUNCH(fn, " num_win=", num_win, " heads=", heads);
}


// ------------------------------------------------------------------ MiniCPM-o 5.5 audio helpers

__global__ void minicpm_conv1d_k3_unfold_kernel(const uint16_t *__restrict__ in, uint16_t *__restrict__ out,
                                                int64_t c_in, int64_t t_in, int64_t t_out, int64_t stride,
                                                int channel_first) {
    const int64_t k_dim = c_in * 3;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= t_out * k_dim) return;
    const int64_t to = idx / k_dim;
    const int64_t k = idx - to * k_dim;
    const int64_t c = k / 3;
    const int64_t dk = k - c * 3;
    const int64_t ti = to * stride + dk - 1;
    if (ti < 0 || ti >= t_in) {
        out[idx] = 0;
        return;
    }
    out[idx] = channel_first ? in[c * t_in + ti] : in[ti * c_in + c];
}

template <typename T>
__global__ void minicpm_kv_append_kernel(const T *__restrict__ qkv, T *__restrict__ k_cache, T *__restrict__ v_cache,
                                         int64_t t_new, int64_t past_len, int64_t d) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= t_new * d) return;
    const int64_t r = idx / d;
    const int64_t c = idx - r * d;
    const T *row = qkv + r * (3 * d);
    k_cache[(past_len + r) * d + c] = row[d + c];
    v_cache[(past_len + r) * d + c] = row[2 * d + c];
}

// 8-wave Split-KV streaming Whisper attention (hd <= 128), zero-spill LDS log-sum-exp merge.
template <typename T>
__global__ void minicpm_whisper_kv_attn_kernel(const T *__restrict__ qkv, const T *__restrict__ k_cache,
                                               const T *__restrict__ v_cache, T *__restrict__ out,
                                               int64_t total_kv, int64_t heads, int64_t hd, float scale) {
    constexpr int kWaves = 8;
    const int64_t r = (int64_t)blockIdx.x;
    const int64_t h = (int64_t)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int64_t d = heads * hd;
    const int64_t h_off = h * hd;
    const T *q_row = qkv + r * (3 * d) + h_off;

    __shared__ float s_m[kWaves];
    __shared__ float s_l[kWaves];
    __shared__ float s_o[kWaves][128];

    float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ov[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int n_el = 0;
    for (int64_t i = lane; i < hd; i += 32) qv[n_el++] = load_as_f32(q_row + i);

    float m = -1e30f;
    float l = 0.0f;
    for (int64_t c = wave; c < total_kv; c += kWaves) {
        const T *k_row = k_cache + c * d + h_off;
        float dot = 0.0f;
        int e = 0;
        for (int64_t i = lane; i < hd; i += 32) dot += qv[e++] * load_as_f32(k_row + i);
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
        const float s = dot * scale;
        const float m_new = (s > m) ? s : m;
        const float alpha = expf(m - m_new);
        const float beta = expf(s - m_new);
        const T *v_row = v_cache + c * d + h_off;
        e = 0;
        for (int64_t i = lane; i < hd; i += 32) {
            ov[e] = ov[e] * alpha + beta * load_as_f32(v_row + i);
            ++e;
        }
        l = l * alpha + beta;
        m = m_new;
    }

    if (lane == 0) {
        s_m[wave] = m;
        s_l[wave] = l;
    }
    int e = 0;
    for (int64_t i = lane; i < hd; i += 32) s_o[wave][i] = ov[e++];
    __syncthreads();

    if (wave == 0) {
        float m_all = -1e30f;
        for (int w = 0; w < kWaves; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > m_all) m_all = s_m[w];
        }
        float l_all = 0.0f;
        float w_scale[kWaves];
        for (int w = 0; w < kWaves; ++w) {
            if (s_l[w] > 0.0f) {
                w_scale[w] = expf(s_m[w] - m_all);
                l_all += s_l[w] * w_scale[w];
            } else {
                w_scale[w] = 0.0f;
            }
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        T *o_row = out + r * d + h_off;
        for (int64_t i = lane; i < hd; i += 32) {
            float acc = 0.0f;
            for (int w = 0; w < kWaves; ++w) acc += s_o[w][i] * w_scale[w];
            store_f32(o_row + i, acc * inv_l);
        }
    }
}

template <typename T>
__global__ void minicpm_relu_kernel(T *__restrict__ x, int64_t n) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float v = load_as_f32(x + idx);
    if (v < 0.0f) store_f32(x + idx, 0.0f);
}

template <typename T>
__global__ void minicpm_avg_pool1d_kernel(const T *__restrict__ in, T *__restrict__ out,
                                          int64_t t_out, int64_t d, int64_t step) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= t_out * d) return;
    const int64_t to = idx / d;
    const int64_t c = idx - to * d;
    float s = 0.0f;
    const int64_t base = to * step;
    for (int64_t k = 0; k < step; ++k) {
        s += load_as_f32(in + (base + k) * d + c);
    }
    store_f32(out + idx, s / (float)step);
}

void minicpm_conv1d_k3_unfold(const uint16_t *in, uint16_t *out, int64_t c_in, int64_t t_in,
                              int64_t stride, bool channel_first, hipStream_t stream) {
    const char *fn = "minicpm_conv1d_k3_unfold";
    FAF_CHECK(c_in >= 1 && t_in >= 1 && (stride == 1 || stride == 2), fn, ": bad dims");
    const int64_t t_out = (t_in + stride - 1) / stride;
    const int64_t total = t_out * c_in * 3;
    minicpm_conv1d_k3_unfold_kernel<<<grid_for(total), kThreads, 0, stream>>>(
        in, out, c_in, t_in, t_out, stride, channel_first ? 1 : 0);
    FAF_HIP_CHECK_LAUNCH(fn, " t_out=", t_out);
}

void minicpm_whisper_kv_attn(const void *qkv, void *k_cache, void *v_cache, void *out,
                             int64_t t_new, int64_t past_len, int64_t heads, int64_t hd,
                             Act act, hipStream_t stream) {
    const char *fn = "minicpm_whisper_kv_attn";
    FAF_CHECK(t_new >= 1 && past_len >= 0 && heads >= 1 && hd >= 1 && hd <= 128, fn, ": bad dims");
    const size_t es = act_elem_size(fn, act);
    check_aligned(qkv, es, fn, "qkv");
    check_aligned(k_cache, es, fn, "k_cache");
    check_aligned(v_cache, es, fn, "v_cache");
    check_aligned(out, es, fn, "out");
    const int64_t d = heads * hd;
    const int64_t total_kv = past_len + t_new;
    const float scale = (float)(1.0 / std::sqrt((double)hd));
    const dim3 grid((unsigned)t_new, (unsigned)heads);
    if (act == Act::F32) {
        minicpm_kv_append_kernel<float><<<grid_for(t_new * d), kThreads, 0, stream>>>(
            (const float *)qkv, (float *)k_cache, (float *)v_cache, t_new, past_len, d);
        minicpm_whisper_kv_attn_kernel<float><<<grid, dim3(256), 0, stream>>>(
            (const float *)qkv, (const float *)k_cache, (const float *)v_cache, (float *)out,
            total_kv, heads, hd, scale);
    } else {
        minicpm_kv_append_kernel<uint16_t><<<grid_for(t_new * d), kThreads, 0, stream>>>(
            (const uint16_t *)qkv, (uint16_t *)k_cache, (uint16_t *)v_cache, t_new, past_len, d);
        minicpm_whisper_kv_attn_kernel<uint16_t><<<grid, dim3(256), 0, stream>>>(
            (const uint16_t *)qkv, (const uint16_t *)k_cache, (const uint16_t *)v_cache, (uint16_t *)out,
            total_kv, heads, hd, scale);
    }
    FAF_HIP_CHECK_LAUNCH(fn, " t_new=", t_new, " total_kv=", total_kv);
}

void minicpm_relu(void *x, int64_t n, Act act, hipStream_t stream) {
    const char *fn = "minicpm_relu";
    FAF_CHECK(n >= 1, fn, ": bad n");
    if (act == Act::F32)
        minicpm_relu_kernel<float><<<grid_for(n), kThreads, 0, stream>>>((float *)x, n);
    else
        minicpm_relu_kernel<uint16_t><<<grid_for(n), kThreads, 0, stream>>>((uint16_t *)x, n);
    FAF_HIP_CHECK_LAUNCH(fn, " n=", n);
}

void minicpm_avg_pool1d(const void *in, void *out, int64_t t_in, int64_t d, int64_t step,
                        Act act, hipStream_t stream) {
    const char *fn = "minicpm_avg_pool1d";
    FAF_CHECK(t_in >= step && step >= 1 && d >= 1, fn, ": bad dims");
    const int64_t t_out = t_in / step;
    const int64_t total = t_out * d;
    if (act == Act::F32)
        minicpm_avg_pool1d_kernel<float><<<grid_for(total), kThreads, 0, stream>>>(
            (const float *)in, (float *)out, t_out, d, step);
    else
        minicpm_avg_pool1d_kernel<uint16_t><<<grid_for(total), kThreads, 0, stream>>>(
            (const uint16_t *)in, (uint16_t *)out, t_out, d, step);
    FAF_HIP_CHECK_LAUNCH(fn, " t_out=", t_out);
}


// ------------------------------------------------------------------ MiniCPM-o 5.5 Llama TTS helper

template <typename T>
__global__ void minicpm_llama_kv_rope_store_kernel(const T *__restrict__ qkv, T *__restrict__ k_cache,
                                                   T *__restrict__ v_cache, int64_t t_new, int64_t past_len,
                                                   int64_t heads, int64_t hd, float rope_theta) {
    const int64_t d = heads * hd;
    const int64_t half = hd / 2;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= t_new * heads * half) return;
    const int64_t r = idx / (heads * half);
    const int64_t rem = idx - r * (heads * half);
    const int64_t h = rem / half;
    const int64_t j = rem - h * half;

    const float pos = (float)(past_len + r);
    const float ang = pos * powf(rope_theta, -2.0f * (float)j / (float)hd);
    const float c = cosf(ang), s = sinf(ang);

    const T *row = qkv + r * (3 * d);
    const int64_t off0 = h * hd + j;
    const int64_t off1 = h * hd + j + half;

    const float k0 = load_as_f32(row + d + off0), k1 = load_as_f32(row + d + off1);
    store_f32(k_cache + (past_len + r) * d + off0, k0 * c - k1 * s);
    store_f32(k_cache + (past_len + r) * d + off1, k1 * c + k0 * s);

    v_cache[(past_len + r) * d + off0] = row[2 * d + off0];
    v_cache[(past_len + r) * d + off1] = row[2 * d + off1];
}

// 8-wave Split-KV causal attention for MiniCPM-o 20L Llama TTS (hd <= 128).
// Each of the 8 waves (32 lanes) processes strided KV positions c = wave + 8*k,
// then wave 0 merges the 8 partial (m, l, o) accumulators in LDS with exact log-sum-exp.
template <typename T>
__global__ void minicpm_llama_causal_attn_kernel(const T *__restrict__ qkv, const T *__restrict__ k_cache,
                                                 const T *__restrict__ v_cache, T *__restrict__ out,
                                                 int64_t past_len, int64_t heads, int64_t hd, float scale,
                                                 float rope_theta) {
    constexpr int kWaves = 8;
    const int64_t r = (int64_t)blockIdx.x;
    const int64_t h = (int64_t)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int64_t d = heads * hd;
    const int64_t half = hd / 2;
    const int64_t h_off = h * hd;
    const int64_t kv_len = past_len + r + 1;
    const float pos = (float)(past_len + r);

    __shared__ float s_q[128];
    __shared__ float s_m[kWaves];
    __shared__ float s_l[kWaves];
    __shared__ float s_o[kWaves][128];

    // Wave 0 computes RoPE-rotated Q once into shared memory
    if (wave == 0) {
        const T *q_row = qkv + r * (3 * d) + h_off;
        for (int64_t i = lane; i < hd; i += 32) {
            const bool hi = (i >= half);
            const int64_t j = hi ? (i - half) : i;
            const float ang = pos * powf(rope_theta, -2.0f * (float)j / (float)hd);
            const float c = cosf(ang), s = sinf(ang);
            const float q0 = load_as_f32(q_row + j);
            const float q1 = load_as_f32(q_row + j + half);
            s_q[i] = hi ? (q1 * c + q0 * s) : (q0 * c - q1 * s);
        }
    }
    __syncthreads();

    float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ov[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int n_el = 0;
    for (int64_t i = lane; i < hd; i += 32) qv[n_el++] = s_q[i];

    float m = -1e30f, l = 0.0f;
    for (int64_t c = wave; c < kv_len; c += kWaves) {
        const T *k_row = k_cache + c * d + h_off;
        float dot = 0.0f;
        int e = 0;
        for (int64_t i = lane; i < hd; i += 32) dot += qv[e++] * load_as_f32(k_row + i);
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
        const float s = dot * scale;
        const float m_new = (s > m) ? s : m;
        const float alpha = expf(m - m_new);
        const float beta = expf(s - m_new);
        const T *v_row = v_cache + c * d + h_off;
        e = 0;
        for (int64_t i = lane; i < hd; i += 32) {
            ov[e] = ov[e] * alpha + beta * load_as_f32(v_row + i);
            ++e;
        }
        l = l * alpha + beta;
        m = m_new;
    }

    if (lane == 0) {
        s_m[wave] = m;
        s_l[wave] = l;
    }
    int e = 0;
    for (int64_t i = lane; i < hd; i += 32) s_o[wave][i] = ov[e++];
    __syncthreads();

    if (wave == 0) {
        float m_all = -1e30f;
        for (int w = 0; w < kWaves; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > m_all) m_all = s_m[w];
        }
        float l_all = 0.0f;
        float w_scale[kWaves];
        for (int w = 0; w < kWaves; ++w) {
            if (s_l[w] > 0.0f) {
                w_scale[w] = expf(s_m[w] - m_all);
                l_all += s_l[w] * w_scale[w];
            } else {
                w_scale[w] = 0.0f;
            }
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        T *o_row = out + r * d + h_off;
        for (int64_t i = lane; i < hd; i += 32) {
            float acc = 0.0f;
            for (int w = 0; w < kWaves; ++w) acc += s_o[w][i] * w_scale[w];
            store_f32(o_row + i, acc * inv_l);
        }
    }
}

void minicpm_llama_rope_kv_attn(const void *qkv, void *k_cache, void *v_cache, void *out,
                                int64_t t_new, int64_t past_len, int64_t heads, int64_t hd,
                                float rope_theta, Act act, hipStream_t stream) {
    const char *fn = "minicpm_llama_rope_kv_attn";
    FAF_CHECK(t_new >= 1 && past_len >= 0 && heads >= 1 && hd >= 2 && (hd % 2) == 0 && hd <= 128, fn, ": bad dims");
    const size_t es = act_elem_size(fn, act);
    check_aligned(qkv, es, fn, "qkv");
    check_aligned(k_cache, es, fn, "k_cache");
    check_aligned(v_cache, es, fn, "v_cache");
    check_aligned(out, es, fn, "out");
    const float scale = (float)(1.0 / std::sqrt((double)hd));
    const int64_t rope_n = t_new * heads * (hd / 2);
    const dim3 grid((unsigned)t_new, (unsigned)heads);
    if (act == Act::F32) {
        minicpm_llama_kv_rope_store_kernel<float><<<grid_for(rope_n), kThreads, 0, stream>>>(
            (const float *)qkv, (float *)k_cache, (float *)v_cache, t_new, past_len, heads, hd, rope_theta);
        minicpm_llama_causal_attn_kernel<float><<<grid, dim3(256), 0, stream>>>(
            (const float *)qkv, (const float *)k_cache, (const float *)v_cache, (float *)out,
            past_len, heads, hd, scale, rope_theta);
    } else {
        minicpm_llama_kv_rope_store_kernel<uint16_t><<<grid_for(rope_n), kThreads, 0, stream>>>(
            (const uint16_t *)qkv, (uint16_t *)k_cache, (uint16_t *)v_cache, t_new, past_len, heads, hd, rope_theta);
        minicpm_llama_causal_attn_kernel<uint16_t><<<grid, dim3(256), 0, stream>>>(
            (const uint16_t *)qkv, (const uint16_t *)k_cache, (const uint16_t *)v_cache, (uint16_t *)out,
            past_len, heads, hd, scale, rope_theta);
    }
    FAF_HIP_CHECK_LAUNCH(fn, " t_new=", t_new, " past_len=", past_len);
}

}  // namespace faf::kernels
