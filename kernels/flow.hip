#include "kernels/flow.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"

#include <cmath>

namespace faf::kernels {
namespace {

constexpr int kThreads = 256;
inline dim3 grid_for(int64_t n) { return dim3((unsigned)((n + kThreads - 1) / kThreads)); }

// 16x16 tiled FP32 GEMM (256 threads/block, 0 spills)
constexpr int kTile = 16;
__global__ void __launch_bounds__(256)
flow_linear_bias_f32_kernel(const float *__restrict__ x, const float *__restrict__ w,
                            const float *__restrict__ bias, float *__restrict__ y,
                            int64_t M, int64_t N, int64_t K) {
    __shared__ float sx[kTile][kTile + 1];
    __shared__ float sw[kTile][kTile + 1];
    const int tx = threadIdx.x & 15;
    const int ty = threadIdx.x >> 4;
    const int64_t m = (int64_t)blockIdx.y * kTile + ty;
    const int64_t n = (int64_t)blockIdx.x * kTile + tx;

    float acc = 0.0f;
    for (int64_t k0 = 0; k0 < K; k0 += kTile) {
        sx[ty][tx] = (m < M && (k0 + tx) < K) ? x[m * K + (k0 + tx)] : 0.0f;
        const int64_t wn = (int64_t)blockIdx.x * kTile + ty;
        sw[ty][tx] = (wn < N && (k0 + tx) < K) ? w[wn * K + (k0 + tx)] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < kTile; ++kk) {
            acc += sx[ty][kk] * sw[tx][kk];
        }
        __syncthreads();
    }
    if (m < M && n < N) {
        y[m * N + n] = acc + (bias ? bias[n] : 0.0f);
    }
}

__global__ void __launch_bounds__(kThreads)
flow_layernorm_mod_f32_kernel(const float *__restrict__ x, const float *__restrict__ g,
                              const float *__restrict__ beta, const float *__restrict__ shift,
                              const float *__restrict__ scale, float *__restrict__ out,
                              int64_t T, int64_t d, float eps) {
    const int64_t row = (int64_t)blockIdx.x;
    const int64_t b = row / T;
    const float *xr = x + row * d;
    float *orow = out + row * d;

    __shared__ float swarp[2][kThreads / 32];
    __shared__ float s_mean, s_inv;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nwarp = kThreads / 32;

    float sum = 0.0f;
    for (int64_t k = threadIdx.x; k < d; k += kThreads) sum += xr[k];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    if (lane == 0) swarp[0][wid] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.0f;
        for (int i = 0; i < nwarp; ++i) m += swarp[0][i];
        s_mean = m / (float)d;
    }
    __syncthreads();
    const float mean = s_mean;

    float sq = 0.0f;
    for (int64_t k = threadIdx.x; k < d; k += kThreads) {
        const float c = xr[k] - mean;
        sq += c * c;
    }
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor(sq, o, 32);
    if (lane == 0) swarp[1][wid] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float q = 0.0f;
        for (int i = 0; i < nwarp; ++i) q += swarp[1][i];
        s_inv = rsqrtf(q / (float)d + eps);
    }
    __syncthreads();
    const float inv = s_inv;

    for (int64_t k = threadIdx.x; k < d; k += kThreads) {
        float v = (xr[k] - mean) * inv;
        if (g) v *= g[k];
        if (beta) v += beta[k];
        if (scale) v = v * (1.0f + scale[b * d + k]) + shift[b * d + k];
        orow[k] = v;
    }
}

__global__ void flow_gated_add_kernel(float *__restrict__ x, const float *__restrict__ y,
                                      const float *__restrict__ gate, int64_t T, int64_t d, int64_t total) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t c = idx % d;
    const int64_t b = idx / (T * d);
    const float g = gate ? gate[b * d + c] : 1.0f;
    x[idx] += g * y[idx];
}

__global__ void flow_act_kernel(float *__restrict__ x, int64_t n, int mode) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float v = x[idx];
    if (mode == 0) {
        x[idx] = v / (1.0f + expf(-v));
    } else if (mode == 1) {
        x[idx] = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    } else if (mode == 2) {
        // Mish: x * tanh(softplus(x))
        const float sp = (v > 20.0f) ? v : log1pf(expf(v));
        x[idx] = v * tanhf(sp);
    } else if (mode == 3) {
        if (v < 0.0f) x[idx] = 0.01f * v;
    }
}

__global__ void flow_causal_conv1d_btc_kernel(const float *__restrict__ x, const float *__restrict__ cache_in,
                                              const float *__restrict__ w, const float *__restrict__ bias,
                                              float *__restrict__ out, int64_t B, int64_t T, int64_t t_out,
                                              int64_t c_in, int64_t c_out, int64_t k, int64_t pad_left) {
    const int64_t co = (int64_t)blockIdx.x * 16 + (threadIdx.x & 15);
    const int64_t bt = (int64_t)blockIdx.y * 16 + (threadIdx.x >> 4);
    if (co >= c_out || bt >= B * t_out) return;
    const int64_t b = bt / t_out;
    const int64_t to = bt - b * t_out;

    float acc = bias ? bias[co] : 0.0f;
    const float *w_co = w + co * (c_in * k);
    for (int64_t ki = 0; ki < k; ++ki) {
        const int64_t pos = to + ki;  // index into [cache_in (pad_left), x (T)]
        const float *src = nullptr;
        if (pos < pad_left) {
            if (cache_in) src = cache_in + (b * pad_left + pos) * c_in;
        } else {
            const int64_t xi = pos - pad_left;
            if (xi < T) src = x + (b * T + xi) * c_in;
        }
        if (src) {
            for (int64_t ci = 0; ci < c_in; ++ci) {
                acc += src[ci] * w_co[ci * k + ki];
            }
        }
    }
    out[bt * c_out + co] = acc;
}

__global__ void flow_save_conv_cache_kernel(const float *__restrict__ x, const float *__restrict__ cache_in,
                                            float *__restrict__ cache_out, int64_t B, int64_t T,
                                            int64_t pad_left, int64_t cache_out_len, int64_t c_in) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = B * cache_out_len * c_in;
    if (idx >= total) return;
    const int64_t c = idx % c_in;
    const int64_t rem = idx / c_in;
    const int64_t t = rem % cache_out_len;
    const int64_t b = rem / cache_out_len;
    // Last cache_out_len positions of [cache_in (pad_left), x (T)]
    const int64_t cat_len = pad_left + T;
    const int64_t pos = cat_len - cache_out_len + t;
    float v = 0.0f;
    if (pos >= 0 && pos < pad_left) {
        v = cache_in ? cache_in[(b * pad_left + pos) * c_in + c] : 0.0f;
    } else if (pos >= pad_left && (pos - pad_left) < T) {
        v = x[(b * T + (pos - pad_left)) * c_in + c];
    }
    cache_out[idx] = v;
}

__global__ void flow_kv_append_kernel(const float *__restrict__ k, const float *__restrict__ v,
                                      float *__restrict__ k_cache, float *__restrict__ v_cache,
                                      int64_t t_new, int64_t past_len, int64_t d) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= t_new * d) return;
    const int64_t r = idx / d;
    const int64_t c = idx - r * d;
    k_cache[(past_len + r) * d + c] = k[idx];
    v_cache[(past_len + r) * d + c] = v[idx];
}

// ESPnet rel_pos attention (B=1, 1 Wave32 per (query_row, head), online softmax, zero LDS):
// Notice: rel_shift maps (query_idx=r_in_chunk, key_idx=c_in_0..total_kv) to
// pos_idx in p[0 .. 2*total_kv - 1] = (total_kv - 1) + (r_global - c) ?
// Let's verify exact ESPnet rel_shift for chunked attention:
// In RelPositionMultiHeadedAttention:
//   pos_emb has size 2 * total_kv - 1, where index (total_kv - 1) is rel=0,
//   index (total_kv - 1 - delta) is +delta (key to left), index (total_kv - 1 + delta) is -delta.
//   matrix_bd[r, c] after rel_shift(x) with time1 = t_new, L = 2*total_kv - 1:
//   Look at rel_shift: zero_pad at col 0 -> shape (t_new, L+1) -> view (L+1, t_new) -> drop row 0 -> view (t_new, L) -> take [:, :total_kv]
//   Element (r, c) of output came from linear index (r * L + c) in the shifted buffer,
//   which is linear index (r * L + c + t_new) in the padded (t_new, L+1) buffer!
//   Wait: in padded (t_new, L+1): row_p = (r*L + c + t_new) / (L+1), col_p = (r*L + c + t_new) % (L+1).
//   Let us evaluate directly: row_p = r, col_p = c + t_new - r! (Wait: let's check r=0, c=0: (0 + t_new) = t_new -> row 0, col t_new -> p_idx = t_new - 1!
//   Wait: if t_new = total_kv (first chunk), r=0, c=0 -> p_idx = total_kv - 1 (rel=0)! r=0, c=1 -> p_idx = total_kv (rel=-1)! r=1, c=0 -> p_idx = total_kv - 2 (rel=+1)!
//   And for chunk 2 (t_new < total_kv): col_p = c + t_new - r, so p_idx = col_p - 1 = c - r + t_new - 1!
//   Wait: let's verify! In general, for row r in [0, t_new) and col c in [0, total_kv):
//   linear_in_shifted = r * L + c; linear_in_padded = r * L + c + t_new;
//   Since L = 2 * total_kv - 1 and c < total_kv and t_new <= total_kv:
//   r * L + c + t_new = r * (L + 1) + (c + t_new - r).
//   Since 0 <= r < t_new and c >= 0, we have 1 <= c + t_new - r <= total_kv - 1 + t_new <= L!
//   So row_p == r and col_p == c + t_new - r ALWAYS! And since col 0 was zero_pad, p_idx = col_p - 1 = (t_new - 1) + c - r!
//   Wait: when t_new == total_kv, p_idx = (total_kv - 1) + c - r.
//   When t_new < total_kv, p_idx = (t_new - 1) + c - r (exact algebraic identity of ESPnet's rel_shift!!).
__global__ void flow_relpos_attn_kernel(const float *__restrict__ q, const float *__restrict__ k_cache,
                                        const float *__restrict__ v_cache, const float *__restrict__ p,
                                        const float *__restrict__ bias_u, const float *__restrict__ bias_v,
                                        float *__restrict__ out, int64_t t_new, int64_t total_kv,
                                        int64_t heads, int64_t hd, float scale) {
    const int64_t r = (int64_t)blockIdx.x;
    const int64_t h = (int64_t)blockIdx.y;
    const int lane = (int)threadIdx.x;
    const int64_t d = heads * hd;
    const int64_t h_off = h * hd;

    float qu[4] = {0, 0, 0, 0}, qv[4] = {0, 0, 0, 0}, ov[4] = {0, 0, 0, 0};
    int e = 0;
    for (int64_t i = lane; i < hd; i += 32) {
        const float qval = q[r * d + h_off + i];
        qu[e] = qval + bias_u[h_off + i];
        qv[e] = qval + bias_v[h_off + i];
        ++e;
    }

    float m = -1e30f, l = 0.0f;
    for (int64_t c = 0; c < total_kv; ++c) {
        const int64_t p_idx = (t_new - 1) + c - r;
        const float *k_row = k_cache + c * d + h_off;
        const float *p_row = p + p_idx * d + h_off;
        float dot = 0.0f;
        e = 0;
        for (int64_t i = lane; i < hd; i += 32) {
            dot += qu[e] * k_row[i] + qv[e] * p_row[i];
            ++e;
        }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
        const float s = dot * scale;
        const float m_new = (s > m) ? s : m;
        const float alpha = expf(m - m_new);
        const float beta = expf(s - m_new);
        const float *v_row = v_cache + c * d + h_off;
        e = 0;
        for (int64_t i = lane; i < hd; i += 32) {
            ov[e] = ov[e] * alpha + beta * v_row[i];
            ++e;
        }
        l = l * alpha + beta;
        m = m_new;
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float *o_row = out + r * d + h_off;
    e = 0;
    for (int64_t i = lane; i < hd; i += 32) o_row[i] = ov[e++] * inv_l;
}

// DiT QK-Norm + KV append: 1 Wave32 per (b * t_new, head)
__global__ void flow_dit_qknorm_kv_store_kernel(const float *__restrict__ k, const float *__restrict__ v,
                                                const float *__restrict__ kn_g, const float *__restrict__ kn_b,
                                                float *__restrict__ k_cache, float *__restrict__ v_cache,
                                                int64_t t_new, int64_t past_len, int64_t max_kv,
                                                int64_t heads, int64_t hd) {
    const int64_t bt = (int64_t)blockIdx.x;
    const int64_t h = (int64_t)blockIdx.y;
    const int lane = (int)threadIdx.x;
    const int64_t b = bt / t_new;
    const int64_t r = bt - b * t_new;
    const int64_t d = heads * hd;
    const int64_t h_off = h * hd;

    const float *k_row = k + bt * d + h_off;
    float kv[4] = {0, 0, 0, 0};
    float sum = 0.0f;
    int e = 0;
    for (int64_t i = lane; i < hd; i += 32) { kv[e] = k_row[i]; sum += kv[e]; ++e; }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
    const float mean = sum / (float)hd;
    float sq = 0.0f;
    e = 0;
    for (int64_t i = lane; i < hd; i += 32) { float c = kv[e++] - mean; sq += c * c; }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
    const float inv = rsqrtf(sq / (float)hd + 1e-5f);

    float *kc_row = k_cache + (b * max_kv + past_len + r) * d + h_off;
    float *vc_row = v_cache + (b * max_kv + past_len + r) * d + h_off;
    const float *v_row = v + bt * d + h_off;
    e = 0;
    for (int64_t i = lane; i < hd; i += 32) {
        kc_row[i] = (kv[e++] - mean) * inv * kn_g[i] + kn_b[i];
        vc_row[i] = v_row[i];
    }
}

constexpr int kDitAttnWaves = 8;
constexpr int kDitAttnTileK = 32;

__global__ void __launch_bounds__(256)
flow_dit_attn_kernel(const float *__restrict__ q, const float *__restrict__ qn_g,
                     const float *__restrict__ qn_b, const float *__restrict__ k_cache,
                     const float *__restrict__ v_cache, float *__restrict__ out,
                     int64_t t_new, int64_t total_kv, int64_t max_kv,
                     int64_t heads, int64_t hd, float scale) {
    __shared__ float sk[kDitAttnTileK][64];
    __shared__ float sv[kDitAttnTileK][64];

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int64_t b = (int64_t)blockIdx.z;
    const int64_t h = (int64_t)blockIdx.y;
    const int64_t r = (int64_t)blockIdx.x * kDitAttnWaves + wid;
    const int64_t d = heads * hd;
    const int64_t h_off = h * hd;
    const bool active = (r < t_new);

    float q0 = 0.0f, q1 = 0.0f, o0 = 0.0f, o1 = 0.0f;
    if (active) {
        const float *q_row = q + (b * t_new + r) * d + h_off;
        q0 = q_row[lane];
        q1 = q_row[lane + 32];
        float sum = q0 + q1;
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
        const float mean = sum * (1.0f / 64.0f);
        float c0 = q0 - mean, c1 = q1 - mean;
        float sq = c0 * c0 + c1 * c1;
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
        const float inv = rsqrtf(sq * (1.0f / 64.0f) + 1e-5f);
        q0 = c0 * inv * qn_g[lane] + qn_b[lane];
        q1 = c1 * inv * qn_g[lane + 32] + qn_b[lane + 32];
    }

    float m = -1e30f, l = 0.0f;
    const float *kc_b = k_cache + b * max_kv * d + h_off;
    const float *vc_b = v_cache + b * max_kv * d + h_off;

    for (int64_t k0 = 0; k0 < total_kv; k0 += kDitAttnTileK) {
        const int kn = (int)min<int64_t>(kDitAttnTileK, total_kv - k0);
        // Cooperative load of [kn, 64] K and V into LDS (256 threads -> 8 floats each)
        for (int idx = tid; idx < kn * 64; idx += 256) {
            const int tk = idx >> 6;
            const int j = idx & 63;
            sk[tk][j] = kc_b[(k0 + tk) * d + j];
            sv[tk][j] = vc_b[(k0 + tk) * d + j];
        }
        __syncthreads();

        if (active) {
            for (int tk = 0; tk < kn; ++tk) {
                float dot = q0 * sk[tk][lane] + q1 * sk[tk][lane + 32];
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
                const float s = dot * scale;
                const float m_new = (s > m) ? s : m;
                const float alpha = expf(m - m_new);
                const float beta = expf(s - m_new);
                o0 = o0 * alpha + beta * sv[tk][lane];
                o1 = o1 * alpha + beta * sv[tk][lane + 32];
                l = l * alpha + beta;
                m = m_new;
            }
        }
        __syncthreads();
    }

    if (active) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float *o_row = out + (b * t_new + r) * d + h_off;
        o_row[lane] = o0 * inv_l;
        o_row[lane + 32] = o1 * inv_l;
    }
}

__global__ void flow_pack_dit_cfg_kernel(const float *__restrict__ x, const float *__restrict__ mu,
                                         const float *__restrict__ spk, const float *__restrict__ cond,
                                         float *__restrict__ out_cfg, int64_t T) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = 2 * T * 320;
    if (idx >= total) return;
    const int64_t c = idx % 320;
    const int64_t rem = idx / 320;
    const int64_t t = rem % T;
    const int64_t b = rem / T;
    float v = 0.0f;
    if (c < 80) {
        v = x[t * 80 + c];
    } else if (b == 0) {
        if (c < 160) v = mu[t * 80 + (c - 80)];
        else if (c < 240) v = spk[c - 160];
        else v = cond ? cond[t * 80 + (c - 240)] : 0.0f;
    }
    out_cfg[idx] = v;
}

__global__ void flow_euler_cfg_step_kernel(float *__restrict__ x, const float *__restrict__ dphi_cfg,
                                           int64_t n, float dt, float cfg_rate) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float d0 = dphi_cfg[idx];
    const float d1 = dphi_cfg[n + idx];
    x[idx] += dt * ((1.0f + cfg_rate) * d0 - cfg_rate * d1);
}

__global__ void flow_embed_lookup_kernel(const int32_t *__restrict__ ids, const float *__restrict__ table,
                                         float *__restrict__ out, int64_t T, int64_t d) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * d) return;
    const int64_t t = idx / d;
    const int64_t c = idx - t * d;
    out[idx] = table[(int64_t)ids[t] * d + c];
}

__global__ void flow_upsample_btc_kernel(const float *__restrict__ in, float *__restrict__ out,
                                         int64_t T, int64_t d, int64_t scale) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * scale * d) return;
    const int64_t c = idx % d;
    const int64_t to = idx / d;
    out[idx] = in[(to / scale) * d + c];
}

__global__ void flow_scale_kernel(float *__restrict__ x, int64_t n, float s) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) x[idx] *= s;
}

}  // namespace

void flow_linear_bias_f32(const float *x, const float *w, const float *bias, float *y,
                          int64_t M, int64_t N, int64_t K, hipStream_t stream) {
    const dim3 grid((unsigned)((N + kTile - 1) / kTile), (unsigned)((M + kTile - 1) / kTile));
    flow_linear_bias_f32_kernel<<<grid, dim3(256), 0, stream>>>(x, w, bias, y, M, N, K);
    FAF_HIP_CHECK_LAUNCH("flow_linear_bias_f32", " M=", M);
}

void flow_layernorm_mod_f32(const float *x, const float *g, const float *beta,
                            const float *shift, const float *scale, float *out,
                            int64_t B, int64_t T, int64_t d, float eps, hipStream_t stream) {
    flow_layernorm_mod_f32_kernel<<<dim3((unsigned)(B * T)), dim3(kThreads), 0, stream>>>(
        x, g, beta, shift, scale, out, T, d, eps);
    FAF_HIP_CHECK_LAUNCH("flow_layernorm_mod_f32", " B*T=", B * T);
}

void flow_gated_add_f32(float *x, const float *y, const float *gate, int64_t B, int64_t T, int64_t d,
                        hipStream_t stream) {
    const int64_t total = B * T * d;
    flow_gated_add_kernel<<<grid_for(total), kThreads, 0, stream>>>(x, y, gate, T, d, total);
    FAF_HIP_CHECK_LAUNCH("flow_gated_add_f32", " total=", total);
}

void flow_act_f32(float *x, int64_t n, int mode, hipStream_t stream) {
    flow_act_kernel<<<grid_for(n), kThreads, 0, stream>>>(x, n, mode);
    FAF_HIP_CHECK_LAUNCH("flow_act_f32", " n=", n);
}

void flow_causal_conv1d_btc_f32(const float *x, const float *cache_in, float *cache_out,
                                const float *w, const float *bias, float *out,
                                int64_t B, int64_t T, int64_t c_in, int64_t c_out, int64_t k,
                                int64_t pad_left, int64_t cache_out_len, hipStream_t stream) {
    const int64_t t_out = T + pad_left - k + 1;
    FAF_CHECK(t_out >= 1, "flow_causal_conv1d_btc_f32: bad t_out");
    const dim3 grid((unsigned)((c_out + 15) / 16), (unsigned)((B * t_out + 15) / 16));
    flow_causal_conv1d_btc_kernel<<<grid, dim3(256), 0, stream>>>(
        x, cache_in, w, bias, out, B, T, t_out, c_in, c_out, k, pad_left);
    if (cache_out && cache_out_len > 0) {
        const int64_t total = B * cache_out_len * c_in;
        flow_save_conv_cache_kernel<<<grid_for(total), kThreads, 0, stream>>>(
            x, cache_in, cache_out, B, T, pad_left, cache_out_len, c_in);
    }
    FAF_HIP_CHECK_LAUNCH("flow_causal_conv1d_btc_f32", " t_out=", t_out);
}

void flow_relpos_attn_f32(const float *q, const float *k, const float *v, const float *p,
                          const float *bias_u, const float *bias_v,
                          float *k_cache, float *v_cache, float *out,
                          int64_t t_new, int64_t past_len, int64_t heads, int64_t hd, hipStream_t stream) {
    const int64_t d = heads * hd;
    const int64_t total_kv = past_len + t_new;
    const float scale = (float)(1.0 / std::sqrt((double)hd));
    flow_kv_append_kernel<<<grid_for(t_new * d), kThreads, 0, stream>>>(k, v, k_cache, v_cache, t_new, past_len, d);
    flow_relpos_attn_kernel<<<dim3((unsigned)t_new, (unsigned)heads), dim3(32), 0, stream>>>(
        q, k_cache, v_cache, p, bias_u, bias_v, out, t_new, total_kv, heads, hd, scale);
    FAF_HIP_CHECK_LAUNCH("flow_relpos_attn_f32", " total_kv=", total_kv);
}

void flow_dit_attn_f32(const float *q, const float *k, const float *v,
                       const float *qn_g, const float *qn_b, const float *kn_g, const float *kn_b,
                       float *k_cache, float *v_cache, float *out,
                       int64_t B, int64_t t_new, int64_t past_len, int64_t heads, int64_t hd, hipStream_t stream) {
    const int64_t max_kv = 2048;
    const int64_t total_kv = past_len + t_new;
    const float scale = (float)(1.0 / std::sqrt((double)hd));
    const dim3 grid_kv((unsigned)(B * t_new), (unsigned)heads);
    flow_dit_qknorm_kv_store_kernel<<<grid_kv, dim3(32), 0, stream>>>(
        k, v, kn_g, kn_b, k_cache, v_cache, t_new, past_len, max_kv, heads, hd);
    const dim3 grid_a((unsigned)((t_new + kDitAttnWaves - 1) / kDitAttnWaves), (unsigned)heads, (unsigned)B);
    flow_dit_attn_kernel<<<grid_a, dim3(256), 0, stream>>>(
        q, qn_g, qn_b, k_cache, v_cache, out, t_new, total_kv, max_kv, heads, hd, scale);
    FAF_HIP_CHECK_LAUNCH("flow_dit_attn_f32", " total_kv=", total_kv);
}

void flow_pack_dit_cfg_f32(const float *x, const float *mu, const float *spk, const float *cond,
                           float *out_cfg, int64_t T, hipStream_t stream) {
    const int64_t total = 2 * T * 320;
    flow_pack_dit_cfg_kernel<<<grid_for(total), kThreads, 0, stream>>>(x, mu, spk, cond, out_cfg, T);
    FAF_HIP_CHECK_LAUNCH("flow_pack_dit_cfg_f32", " T=", T);
}

void flow_euler_cfg_step_f32(float *x, const float *dphi_cfg, int64_t T, int64_t C,
                             float dt, float cfg_rate, hipStream_t stream) {
    const int64_t n = T * C;
    flow_euler_cfg_step_kernel<<<grid_for(n), kThreads, 0, stream>>>(x, dphi_cfg, n, dt, cfg_rate);
    FAF_HIP_CHECK_LAUNCH("flow_euler_cfg_step_f32", " n=", n);
}

void flow_embed_lookup_f32(const int32_t *ids, const float *table, float *out, int64_t T, int64_t d,
                           hipStream_t stream) {
    flow_embed_lookup_kernel<<<grid_for(T * d), kThreads, 0, stream>>>(ids, table, out, T, d);
    FAF_HIP_CHECK_LAUNCH("flow_embed_lookup_f32", " T=", T);
}

void flow_upsample_btc_f32(const float *in, float *out, int64_t T, int64_t d, int64_t scale, hipStream_t stream) {
    flow_upsample_btc_kernel<<<grid_for(T * scale * d), kThreads, 0, stream>>>(in, out, T, d, scale);
    FAF_HIP_CHECK_LAUNCH("flow_upsample_btc_f32", " T=", T);
}

void flow_scale_f32(float *x, int64_t n, float s, hipStream_t stream) {
    flow_scale_kernel<<<grid_for(n), kThreads, 0, stream>>>(x, n, s);
    FAF_HIP_CHECK_LAUNCH("flow_scale_f32", " n=", n);
}



__device__ inline uint16_t dev_f32_to_bf16(float v) {
    uint32_t u = __float_as_uint(v);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
__device__ inline float dev_bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

__global__ void flow_f32_to_bf16_kernel(const float *__restrict__ in, uint16_t *__restrict__ out, int64_t n) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = dev_f32_to_bf16(in[idx]);
}

__global__ void flow_bf16_to_f32_kernel(const uint16_t *__restrict__ in, float *__restrict__ out, int64_t n) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = dev_bf16_to_f32(in[idx]);
}

__global__ void flow_conv1d_im2col_bf16_kernel(const float *__restrict__ x, const float *__restrict__ cache_in,
                                               uint16_t *__restrict__ col_out, int64_t B, int64_t T,
                                               int64_t t_out, int64_t c_in, int64_t k, int64_t pad_left) {
    const int64_t k_dim = c_in * k;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * t_out * k_dim) return;
    const int64_t col = idx % k_dim;
    const int64_t bt = idx / k_dim;
    const int64_t b = bt / t_out;
    const int64_t to = bt - b * t_out;
    const int64_t ci = col / k;
    const int64_t ki = col - ci * k;
    const int64_t pos = to + ki;
    float v = 0.0f;
    if (pos < pad_left) {
        if (cache_in) v = cache_in[(b * pad_left + pos) * c_in + ci];
    } else {
        const int64_t xi = pos - pad_left;
        if (xi < T) v = x[(b * T + xi) * c_in + ci];
    }
    col_out[idx] = dev_f32_to_bf16(v);
}

void flow_f32_to_bf16(const float *in, uint16_t *out, int64_t n, hipStream_t stream) {
    flow_f32_to_bf16_kernel<<<grid_for(n), kThreads, 0, stream>>>(in, out, n);
    FAF_HIP_CHECK_LAUNCH("flow_f32_to_bf16", " n=", n);
}

void flow_bf16_to_f32(const uint16_t *in, float *out, int64_t n, hipStream_t stream) {
    flow_bf16_to_f32_kernel<<<grid_for(n), kThreads, 0, stream>>>(in, out, n);
    FAF_HIP_CHECK_LAUNCH("flow_bf16_to_f32", " n=", n);
}

void flow_conv1d_im2col_bf16(const float *x, const float *cache_in, float *cache_out, uint16_t *col_out,
                             int64_t B, int64_t T, int64_t c_in, int64_t k,
                             int64_t pad_left, int64_t cache_out_len, hipStream_t stream) {
    const int64_t t_out = T + pad_left - k + 1;
    const int64_t total = B * t_out * c_in * k;
    flow_conv1d_im2col_bf16_kernel<<<grid_for(total), kThreads, 0, stream>>>(
        x, cache_in, col_out, B, T, t_out, c_in, k, pad_left);
    if (cache_out && cache_out_len > 0) {
        const int64_t ctot = B * cache_out_len * c_in;
        flow_save_conv_cache_kernel<<<grid_for(ctot), kThreads, 0, stream>>>(
            x, cache_in, cache_out, B, T, pad_left, cache_out_len, c_in);
    }
    FAF_HIP_CHECK_LAUNCH("flow_conv1d_im2col_bf16", " t_out=", t_out);
}


__global__ void flow_espnet_pos_emb_kernel(int64_t size, float *__restrict__ out) {
    const int64_t L = 2 * size - 1;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L * 256) return;
    const int64_t row = idx / 256;
    const int64_t j = idx - row * 256;
    const float pos = (row < size) ? (float)(size - 1 - row) : (float)(-(row - size + 1));
    const float div_term = expf((float)(2 * j) * (-9.210340371976184f / 512.0f));
    const float ang = pos * div_term;
    out[row * 512 + 2 * j] = sinf(ang);
    out[row * 512 + 2 * j + 1] = cosf(ang);
}

__global__ void flow_timestep_emb_kernel(float t_scaled, float *__restrict__ out) {
    const int j = (int)threadIdx.x;
    if (j >= 128) return;
    const float freq = expf(-9.210340371976184f * (float)j / 128.0f);
    const float ang = t_scaled * freq;
    const float c = cosf(ang), s = sinf(ang);
    out[j] = c;
    out[128 + j] = s;
    out[256 + j] = c;
    out[256 + 128 + j] = s;
}

void flow_espnet_pos_emb_f32(int64_t size, float *out, hipStream_t stream) {
    const int64_t total = (2 * size - 1) * 256;
    flow_espnet_pos_emb_kernel<<<grid_for(total), kThreads, 0, stream>>>(size, out);
    FAF_HIP_CHECK_LAUNCH("flow_espnet_pos_emb_f32", " size=", size);
}

void flow_timestep_emb_f32(float t_val, float *out, hipStream_t stream) {
    flow_timestep_emb_kernel<<<dim3(1), dim3(128), 0, stream>>>(t_val * 1000.0f, out);
    FAF_HIP_CHECK_LAUNCH("flow_timestep_emb_f32", " t=", t_val);
}


__global__ void flow_transpose_tc_to_ct_kernel(const float *__restrict__ in_tc, float *__restrict__ out_ct,
                                               int64_t T, int64_t C) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * C) return;
    const int64_t t = idx / C;
    const int64_t c = idx % C;
    out_ct[c * T + t] = in_tc[idx];
}

void flow_transpose_tc_to_ct_f32(const float *in_tc, float *out_ct, int64_t T, int64_t C, hipStream_t stream) {
    const int64_t n = T * C;
    flow_transpose_tc_to_ct_kernel<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(in_tc, out_ct, T, C);
    FAF_HIP_CHECK_LAUNCH("flow_transpose_tc_to_ct_f32", " T=", T);
}

}  // namespace faf::kernels
