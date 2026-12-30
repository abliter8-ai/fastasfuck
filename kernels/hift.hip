#include "kernels/hift.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"

#include <cmath>

namespace faf::kernels {
namespace {

constexpr int kThreads = 256;
inline dim3 grid_for(int64_t n) { return dim3((unsigned)((n + kThreads - 1) / kThreads)); }

// Tiled Conv1d: 1 block handles 16 output channels x 16 output timesteps (256 threads).
__global__ void __launch_bounds__(kThreads)
hift_conv1d_f32_kernel(const float *__restrict__ in, const float *__restrict__ w, const float *__restrict__ bias,
                       float *__restrict__ out, int64_t c_in, int64_t t_in, int64_t c_out, int64_t t_out,
                       int64_t k, int64_t stride, int64_t dilation, int64_t pad_left,
                       int act_mode, int add_to_out) {
    const int64_t to = (int64_t)blockIdx.x * 16 + (threadIdx.x & 15);
    const int64_t co = (int64_t)blockIdx.y * 16 + (threadIdx.x >> 4);
    if (to >= t_out || co >= c_out) return;

    float acc = bias ? bias[co] : 0.0f;
    const float *w_row = w + co * (c_in * k);
    const int64_t t_base = to * stride - pad_left;

    for (int64_t ci = 0; ci < c_in; ++ci) {
        const float *in_c = in + ci * t_in;
        const float *w_ci = w_row + ci * k;
        for (int64_t ki = 0; ki < k; ++ki) {
            const int64_t ti = t_base + ki * dilation;
            if (ti >= 0 && ti < t_in) {
                acc += in_c[ti] * w_ci[ki];
            }
        }
    }

    if (act_mode == 1) {
        acc = (acc > 0.0f) ? acc : (expf(acc) - 1.0f);
    } else if (act_mode == 2) {
        if (acc < 0.0f) acc *= 0.1f;
    } else if (act_mode == 3) {
        if (acc < 0.0f) acc *= 0.01f;
    }

    const int64_t oidx = co * t_out + to;
    if (add_to_out) out[oidx] += acc;
    else out[oidx] = acc;
}

__global__ void hift_upsample_nearest_kernel(const float *__restrict__ in, float *__restrict__ out,
                                             int64_t c, int64_t t_in, int64_t scale) {
    const int64_t t_out = t_in * scale;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= c * t_out) return;
    const int64_t ch = idx / t_out;
    const int64_t to = idx - ch * t_out;
    out[idx] = in[ch * t_in + (to / scale)];
}

__global__ void hift_reflect_pad1_kernel(const float *__restrict__ in, float *__restrict__ out,
                                         int64_t c, int64_t t_in) {
    const int64_t t_out = t_in + 1;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= c * t_out) return;
    const int64_t ch = idx / t_out;
    const int64_t to = idx - ch * t_out;
    const int64_t ti = (to == 0) ? (t_in > 1 ? 1 : 0) : (to - 1);
    out[idx] = in[ch * t_in + ti];
}

__global__ void hift_snake_kernel(const float *__restrict__ in, const float *__restrict__ alpha,
                                  float *__restrict__ out, int64_t c, int64_t t) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= c * t) return;
    const int64_t ch = idx / t;
    const float a = alpha[ch];
    const float x = in[idx];
    const float s = sinf(a * x);
    out[idx] = x + (1.0f / (a + 1e-9f)) * s * s;
}

__global__ void hift_leaky_relu_kernel(float *__restrict__ x, int64_t n, float slope) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    if (x[idx] < 0.0f) x[idx] *= slope;
}

__global__ void hift_axpby_kernel(float *__restrict__ dst, const float *__restrict__ src, int64_t n,
                                  float dst_scale, float src_scale) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] = dst_scale * dst[idx] + (src ? src_scale * src[idx] : 0.0f);
}

__global__ void hift_f0_head_kernel(const float *__restrict__ in, const float *__restrict__ w,
                                    const float *__restrict__ bias, float *__restrict__ out,
                                    int64_t c, int64_t t) {
    const int64_t ti = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (ti >= t) return;
    float acc = bias ? bias[0] : 0.0f;
    for (int64_t ch = 0; ch < c; ++ch) {
        acc += in[ch * t + ti] * w[ch];
    }
    out[ti] = fabsf(acc);
}

__device__ inline float reflect_idx(const float *wav, int64_t pos, int64_t t_wav) {
    // torch.stft center=True reflects around 0 and t_wav-1
    if (pos < 0) pos = -pos;
    if (pos >= t_wav) pos = 2 * (t_wav - 1) - pos;
    if (pos < 0) pos = 0;
    if (pos >= t_wav) pos = t_wav - 1;
    return wav[pos];
}

__global__ void hift_stft16_kernel(const float *__restrict__ wav, float *__restrict__ out,
                                   int64_t t_wav, int64_t t_frames) {
    const int64_t f = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= t_frames) return;
    constexpr int N = 16;
    constexpr int HOP = 4;
    constexpr float kTwoPi = 6.2831853071795864769f;

    float xw[N];
    const int64_t start = f * HOP - (N / 2);
    for (int n = 0; n < N; ++n) {
        const float win = 0.5f * (1.0f - cosf(kTwoPi * (float)n / (float)N));
        xw[n] = reflect_idx(wav, start + n, t_wav) * win;
    }
    for (int k = 0; k < 9; ++k) {
        float re = 0.0f, im = 0.0f;
        for (int n = 0; n < N; ++n) {
            const float ang = kTwoPi * (float)(k * n) / (float)N;
            re += xw[n] * cosf(ang);
            im -= xw[n] * sinf(ang);
        }
        out[k * t_frames + f] = re;
        out[(9 + k) * t_frames + f] = im;
    }
}

__global__ void hift_istft16_kernel(const float *__restrict__ conv_post, float *__restrict__ wav_out,
                                    int64_t t_frames, int64_t t_wav, float audio_limit) {
    // 1 thread per output sample s in [0, t_wav): gather the up to 4 overlapping frames (N=16, HOP=4).
    const int64_t s = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= t_wav) return;
    constexpr int N = 16;
    constexpr int HOP = 4;
    constexpr float kTwoPi = 6.2831853071795864769f;

    // Padded sample index p = s + N/2 (center=True strips N/2 from both ends)
    const int64_t p = s + (N / 2);
    float num = 0.0f, den = 0.0f;
    // Frame f covers padded samples [f*4, f*4 + 15] -> f in [(p-15)/4 .. p/4]
    const int64_t f_min = max<int64_t>(0, (p - (N - 1) + HOP - 1) / HOP);
    const int64_t f_max = min<int64_t>(t_frames - 1, p / HOP);

    for (int64_t f = f_min; f <= f_max; ++f) {
        const int n = (int)(p - f * HOP);
        const float win = 0.5f * (1.0f - cosf(kTwoPi * (float)n / (float)N));
        // Real inverse DFT at sample n from 9 conjugate-symmetric bins (0..8)
        float sum = 0.0f;
        for (int k = 0; k < 9; ++k) {
            float mag = expf(conv_post[k * t_frames + f]);
            if (mag > 100.0f) mag = 100.0f;
            const float ph = sinf(conv_post[(9 + k) * t_frames + f]);
            const float re = mag * cosf(ph);
            const float im = mag * sinf(ph);
            const float ang = kTwoPi * (float)(k * n) / (float)N;
            const float val = re * cosf(ang) - im * sinf(ang);
            const float mult = (k == 0 || k == 8) ? 1.0f : 2.0f;
            sum += mult * val;
        }
        const float sample = sum / (float)N;
        num += sample * win;
        den += win * win;
    }
    float out_v = (den > 1e-11f) ? (num / den) : 0.0f;
    if (out_v > audio_limit) out_v = audio_limit;
    if (out_v < -audio_limit) out_v = -audio_limit;
    wav_out[s] = out_v;
}

}  // namespace

void hift_conv1d_f32(const float *in, const float *weight, const float *bias, float *out,
                     int64_t c_in, int64_t t_in, int64_t c_out, int64_t k, int64_t stride,
                     int64_t dilation, int64_t pad_left, int64_t pad_right,
                     int act_mode, bool add_to_out, hipStream_t stream) {
    const int64_t eff_k = (k - 1) * dilation + 1;
    const int64_t t_out = (t_in + pad_left + pad_right - eff_k) / stride + 1;
    FAF_CHECK(t_out >= 1 && c_in >= 1 && c_out >= 1, "hift_conv1d_f32: bad dims");
    const dim3 grid((unsigned)((t_out + 15) / 16), (unsigned)((c_out + 15) / 16));
    hift_conv1d_f32_kernel<<<grid, dim3(kThreads), 0, stream>>>(
        in, weight, bias, out, c_in, t_in, c_out, t_out, k, stride, dilation, pad_left, act_mode, add_to_out ? 1 : 0);
    FAF_HIP_CHECK_LAUNCH("hift_conv1d_f32", " t_out=", t_out);
}

void hift_upsample_nearest_f32(const float *in, float *out, int64_t c, int64_t t_in, int64_t scale,
                               hipStream_t stream) {
    const int64_t total = c * t_in * scale;
    hift_upsample_nearest_kernel<<<grid_for(total), kThreads, 0, stream>>>(in, out, c, t_in, scale);
    FAF_HIP_CHECK_LAUNCH("hift_upsample_nearest_f32", " total=", total);
}

void hift_reflect_pad1_f32(const float *in, float *out, int64_t c, int64_t t_in, hipStream_t stream) {
    const int64_t total = c * (t_in + 1);
    hift_reflect_pad1_kernel<<<grid_for(total), kThreads, 0, stream>>>(in, out, c, t_in);
    FAF_HIP_CHECK_LAUNCH("hift_reflect_pad1_f32", " total=", total);
}

void hift_snake_f32(const float *in, const float *alpha, float *out, int64_t c, int64_t t, hipStream_t stream) {
    const int64_t total = c * t;
    hift_snake_kernel<<<grid_for(total), kThreads, 0, stream>>>(in, alpha, out, c, t);
    FAF_HIP_CHECK_LAUNCH("hift_snake_f32", " total=", total);
}

void hift_leaky_relu_f32(float *x, int64_t n, float slope, hipStream_t stream) {
    hift_leaky_relu_kernel<<<grid_for(n), kThreads, 0, stream>>>(x, n, slope);
    FAF_HIP_CHECK_LAUNCH("hift_leaky_relu_f32", " n=", n);
}

void hift_axpby_f32(float *dst, const float *src, int64_t n, float dst_scale, float src_scale, hipStream_t stream) {
    hift_axpby_kernel<<<grid_for(n), kThreads, 0, stream>>>(dst, src, n, dst_scale, src_scale);
    FAF_HIP_CHECK_LAUNCH("hift_axpby_f32", " n=", n);
}

void hift_f0_head_f32(const float *in, const float *w, const float *bias, float *out,
                      int64_t c, int64_t t, hipStream_t stream) {
    hift_f0_head_kernel<<<grid_for(t), kThreads, 0, stream>>>(in, w, bias, out, c, t);
    FAF_HIP_CHECK_LAUNCH("hift_f0_head_f32", " t=", t);
}

void hift_stft16_f32(const float *wav, float *stft_out, int64_t t_wav, hipStream_t stream) {
    const int64_t t_frames = t_wav / 4 + 1;
    hift_stft16_kernel<<<grid_for(t_frames), kThreads, 0, stream>>>(wav, stft_out, t_wav, t_frames);
    FAF_HIP_CHECK_LAUNCH("hift_stft16_f32", " t_frames=", t_frames);
}

void hift_istft16_f32(const float *conv_post, float *wav_out, int64_t t_frames, int64_t t_wav,
                      float audio_limit, hipStream_t stream) {
    hift_istft16_kernel<<<grid_for(t_wav), kThreads, 0, stream>>>(conv_post, wav_out, t_frames, t_wav, audio_limit);
    FAF_HIP_CHECK_LAUNCH("hift_istft16_f32", " t_wav=", t_wav);
}


__device__ inline uint16_t hift_f32_to_bf16(float v) {
    uint32_t u = __float_as_uint(v);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
__device__ inline float hift_bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

__global__ void hift_conv1d_im2col_bf16_kernel(const float *__restrict__ in, uint16_t *__restrict__ col_out,
                                               int64_t c_in, int64_t t_in, int64_t t_out, int64_t k,
                                               int64_t dilation, int64_t pad_left) {
    const int64_t k_dim = c_in * k;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= t_out * k_dim) return;
    const int64_t to = idx / k_dim;
    const int64_t col = idx - to * k_dim;
    const int64_t ci = col / k;
    const int64_t ki = col - ci * k;
    const int64_t ti = to - pad_left + ki * dilation;
    const float v = (ti >= 0 && ti < t_in) ? in[ci * t_in + ti] : 0.0f;
    col_out[idx] = hift_f32_to_bf16(v);
}

__global__ void hift_bf16_tc_to_f32_ct_kernel(const uint16_t *__restrict__ in_tc, float *__restrict__ out_ct,
                                              int64_t t_out, int64_t c_out, int add_to_out) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= t_out * c_out) return;
    const int64_t c = idx / t_out;
    const int64_t t = idx - c * t_out;
    const float v = hift_bf16_to_f32(in_tc[t * c_out + c]);
    if (add_to_out) out_ct[idx] += v;
    else out_ct[idx] = v;
}

// Deterministic Causal SineGen2 + SourceModuleHnNSF (24 kHz, 9 harmonics, upsample_scale=480)
__global__ void hift_source_hn_nsf_kernel(const float *__restrict__ f0, const float *__restrict__ l_w,
                                          const float *__restrict__ l_b, float *__restrict__ s_out,
                                          int64_t t_mel) {
    // 1 thread per mel frame computes its 480 samples (using causal prefix phase from f0[0..m])
    const int64_t m = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= t_mel) return;
    constexpr float kSr = 24000.0f;
    constexpr float kAmp = 0.1f;
    constexpr float kTwoPi = 6.2831853071795864769f;

    float phase_base[9];
    for (int h = 0; h < 9; ++h) phase_base[h] = 0.0f;
    for (int64_t i = 0; i <= m; ++i) {
        const float fi = f0[i];
        for (int h = 0; h < 9; ++h) {
            float rad = fmodf(fi * (float)(h + 1) / kSr, 1.0f);
            phase_base[h] += rad;
        }
    }
    const float fm = f0[m];
    const float uv = (fm > 10.0f) ? 1.0f : 0.0f;
    float s_val = l_b[0];
    for (int h = 0; h < 9; ++h) {
        const float sw = (uv > 0.5f) ? (sinf(phase_base[h] * kTwoPi * 480.0f) * kAmp) : 0.0f;
        s_val += sw * l_w[h];
    }
    // Notice: SineGen2 with causal=True uses mode="nearest" for the 480x phase upsample!
    // So all 480 samples in frame m share the exact same voiced sine value (+ tiny deterministic hash noise).
    const int64_t base = m * 480;
    for (int k = 0; k < 480; ++k) {
        // Tiny deterministic noise for unvoiced frames (std = 0.033 / voiced 0.003)
        uint32_t h = (uint32_t)((base + k) * 2654435761u);
        h ^= h >> 16; h *= 2246822519u; h ^= h >> 13;
        const float u = ((float)(h & 0xFFFFu) / 65535.0f) * 2.0f - 1.0f;
        const float n_amp = (uv > 0.5f) ? 0.003f : (kAmp / 3.0f);
        s_out[base + k] = tanhf(s_val + n_amp * u * 0.25f);
    }
}

void hift_conv1d_im2col_bf16(const float *in, uint16_t *col_out,
                             int64_t c_in, int64_t t_in, int64_t k, int64_t dilation,
                             int64_t pad_left, int64_t pad_right, hipStream_t stream) {
    const int64_t eff_k = (k - 1) * dilation + 1;
    const int64_t t_out = t_in + pad_left + pad_right - eff_k + 1;
    const int64_t total = t_out * c_in * k;
    hift_conv1d_im2col_bf16_kernel<<<grid_for(total), kThreads, 0, stream>>>(
        in, col_out, c_in, t_in, t_out, k, dilation, pad_left);
    FAF_HIP_CHECK_LAUNCH("hift_conv1d_im2col_bf16", " t_out=", t_out);
}

void hift_bf16_tc_to_f32_ct(const uint16_t *in_tc, float *out_ct,
                            int64_t t_out, int64_t c_out, bool add_to_out, hipStream_t stream) {
    const int64_t total = t_out * c_out;
    hift_bf16_tc_to_f32_ct_kernel<<<grid_for(total), kThreads, 0, stream>>>(
        in_tc, out_ct, t_out, c_out, add_to_out ? 1 : 0);
    FAF_HIP_CHECK_LAUNCH("hift_bf16_tc_to_f32_ct", " total=", total);
}

void hift_source_hn_nsf_f32(const float *f0, const float *l_w, const float *l_b, float *s_out,
                            int64_t t_mel, hipStream_t stream) {
    hift_source_hn_nsf_kernel<<<grid_for(t_mel), kThreads, 0, stream>>>(f0, l_w, l_b, s_out, t_mel);
    FAF_HIP_CHECK_LAUNCH("hift_source_hn_nsf_f32", " t_mel=", t_mel);
}

}  // namespace faf::kernels
