// GPU unit tests for FITQ 2.0 native gfx1151 kernels (linear_fitq2 decode + WMMA fused, moe_fitq2 solo/dedup/grouped).
// Verifies all 9 3.15bpw code_ids (dense: 8, 1035, 1046, 10345, 10355; MoE: 4, 2030, 10235, 10325)
// against double-precision CPU reference (cos >= 0.99999) plus mixed-rate MoE routing.

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/fitq2_swar.h"
#include "kernels/linear_fitq2.hpp"
#include "kernels/linear_ht4.hpp"
#include "kernels/moe_fitq2.hpp"
#include "kernels/moe_grouped.hpp"
#include "kernels/linear_q4.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/fitq2_device.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace faf;
using namespace faf::kernels;

namespace {

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)((u >> 16) | ((u & 0x007fffffu) ? 0x0040u : 0u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

inline float clamped_relu2_cpu(float x, float cs) {
    if (x <= 0.0f) return 0.0f;
    float c = cs * std::tanh(x / cs);
    float r = std::max(0.0f, c);
    return r * r;
}

void fwht128_cpu_f64(double *v) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                double a = v[i + j];
                double b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const double s = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) v[i] *= s;
}

void cpu_fitq2_part_f64(const float *x_m, int64_t M, int64_t K, int64_t N_p, int32_t code_id, uint32_t words_u32,
                        float centre, float unit, const uint32_t *q_u32, const float *su_p, const float *sv_p,
                        const float *srow_p, float *y_out, int64_t y_ld, int64_t row_off) {
    const int64_t n_tiles = N_p / 16;
    const int64_t k_tiles = K / 16;

    std::vector<double> w_mat((size_t)(N_p * K), 0.0);
    std::array<uint8_t, 256> u8_tile{};
    for (int64_t nt = 0; nt < n_tiles; ++nt) {
        for (int64_t kt = 0; kt < k_tiles; ++kt) {
            const uint32_t *tw = q_u32 + (nt * k_tiles + kt) * words_u32;
            fitq2::decode_tile_u8(code_id, tw, u8_tile.data());
            for (int r = 0; r < 16; ++r) {
                for (int c = 0; c < 16; ++c) {
                    w_mat[(size_t)((nt * 16 + r) * K + (kt * 16 + c))] =
                        static_cast<double>(u8_tile[(size_t)(r * 16 + c)]) - static_cast<double>(centre);
                }
            }
        }
    }

    std::vector<double> x_rot((size_t)K), y_rot((size_t)N_p);
    std::array<double, 128> blk{};
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t k = 0; k < K; k += 128) {
            for (int j = 0; j < 128; ++j) blk[j] = (double)x_m[m * K + k + j] * (double)su_p[k + j];
            fwht128_cpu_f64(blk.data());
            for (int j = 0; j < 128; ++j) x_rot[k + j] = blk[j];
        }
        for (int64_t n = 0; n < N_p; ++n) {
            double dot = 0.0;
            const double *wr = w_mat.data() + (size_t)n * K;
            for (int64_t k = 0; k < K; ++k) dot += wr[k] * x_rot[(size_t)k];
            y_rot[(size_t)n] = dot * ((double)unit * (double)srow_p[n]);
        }
        for (int64_t n = 0; n < N_p; n += 128) {
            for (int j = 0; j < 128; ++j) blk[j] = y_rot[(size_t)(n + j)];
            fwht128_cpu_f64(blk.data());
            for (int j = 0; j < 128; ++j) {
                y_out[m * y_ld + row_off + n + j] = static_cast<float>(blk[j] * (double)sv_p[n + j]);
            }
        }
    }
}

struct CosStats {
    double cos = 0.0;
    double rel_l2 = 0.0;
    double max_abs = 0.0;
};

CosStats compute_cos(const float *ref, const float *got, size_t n) {
    double dot = 0.0, nr = 0.0, ng = 0.0, diff2 = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double a = ref[i], b = got[i];
        if (!std::isfinite(b)) return {-1.0, 1e9, 1e9};
        dot += a * b;
        nr += a * a;
        ng += b * b;
        double d = std::abs(a - b);
        diff2 += d * d;
        max_abs = std::max(max_abs, d);
    }
    double denom = std::sqrt(nr) * std::sqrt(ng);
    return {denom > 0.0 ? dot / denom : (nr == 0.0 && ng == 0.0 ? 1.0 : 0.0),
            nr > 0.0 ? std::sqrt(diff2 / nr) : std::sqrt(diff2),
            max_abs};
}

CosStats compare_bf16(const std::vector<float> &ref, const std::vector<uint16_t> &got_bf16) {
    std::vector<float> got_f(got_bf16.size());
    for (size_t i = 0; i < got_bf16.size(); ++i) got_f[i] = bf16_to_f32(got_bf16[i]);
    return compute_cos(ref.data(), got_f.data(), ref.size());
}

void build_random_fitq2_parts(std::mt19937 &rng, const std::vector<int32_t> &part_cids,
                              const std::vector<int64_t> &part_rows, int64_t K, int32_t experts,
                              std::vector<uint8_t> &q_out, std::vector<float> &su_out,
                              std::vector<float> &sv_out, std::vector<float> &srow_out,
                              std::vector<Fitq2PartDesc> &parts_out) {
    std::uniform_int_distribution<int> u_sign(0, 1);
    std::uniform_real_distribution<float> u_srow(0.004f, 0.015f);
    std::uniform_int_distribution<uint32_t> u_word(0, 0xFFFFFFFFu);

    int64_t N_total = 0;
    for (auto r : part_rows) N_total += r;
    const int32_t n_parts = static_cast<int32_t>(part_cids.size());

    su_out.resize((size_t)n_parts * K);
    sv_out.resize((size_t)N_total);
    srow_out.resize((size_t)N_total);
    for (auto &v : su_out) v = u_sign(rng) ? 1.0f : -1.0f;
    for (auto &v : sv_out) v = u_sign(rng) ? 1.0f : -1.0f;
    for (int64_t i = 0; i < N_total; ++i) srow_out[i] = (u_sign(rng) ? 1.0f : -1.0f) * u_srow(rng);

    parts_out.resize((size_t)n_parts);
    size_t q_bytes = 0;
    const int64_t k_tiles = K / 16;
    for (int32_t p = 0; p < n_parts; ++p) {
        int idx = fitq2::code_index_from_id(part_cids[p]);
        FAF_CHECK(idx >= 0, "Unknown code_id=", part_cids[p]);
        const auto &cm = fitq2::kCodeTable[idx];
        Fitq2PartDesc d;
        d.q_off = q_bytes;
        d.row_off = static_cast<uint32_t>(p == 0 ? 0 : parts_out[p - 1].row_off + parts_out[p - 1].rows);
        d.rows = static_cast<uint32_t>(part_rows[p]);
        d.code_id = cm.code_id;
        d.words_u32 = static_cast<uint32_t>(cm.words_u32);
        d.centre = 0.5f * static_cast<float>(cm.centre_x2);
        d.unit = fitq2::bits_to_f32(cm.unit_bits);
        parts_out[p] = d;
        const size_t pb = (size_t)(d.rows / 16) * (size_t)k_tiles * (size_t)d.words_u32 * 4u;
        q_bytes += (pb + 15u) & ~size_t(15);
    }
    q_out.assign(q_bytes, 0);
    for (int32_t p = 0; p < n_parts; ++p) {
        const auto &d = parts_out[p];
        const size_t n_u32 = (size_t)(d.rows / 16) * (size_t)k_tiles * (size_t)d.words_u32;
        auto *wp = reinterpret_cast<uint32_t *>(q_out.data() + d.q_off);
        for (size_t i = 0; i < n_u32; ++i) wp[i] = u_word(rng);
    }
    (void)experts;
}

void test_dense_all_codes(hipStream_t stream, Ht4Scratch &sc) {
    const std::array<int32_t, 9> kCids = {
        fitq2::CODE_PLAIN8, fitq2::CODE_FQ5, fitq2::CODE_FQ6, fitq2::CODE_FQ4P5, fitq2::CODE_FQ5P5,
        fitq2::CODE_FQ4, fitq2::CODE_FQ3, fitq2::CODE_FQ3P5, fitq2::CODE_FQ2P5,
    };
    const int64_t N = 256, K = 512;
    const std::array<int64_t, 7> kMs = {1, 4, 8, 9, 16, 32, 64};

    std::mt19937 rng(62101);
    std::uniform_real_distribution<float> u_x(-0.12f, 0.12f);

    for (int32_t cid : kCids) {
        std::vector<uint8_t> q_h;
        std::vector<float> su_h, sv_h, srow_h;
        std::vector<Fitq2PartDesc> parts_h;
        build_random_fitq2_parts(rng, {cid}, {N}, K, 0, q_h, su_h, sv_h, srow_h, parts_h);

        DeviceBuffer<uint8_t> q_d(q_h.size(), "q_d");
        DeviceBuffer<float> su_d(su_h.size(), "su_d"), sv_d(sv_h.size(), "sv_d"), srow_d(srow_h.size(), "srow_d");
        DeviceBuffer<Fitq2PartDesc> parts_d(parts_h.size(), "parts_d");
        FAF_HIP_CHECK(hipMemcpy(q_d.get(), q_h.data(), q_h.size(), hipMemcpyHostToDevice), "q h2d");
        FAF_HIP_CHECK(hipMemcpy(su_d.get(), su_h.data(), su_h.size() * 4, hipMemcpyHostToDevice), "su h2d");
        FAF_HIP_CHECK(hipMemcpy(sv_d.get(), sv_h.data(), sv_h.size() * 4, hipMemcpyHostToDevice), "sv h2d");
        FAF_HIP_CHECK(hipMemcpy(srow_d.get(), srow_h.data(), srow_h.size() * 4, hipMemcpyHostToDevice), "srow h2d");
        FAF_HIP_CHECK(hipMemcpy(parts_d.get(), parts_h.data(), parts_h.size() * sizeof(Fitq2PartDesc), hipMemcpyHostToDevice), "parts h2d");

        Fitq2DeviceView w{};
        w.q = q_d.get(); w.su = su_d.get(); w.sv = sv_d.get(); w.srow = srow_d.get(); w.parts = parts_d.get();
        w.N = N; w.K = K; w.n_parts = 1; w.experts = 0; w.host_parts[0] = parts_h[0];

        for (int64_t M : kMs) {
            std::vector<uint16_t> x_bf16((size_t)(M * K));
            std::vector<float> x_f((size_t)(M * K)), y_ref((size_t)(M * N), 0.0f);
            for (int64_t i = 0; i < M * K; ++i) {
                x_bf16[i] = f32_to_bf16(u_x(rng));
                x_f[i] = bf16_to_f32(x_bf16[i]);
            }
            cpu_fitq2_part_f64(x_f.data(), M, K, N, cid, parts_h[0].words_u32, parts_h[0].centre, parts_h[0].unit,
                               reinterpret_cast<const uint32_t *>(q_h.data()), su_h.data(), sv_h.data(),
                               srow_h.data(), y_ref.data(), N, 0);

            DeviceBuffer<uint16_t> x_d(x_bf16.size(), "x_d"), y_d(M * N, "y_d");
            FAF_HIP_CHECK(hipMemcpy(x_d.get(), x_bf16.data(), x_bf16.size() * 2, hipMemcpyHostToDevice), "x h2d");

            // Test decode (M <= 16)
            if (M <= 16) {
                linear_fitq2_decode(x_d.get(), w, y_d.get(), sc, M, Act::BF16, Act::BF16, stream);
                FAF_HIP_CHECK(hipStreamSynchronize(stream), "dec sync");
                std::vector<uint16_t> got(M * N);
                FAF_HIP_CHECK(hipMemcpy(got.data(), y_d.get(), got.size() * 2, hipMemcpyDeviceToHost), "dec d2h");
                auto st = compare_bf16(y_ref, got);
                std::printf("  dense[cid=%5d decode M=%2lld]: cos=%.7f rel=%.5f max=%.5f\n", cid, (long long)M, st.cos, st.rel_l2, st.max_abs);
                FAF_CHECK(st.cos >= 0.99999, "dense decode failed cid=", cid, " M=", M, " cos=", st.cos);
            }
            // Test WMMA
            linear_fitq2_wmma(x_d.get(), w, y_d.get(), sc, M, Act::BF16, Act::BF16, stream);
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "wmma sync");
            std::vector<uint16_t> got_w(M * N);
            FAF_HIP_CHECK(hipMemcpy(got_w.data(), y_d.get(), got_w.size() * 2, hipMemcpyDeviceToHost), "wmma d2h");
            auto stw = compare_bf16(y_ref, got_w);
            std::printf("  dense[cid=%5d   wmma M=%2lld]: cos=%.7f rel=%.5f max=%.5f\n", cid, (long long)M, stw.cos, stw.rel_l2, stw.max_abs);
            FAF_CHECK(stw.cos >= 0.99999, "dense wmma failed cid=", cid, " M=", M, " cos=", stw.cos);
        }
    }
}

void test_dense_multipart_qkv(hipStream_t stream, Ht4Scratch &sc) {
    // 3-part heterogeneous projection mimicking attn_qkv / gdp_in_proj
    const std::vector<int32_t> cids = {fitq2::CODE_FQ5P5, fitq2::CODE_FQ6, fitq2::CODE_FQ4P5};
    const std::vector<int64_t> rows = {256, 128, 128};
    const int64_t N = 512, K = 512, M = 16;

    std::mt19937 rng(62102);
    std::uniform_real_distribution<float> u_x(-0.12f, 0.12f);
    std::vector<uint8_t> q_h;
    std::vector<float> su_h, sv_h, srow_h;
    std::vector<Fitq2PartDesc> parts_h;
    build_random_fitq2_parts(rng, cids, rows, K, 0, q_h, su_h, sv_h, srow_h, parts_h);

    DeviceBuffer<uint8_t> q_d(q_h.size(), "q_d");
    DeviceBuffer<float> su_d(su_h.size(), "su_d"), sv_d(sv_h.size(), "sv_d"), srow_d(srow_h.size(), "srow_d");
    DeviceBuffer<Fitq2PartDesc> parts_d(parts_h.size(), "parts_d");
    FAF_HIP_CHECK(hipMemcpy(q_d.get(), q_h.data(), q_h.size(), hipMemcpyHostToDevice), "q h2d");
    FAF_HIP_CHECK(hipMemcpy(su_d.get(), su_h.data(), su_h.size() * 4, hipMemcpyHostToDevice), "su h2d");
    FAF_HIP_CHECK(hipMemcpy(sv_d.get(), sv_h.data(), sv_h.size() * 4, hipMemcpyHostToDevice), "sv h2d");
    FAF_HIP_CHECK(hipMemcpy(srow_d.get(), srow_h.data(), srow_h.size() * 4, hipMemcpyHostToDevice), "srow h2d");
    FAF_HIP_CHECK(hipMemcpy(parts_d.get(), parts_h.data(), parts_h.size() * sizeof(Fitq2PartDesc), hipMemcpyHostToDevice), "parts h2d");

    Fitq2DeviceView w{};
    w.q = q_d.get(); w.su = su_d.get(); w.sv = sv_d.get(); w.srow = srow_d.get(); w.parts = parts_d.get();
    w.N = N; w.K = K; w.n_parts = 3; w.experts = 0;
    for (int i = 0; i < 3; ++i) w.host_parts[i] = parts_h[i];

    std::vector<uint16_t> x_bf16((size_t)(M * K));
    std::vector<float> x_f((size_t)(M * K)), y_ref((size_t)(M * N), 0.0f);
    for (int64_t i = 0; i < M * K; ++i) {
        x_bf16[i] = f32_to_bf16(u_x(rng));
        x_f[i] = bf16_to_f32(x_bf16[i]);
    }
    for (int p = 0; p < 3; ++p) {
        const auto &d = parts_h[p];
        cpu_fitq2_part_f64(x_f.data(), M, K, d.rows, d.code_id, d.words_u32, d.centre, d.unit,
                           reinterpret_cast<const uint32_t *>(q_h.data() + d.q_off),
                           su_h.data() + p * K, sv_h.data() + d.row_off, srow_h.data() + d.row_off,
                           y_ref.data(), N, d.row_off);
    }

    DeviceBuffer<uint16_t> x_d(x_bf16.size(), "x_d"), y_d(M * N, "y_d");
    FAF_HIP_CHECK(hipMemcpy(x_d.get(), x_bf16.data(), x_bf16.size() * 2, hipMemcpyHostToDevice), "x h2d");
    linear_fitq2(x_d.get(), w, y_d.get(), sc, M, Act::BF16, Act::BF16, stream);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "mp sync");
    std::vector<uint16_t> got(M * N);
    FAF_HIP_CHECK(hipMemcpy(got.data(), y_d.get(), got.size() * 2, hipMemcpyDeviceToHost), "mp d2h");
    auto st = compare_bf16(y_ref, got);
    std::printf("  dense[3-part mixed M=%lld]: cos=%.7f rel=%.5f\n", (long long)M, st.cos, st.rel_l2);
    FAF_CHECK(st.cos >= 0.99999, "3-part mixed failed cos=", st.cos);
}

void test_moe_mixed_rates(hipStream_t stream, Ht4Scratch &sc) {
    const int64_t E = 16, A = 4, K_lat = 256, I = 256;
    const float clamp_scale = 8.0f, norm_eps = 1e-6f;
    const std::array<int32_t, 4> kMoeCids = {fitq2::CODE_FQ4, fitq2::CODE_FQ3, fitq2::CODE_FQ3P5, fitq2::CODE_FQ2P5};

    std::mt19937 rng(62103);
    std::uniform_real_distribution<float> u_x(-0.10f, 0.10f);
    std::vector<int32_t> e_cids((size_t)E);
    std::vector<int64_t> w1_rows((size_t)E, I), w2_rows((size_t)E, K_lat);
    for (int64_t e = 0; e < E; ++e) e_cids[(size_t)e] = kMoeCids[(size_t)(e % 4)];

    std::vector<uint8_t> q1_h, q2_h;
    std::vector<float> su1_h, sv1_h, srow1_h, su2_h, sv2_h, srow2_h;
    std::vector<Fitq2PartDesc> p1_h, p2_h;
    build_random_fitq2_parts(rng, e_cids, w1_rows, K_lat, (int32_t)E, q1_h, su1_h, sv1_h, srow1_h, p1_h);
    build_random_fitq2_parts(rng, e_cids, w2_rows, I, (int32_t)E, q2_h, su2_h, sv2_h, srow2_h, p2_h);

    std::vector<float> norm_w_h((size_t)K_lat);
    for (auto &v : norm_w_h) v = 0.8f + 0.4f * std::abs(u_x(rng)) * 10.0f;

    DeviceBuffer<uint8_t> q1_d(q1_h.size(), "q1"), q2_d(q2_h.size(), "q2");
    DeviceBuffer<float> su1_d(su1_h.size(), "su1"), sv1_d(sv1_h.size(), "sv1"), srow1_d(srow1_h.size(), "srow1");
    DeviceBuffer<float> su2_d(su2_h.size(), "su2"), sv2_d(sv2_h.size(), "sv2"), srow2_d(srow2_h.size(), "srow2");
    DeviceBuffer<Fitq2PartDesc> p1_d(p1_h.size(), "p1"), p2_d(p2_h.size(), "p2");
    DeviceBuffer<float> nw_d(norm_w_h.size(), "nw");
    DeviceBuffer<uint32_t> err_d(4, "err");

    FAF_HIP_CHECK(hipMemcpy(q1_d.get(), q1_h.data(), q1_h.size(), hipMemcpyHostToDevice), "q1");
    FAF_HIP_CHECK(hipMemcpy(q2_d.get(), q2_h.data(), q2_h.size(), hipMemcpyHostToDevice), "q2");
    FAF_HIP_CHECK(hipMemcpy(su1_d.get(), su1_h.data(), su1_h.size() * 4, hipMemcpyHostToDevice), "su1");
    FAF_HIP_CHECK(hipMemcpy(sv1_d.get(), sv1_h.data(), sv1_h.size() * 4, hipMemcpyHostToDevice), "sv1");
    FAF_HIP_CHECK(hipMemcpy(srow1_d.get(), srow1_h.data(), srow1_h.size() * 4, hipMemcpyHostToDevice), "srow1");
    FAF_HIP_CHECK(hipMemcpy(su2_d.get(), su2_h.data(), su2_h.size() * 4, hipMemcpyHostToDevice), "su2");
    FAF_HIP_CHECK(hipMemcpy(sv2_d.get(), sv2_h.data(), sv2_h.size() * 4, hipMemcpyHostToDevice), "sv2");
    FAF_HIP_CHECK(hipMemcpy(srow2_d.get(), srow2_h.data(), srow2_h.size() * 4, hipMemcpyHostToDevice), "srow2");
    FAF_HIP_CHECK(hipMemcpy(p1_d.get(), p1_h.data(), p1_h.size() * sizeof(Fitq2PartDesc), hipMemcpyHostToDevice), "p1");
    FAF_HIP_CHECK(hipMemcpy(p2_d.get(), p2_h.data(), p2_h.size() * sizeof(Fitq2PartDesc), hipMemcpyHostToDevice), "p2");
    FAF_HIP_CHECK(hipMemcpy(nw_d.get(), norm_w_h.data(), norm_w_h.size() * 4, hipMemcpyHostToDevice), "nw");

    auto is_fast4 = [](const std::vector<Fitq2PartDesc> &ps) {
        for (const auto &d : ps) {
            if (!(d.code_id == 10325 || d.code_id == 2030 || d.code_id == 10235 || d.code_id == 4)) return false;
        }
        return !ps.empty();
    };
    Fitq2DeviceView w1{q1_d.get(), su1_d.get(), sv1_d.get(), srow1_d.get(), p1_d.get(), E * I, K_lat, (int32_t)E, (int32_t)E, {}, is_fast4(p1_h)};
    Fitq2DeviceView w2{q2_d.get(), su2_d.get(), sv2_d.get(), srow2_d.get(), p2_d.get(), E * K_lat, I, (int32_t)E, (int32_t)E, {}, is_fast4(p2_h)};

    const std::array<int64_t, 5> kMs = {1, 4, 17, 32, 64};
    for (int64_t M : kMs) {
        std::vector<uint16_t> x_bf16((size_t)(M * K_lat));
        std::vector<float> x_f((size_t)(M * K_lat)), coef_h((size_t)(M * A));
        std::vector<int32_t> ids_h((size_t)(M * A));
        for (int64_t i = 0; i < M * K_lat; ++i) {
            x_bf16[i] = f32_to_bf16(u_x(rng));
            x_f[i] = bf16_to_f32(x_bf16[i]);
        }
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t a = 0; a < A; ++a) {
                ids_h[m * A + a] = static_cast<int32_t>((m * 5 + a * 3) % E);
                coef_h[m * A + a] = 0.15f + 0.15f * static_cast<float>(a);
            }
        }

        // Exact CPU reference for M*A slots: w1 -> bf16(clamped_relu2) -> w2 -> weighted sum -> rmsnorm
        std::vector<float> slot_h((size_t)(M * A * I), 0.0f), slot_y((size_t)(M * A * K_lat), 0.0f);
        for (int64_t s = 0; s < M * A; ++s) {
            int64_t m = s / A;
            int32_t eid = ids_h[s];
            const auto &d1 = p1_h[eid];
            cpu_fitq2_part_f64(x_f.data() + m * K_lat, 1, K_lat, I, d1.code_id, d1.words_u32, d1.centre, d1.unit,
                               reinterpret_cast<const uint32_t *>(q1_h.data() + d1.q_off),
                               su1_h.data() + eid * K_lat, sv1_h.data() + d1.row_off, srow1_h.data() + d1.row_off,
                               slot_h.data() + s * I, I, 0);
            for (int64_t i = 0; i < I; ++i) {
                float v = bf16_to_f32(f32_to_bf16(slot_h[s * I + i]));
                v = clamped_relu2_cpu(v, clamp_scale);
                slot_h[s * I + i] = bf16_to_f32(f32_to_bf16(v));
            }
            const auto &d2 = p2_h[eid];
            cpu_fitq2_part_f64(slot_h.data() + s * I, 1, I, K_lat, d2.code_id, d2.words_u32, d2.centre, d2.unit,
                               reinterpret_cast<const uint32_t *>(q2_h.data() + d2.q_off),
                               su2_h.data() + eid * I, sv2_h.data() + d2.row_off, srow2_h.data() + d2.row_off,
                               slot_y.data() + s * K_lat, K_lat, 0);
        }
        std::vector<float> y_ref((size_t)(M * K_lat), 0.0f);
        for (int64_t m = 0; m < M; ++m) {
            double ss = 0.0;
            for (int64_t n = 0; n < K_lat; ++n) {
                double acc = 0.0;
                for (int64_t a = 0; a < A; ++a) acc += (double)coef_h[m * A + a] * (double)slot_y[(m * A + a) * K_lat + n];
                float vb = bf16_to_f32(f32_to_bf16((float)acc));
                y_ref[m * K_lat + n] = vb;
                ss += (double)vb * (double)vb;
            }
            double inv = 1.0 / std::sqrt(ss / (double)K_lat + (double)norm_eps);
            for (int64_t n = 0; n < K_lat; ++n) y_ref[m * K_lat + n] = static_cast<float>(y_ref[m * K_lat + n] * inv * norm_w_h[n]);
        }

        DeviceBuffer<uint16_t> x_d(x_bf16.size(), "x_d"), h_d(M * A * I, "h_d"), y_d(M * K_lat, "y_d");
        DeviceBuffer<int32_t> ids_d(ids_h.size(), "ids_d");
        DeviceBuffer<float> coef_d(coef_h.size(), "coef_d"), partial_d(M * A * K_lat, "partial_d");
        size_t ws_bytes = std::max(moe_route_workspace_bytes(M, A, E), moe_dedup_small_bytes(std::min<int64_t>(M, 32), A));
        DeviceBuffer<uint8_t> ws_d(std::max<size_t>(64, ws_bytes), "ws_d");

        FAF_HIP_CHECK(hipMemcpy(x_d.get(), x_bf16.data(), x_bf16.size() * 2, hipMemcpyHostToDevice), "x h2d");
        FAF_HIP_CHECK(hipMemcpy(ids_d.get(), ids_h.data(), ids_h.size() * 4, hipMemcpyHostToDevice), "ids h2d");
        FAF_HIP_CHECK(hipMemcpy(coef_d.get(), coef_h.data(), coef_h.size() * 4, hipMemcpyHostToDevice), "coef h2d");
        FAF_HIP_CHECK(hipMemsetAsync(err_d.get(), 0, 16, stream), "err zero");

        if (M == 1) {
            linear_fitq2_experts_gather_clamped_relu2(x_d.get(), w1, E, ids_d.get(), M, A, h_d.get(), sc,
                                                     clamp_scale, Act::BF16, err_d.get(), stream);
            linear_fitq2_experts_combine(h_d.get(), w2, E, ids_d.get(), coef_d.get(), M, A, y_d.get(), sc, Act::BF16,
                                         partial_d.get(), err_d.get(), stream, nw_d.get(), norm_eps);
        } else if (M < 17) {
            moe_dedup_small(ids_d.get(), M, A, E, ws_d.get(), ws_bytes, err_d.get(), stream);
            linear_fitq2_experts_gather_clamped_relu2_dedup(x_d.get(), w1, E, ids_d.get(), ws_d.get(), ws_bytes, M, A,
                                                           h_d.get(), sc, clamp_scale, Act::BF16, err_d.get(), stream);
            linear_fitq2_experts_combine_dedup(h_d.get(), w2, E, ids_d.get(), coef_d.get(), ws_d.get(), ws_bytes,
                                               partial_d.get(), M, A, y_d.get(), sc, Act::BF16, err_d.get(), stream,
                                               nw_d.get(), norm_eps);
        } else {
            moe_group_routes(ids_d.get(), M, A, E, ws_d.get(), ws_bytes, err_d.get(), stream);
            linear_fitq2_experts_gather_clamped_relu2_grouped(x_d.get(), w1, E, ids_d.get(), ws_d.get(), ws_bytes, M, A,
                                                             h_d.get(), sc, clamp_scale, Act::BF16, err_d.get(), stream);
            linear_fitq2_experts_combine_grouped(h_d.get(), w2, E, ids_d.get(), coef_d.get(), ws_d.get(), ws_bytes,
                                                 partial_d.get(), M, A, y_d.get(), sc, Act::BF16, err_d.get(), stream,
                                                 nw_d.get(), norm_eps);
        }
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "moe sync");
        std::array<uint32_t, 4> err_h{};
        FAF_HIP_CHECK(hipMemcpy(err_h.data(), err_d.get(), 16, hipMemcpyDeviceToHost), "err d2h");
        FAF_CHECK(err_h[0] == 0, "moe err flag=", err_h[0], " val=", err_h[1], " slot=", err_h[2]);

        std::vector<uint16_t> got(M * K_lat);
        FAF_HIP_CHECK(hipMemcpy(got.data(), y_d.get(), got.size() * 2, hipMemcpyDeviceToHost), "y d2h");
        auto st = compare_bf16(y_ref, got);
        const char *mode = (M == 1) ? "solo" : (M < 17 ? "dedup" : "grouped");
        std::printf("  moe[mixed-rate %-7s M=%2lld]: cos=%.7f rel=%.5f max=%.5f\n", mode, (long long)M, st.cos, st.rel_l2, st.max_abs);
        FAF_CHECK(st.cos >= 0.99999, "moe ", mode, " failed M=", M, " cos=", st.cos);
    }
}


void test_zero_ulp_bit_identity(hipStream_t stream, Ht4Scratch &sc) {
    // 1. Dense FITQ2 M=1 vs M=2..16 exact bitwise equality (0 ULP BF16)
    {
        constexpr int64_t N = 512, K = 768;
        std::mt19937 rng(62101);
        std::vector<uint8_t> q_h;
        std::vector<float> su_h, sv_h, sr_h;
        std::vector<Fitq2PartDesc> parts;
        build_random_fitq2_parts(rng, {fitq2::CODE_FQ3P5}, {N}, K, 0, q_h, su_h, sv_h, sr_h, parts);
        DeviceBuffer<uint8_t> q_d(q_h.size(), "zu_q");
        DeviceBuffer<float> su_d(su_h.size(), "zu_su"), sv_d(sv_h.size(), "zu_sv"), sr_d(sr_h.size(), "zu_sr");
        FAF_HIP_CHECK(hipMemcpy(q_d.get(), q_h.data(), q_h.size(), hipMemcpyHostToDevice), "zu q");
        FAF_HIP_CHECK(hipMemcpy(su_d.get(), su_h.data(), su_h.size() * 4, hipMemcpyHostToDevice), "zu su");
        FAF_HIP_CHECK(hipMemcpy(sv_d.get(), sv_h.data(), sv_h.size() * 4, hipMemcpyHostToDevice), "zu sv");
        FAF_HIP_CHECK(hipMemcpy(sr_d.get(), sr_h.data(), sr_h.size() * 4, hipMemcpyHostToDevice), "zu sr");
        Fitq2DeviceView w{q_d.get(), su_d.get(), sv_d.get(), sr_d.get(), nullptr, N, K, 1, 0, {parts[0]}};

        constexpr int64_t maxM = 16;
        std::mt19937 xrng(9991);
        std::uniform_real_distribution<float> ux(-0.7f, 0.7f);
        std::vector<uint16_t> x_all((size_t)(maxM * K));
        for (auto &v : x_all) v = f32_to_bf16(ux(xrng));
        DeviceBuffer<uint16_t> x_d(x_all.size(), "zu_x"), y_ref((size_t)N, "zu_yref"), y_bat((size_t)(maxM * N), "zu_ybat");
        FAF_HIP_CHECK(hipMemcpy(x_d.get(), x_all.data(), x_all.size() * 2, hipMemcpyHostToDevice), "zu x");

        std::vector<std::vector<uint16_t>> ref_rows((size_t)maxM, std::vector<uint16_t>((size_t)N));
        for (int64_t r = 0; r < maxM; ++r) {
            linear_fitq2(x_d.get() + r * K, w, y_ref.get(), sc, 1, Act::BF16, Act::BF16, stream);
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "zu ref sync");
            FAF_HIP_CHECK(hipMemcpy(ref_rows[(size_t)r].data(), y_ref.get(), (size_t)N * 2, hipMemcpyDeviceToHost), "zu ref d2h");
        }
        for (int64_t M : {2, 3, 4, 5, 7, 8, 9, 12, 16}) {
            linear_fitq2(x_d.get(), w, y_bat.get(), sc, M, Act::BF16, Act::BF16, stream);
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "zu bat sync");
            std::vector<uint16_t> got((size_t)(M * N));
            FAF_HIP_CHECK(hipMemcpy(got.data(), y_bat.get(), got.size() * 2, hipMemcpyDeviceToHost), "zu bat d2h");
            for (int64_t r = 0; r < M; ++r) {
                if (std::memcmp(ref_rows[(size_t)r].data(), got.data() + r * N, (size_t)N * 2) != 0) {
                    FAF_FAIL("dense 0-ULP mismatch at M=", M, " row=", r);
                }
            }
        }
        std::printf("  dense 0-ULP bit-identity M=1 vs {2,3,4,5,7,8,9,12,16}: PASS\n");
    }

    // 2. MoE FITQ2 solo (M=1) vs dedup (M=2..8) exact bitwise equality (0 ULP), including duplicates >4
    {
        constexpr int64_t E = 16, A = 4, K_lat = 256, I = 512;
        std::mt19937 rng(62102);
        const std::array<int32_t, 4> base_codes = {fitq2::CODE_FQ4, fitq2::CODE_FQ3P5, fitq2::CODE_FQ3, fitq2::CODE_FQ2P5};
        std::vector<int32_t> ecodes((size_t)E);
        std::vector<int64_t> erows1((size_t)E, I), erows2((size_t)E, K_lat);
        for (int64_t e = 0; e < E; ++e) ecodes[(size_t)e] = base_codes[(size_t)e % base_codes.size()];

        std::vector<uint8_t> q1_h, q2_h;
        std::vector<float> su1_h, sv1_h, sr1_h, su2_h, sv2_h, sr2_h;
        std::vector<Fitq2PartDesc> p1_h, p2_h;
        build_random_fitq2_parts(rng, ecodes, erows1, K_lat, (int32_t)E, q1_h, su1_h, sv1_h, sr1_h, p1_h);
        build_random_fitq2_parts(rng, ecodes, erows2, I, (int32_t)E, q2_h, su2_h, sv2_h, sr2_h, p2_h);

        DeviceBuffer<uint8_t> q1_d(q1_h.size(), "zm_q1"), q2_d(q2_h.size(), "zm_q2");
        FAF_HIP_CHECK(hipMemcpy(q1_d.get(), q1_h.data(), q1_h.size(), hipMemcpyHostToDevice), "zmq1");
        FAF_HIP_CHECK(hipMemcpy(q2_d.get(), q2_h.data(), q2_h.size(), hipMemcpyHostToDevice), "zmq2");
        DeviceBuffer<float> su1_d(su1_h.size(), "zmsu1"), sv1_d(sv1_h.size(), "zmsv1"), sr1_d(sr1_h.size(), "zmsr1");
        DeviceBuffer<float> su2_d(su2_h.size(), "zmsu2"), sv2_d(sv2_h.size(), "zmsv2"), sr2_d(sr2_h.size(), "zmsr2");
        FAF_HIP_CHECK(hipMemcpy(su1_d.get(), su1_h.data(), su1_h.size() * 4, hipMemcpyHostToDevice), "zmsu1");
        FAF_HIP_CHECK(hipMemcpy(sv1_d.get(), sv1_h.data(), sv1_h.size() * 4, hipMemcpyHostToDevice), "zmsv1");
        FAF_HIP_CHECK(hipMemcpy(sr1_d.get(), sr1_h.data(), sr1_h.size() * 4, hipMemcpyHostToDevice), "zmsr1");
        FAF_HIP_CHECK(hipMemcpy(su2_d.get(), su2_h.data(), su2_h.size() * 4, hipMemcpyHostToDevice), "zmsu2");
        FAF_HIP_CHECK(hipMemcpy(sv2_d.get(), sv2_h.data(), sv2_h.size() * 4, hipMemcpyHostToDevice), "zmsv2");
        FAF_HIP_CHECK(hipMemcpy(sr2_d.get(), sr2_h.data(), sr2_h.size() * 4, hipMemcpyHostToDevice), "zmsr2");
        DeviceBuffer<Fitq2PartDesc> p1_d(E, "zmp1"), p2_d(E, "zmp2");
        FAF_HIP_CHECK(hipMemcpy(p1_d.get(), p1_h.data(), (size_t)E * sizeof(Fitq2PartDesc), hipMemcpyHostToDevice), "zmp1");
        FAF_HIP_CHECK(hipMemcpy(p2_d.get(), p2_h.data(), (size_t)E * sizeof(Fitq2PartDesc), hipMemcpyHostToDevice), "zmp2");
        DeviceBuffer<uint32_t> err_d(4, "zm_err");
        std::vector<float> nw_h((size_t)K_lat, 1.0f);
        DeviceBuffer<float> nw_d((size_t)K_lat, "zm_nw");
        FAF_HIP_CHECK(hipMemcpy(nw_d.get(), nw_h.data(), nw_h.size() * 4, hipMemcpyHostToDevice), "zmnw");
        Fitq2DeviceView w1{q1_d.get(), su1_d.get(), sv1_d.get(), sr1_d.get(), p1_d.get(), E * I, K_lat, (int32_t)E, (int32_t)E, {}};
        Fitq2DeviceView w2{q2_d.get(), su2_d.get(), sv2_d.get(), sr2_d.get(), p2_d.get(), E * K_lat, I, (int32_t)E, (int32_t)E, {}};

        constexpr int64_t M = 8;
        std::uniform_real_distribution<float> ux(-0.6f, 0.6f);
        std::vector<uint16_t> x_h((size_t)(M * K_lat));
        for (auto &v : x_h) v = f32_to_bf16(ux(rng));
        std::vector<int32_t> ids_h((size_t)(M * A));
        std::vector<float> coef_h((size_t)(M * A), 0.25f);
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t a = 0; a < A; ++a) ids_h[m * A + a] = static_cast<int32_t>((m / 2 + a * 3) % 6);
        }
        DeviceBuffer<uint16_t> x_d(x_h.size(), "zmx"), h_ref((size_t)(A * I), "zmhr"), y_ref((size_t)K_lat, "zmyr");
        DeviceBuffer<int32_t> ids_d(ids_h.size(), "zmids");
        DeviceBuffer<float> coef_d(coef_h.size(), "zmcoef"), p_ref((size_t)(A * K_lat), "zmpr");
        FAF_HIP_CHECK(hipMemcpy(x_d.get(), x_h.data(), x_h.size() * 2, hipMemcpyHostToDevice), "zmx");
        FAF_HIP_CHECK(hipMemcpy(ids_d.get(), ids_h.data(), ids_h.size() * 4, hipMemcpyHostToDevice), "zmids");
        FAF_HIP_CHECK(hipMemcpy(coef_d.get(), coef_h.data(), coef_h.size() * 4, hipMemcpyHostToDevice), "zmcoef");

        std::vector<std::vector<uint16_t>> ref_y((size_t)M, std::vector<uint16_t>((size_t)K_lat));
        for (int64_t m = 0; m < M; ++m) {
            FAF_HIP_CHECK(hipMemsetAsync(err_d.get(), 0, 16, stream), "errz");
            linear_fitq2_experts_gather_clamped_relu2(x_d.get() + m * K_lat, w1, E, ids_d.get() + m * A, 1, A,
                                                     h_ref.get(), sc, 16.0f, Act::BF16, err_d.get(), stream);
            linear_fitq2_experts_combine(h_ref.get(), w2, E, ids_d.get() + m * A, coef_d.get() + m * A, 1, A,
                                         y_ref.get(), sc, Act::BF16, p_ref.get(), err_d.get(), stream, nw_d.get(), 1e-6f);
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "zm ref sync");
            FAF_HIP_CHECK(hipMemcpy(ref_y[(size_t)m].data(), y_ref.get(), (size_t)K_lat * 2, hipMemcpyDeviceToHost), "zm ref");
        }
        for (int64_t Md : {2, 3, 4, 5, 8}) {
            size_t ws_b = moe_dedup_small_bytes(Md, A);
            DeviceBuffer<uint8_t> ws_d(ws_b, "zmws");
            DeviceBuffer<uint16_t> h_ded((size_t)(Md * A * I), "zmhd"), y_ded((size_t)(Md * K_lat), "zmyd");
            DeviceBuffer<float> p_ded((size_t)(Md * A * K_lat), "zmpd");
            FAF_HIP_CHECK(hipMemsetAsync(err_d.get(), 0, 16, stream), "errz2");
            moe_dedup_small(ids_d.get(), Md, A, E, ws_d.get(), ws_b, err_d.get(), stream);
            linear_fitq2_experts_gather_clamped_relu2_dedup(x_d.get(), w1, E, ids_d.get(), ws_d.get(), ws_b, Md, A,
                                                           h_ded.get(), sc, 16.0f, Act::BF16, err_d.get(), stream);
            linear_fitq2_experts_combine_dedup(h_ded.get(), w2, E, ids_d.get(), coef_d.get(), ws_d.get(), ws_b,
                                               p_ded.get(), Md, A, y_ded.get(), sc, Act::BF16, err_d.get(), stream,
                                               nw_d.get(), 1e-6f);
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "zm ded sync");
            std::vector<uint16_t> got((size_t)(Md * K_lat));
            FAF_HIP_CHECK(hipMemcpy(got.data(), y_ded.get(), got.size() * 2, hipMemcpyDeviceToHost), "zm ded d2h");
            for (int64_t m = 0; m < Md; ++m) {
                if (std::memcmp(ref_y[(size_t)m].data(), got.data() + m * K_lat, (size_t)K_lat * 2) != 0) {
                    FAF_FAIL("moe dedup 0-ULP mismatch at M=", Md, " token=", m);
                }
            }
        }
        std::printf("  moe solo vs dedup 0-ULP bit-identity M=1 vs {2,3,4,5,8}: PASS\n");
        // Fast4=true vs Fast4=false exact 0-ULP check on Fast4-eligible view (skipping non-Fast4 experts)
        w1.fast_moe_codes = true;
        w2.fast_moe_codes = true;
        // Re-check all M=1..4 tokens whose experts are in {fq2p5, fq3, fq3p5, fq4}
        {
            DeviceBuffer<uint16_t> x1_d(K_lat, "zf1x"), h1_d((size_t)(A * I), "zf1h"), y1_d(K_lat, "zf1y"), y0_d(K_lat, "zf0y");
            DeviceBuffer<int32_t> id1_d(A, "zf1i");
            DeviceBuffer<float> c1_d(A, "zf1c"), p1f_d((size_t)(A * K_lat), "zf1p");
            std::vector<int32_t> idf(A);
            std::vector<float> cf(A, 0.25f);
            for (int64_t a = 0; a < A; ++a) idf[a] = static_cast<int32_t>(a % 4);
            // ensure codes of experts 0..3 in test_zero_ulp_bit_identity are Fast4
            bool ok4 = true;
            for (int64_t a = 0; a < A; ++a) {
                int32_t c1 = p1_h[idf[a]].code_id, c2 = p2_h[idf[a]].code_id;
                ok4 &= (c1 == 10325 || c1 == 2030 || c1 == 10235 || c1 == 4);
                ok4 &= (c2 == 10325 || c2 == 2030 || c2 == 10235 || c2 == 4);
            }
            if (ok4) {
                FAF_HIP_CHECK(hipMemcpy(x1_d.get(), x_h.data(), (size_t)K_lat * 2, hipMemcpyHostToDevice), "zf1x");
                FAF_HIP_CHECK(hipMemcpy(id1_d.get(), idf.data(), (size_t)A * 4, hipMemcpyHostToDevice), "zf1i");
                FAF_HIP_CHECK(hipMemcpy(c1_d.get(), cf.data(), (size_t)A * 4, hipMemcpyHostToDevice), "zf1c");
                w1.fast_moe_codes = false; w2.fast_moe_codes = false;
                linear_fitq2_experts_gather_clamped_relu2(x1_d.get(), w1, E, id1_d.get(), 1, A, h1_d.get(), sc, 16.0f, Act::BF16, err_d.get(), stream);
                linear_fitq2_experts_combine(h1_d.get(), w2, E, id1_d.get(), c1_d.get(), 1, A, y0_d.get(), sc, Act::BF16, p1f_d.get(), err_d.get(), stream, nw_d.get(), 1e-6f);
                w1.fast_moe_codes = true; w2.fast_moe_codes = true;
                linear_fitq2_experts_gather_clamped_relu2(x1_d.get(), w1, E, id1_d.get(), 1, A, h1_d.get(), sc, 16.0f, Act::BF16, err_d.get(), stream);
                linear_fitq2_experts_combine(h1_d.get(), w2, E, id1_d.get(), c1_d.get(), 1, A, y1_d.get(), sc, Act::BF16, p1f_d.get(), err_d.get(), stream, nw_d.get(), 1e-6f);
                FAF_HIP_CHECK(hipStreamSynchronize(stream), "zf sync");
                std::vector<uint16_t> g0(K_lat), g1(K_lat);
                FAF_HIP_CHECK(hipMemcpy(g0.data(), y0_d.get(), (size_t)K_lat * 2, hipMemcpyDeviceToHost), "zf0");
                FAF_HIP_CHECK(hipMemcpy(g1.data(), y1_d.get(), (size_t)K_lat * 2, hipMemcpyDeviceToHost), "zf1");
                FAF_CHECK(std::memcmp(g0.data(), g1.data(), (size_t)K_lat * 2) == 0, "Fast4 vs Fast4=false 0-ULP mismatch");
                std::printf("  moe Fast4=true vs Fast4=false 0-ULP bit-identity: PASS\n");
            }
        }
    }
}
}  // namespace

int main() {
    try {
        hipStream_t stream = nullptr;
        FAF_HIP_CHECK(hipStreamCreate(&stream), "stream create");
        Ht4Scratch sc;
        std::printf("=== test_fitq2_kernels: dense 9 code_ids + 3-part ===\n");
        test_dense_all_codes(stream, sc);
        test_dense_multipart_qkv(stream, sc);
        {
            std::mt19937 rng(20261225u);
            uint32_t tile[64];
            for (auto &w : tile) w = rng();
            for (int ci = 0; ci < 16; ++ci) {
                const int32_t cid = fitq2::kCodeTable[ci].code_id;
                for (int f = 0; f < 16; ++f) {
                    uint32_t r4[4], h0a, h0b, h1a, h1b;
                    fitq2::decode_row_by_id(cid, tile, f, r4);
                    fitq2::decode_half_by_id(cid, tile, f, 0, h0a, h0b);
                    fitq2::decode_half_by_id(cid, tile, f, 1, h1a, h1b);
                    FAF_CHECK(h0a == r4[0] && h0b == r4[1] && h1a == r4[2] && h1b == r4[3],
                              "decode_half mismatch cid=", cid, " f=", f);
                }
            }
            std::printf("  decode_half_by_id 16/16 codes x 16 rows bitwise exact: PASS\n");
        }
        std::printf("=== test_fitq2_kernels: mixed-rate MoE (solo / dedup / grouped) ===\n");
        test_moe_mixed_rates(stream, sc);
        std::printf("=== test_fitq2_kernels: 0-ULP bit-identity ===\n");
        test_zero_ulp_bit_identity(stream, sc);
        FAF_HIP_CHECK(hipStreamDestroy(stream), "stream destroy");
        std::printf("PASS: test_fitq2_kernels (all 9 3.15bpw code_ids + mixed-rate MoE cos >= 0.99999)\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
