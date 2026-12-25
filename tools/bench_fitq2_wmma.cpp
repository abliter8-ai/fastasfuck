// Micro-benchmark for gfx1151 FITQ 2.0 Decode vs Fused WMMA crossover (dense & MoE).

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

#include <array>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace faf;
using namespace faf::kernels;

namespace {

template <typename Fn>
double time_us(hipStream_t stream, Fn &&fn, int warmup = 4, int iters = 16) {
    for (int i = 0; i < warmup; ++i) fn();
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "warmup sync");
    hipEvent_t t0, t1;
    FAF_HIP_CHECK(hipEventCreate(&t0), "ev0");
    FAF_HIP_CHECK(hipEventCreate(&t1), "ev1");
    FAF_HIP_CHECK(hipEventRecord(t0, stream), "rec0");
    for (int i = 0; i < iters; ++i) fn();
    FAF_HIP_CHECK(hipEventRecord(t1, stream), "rec1");
    FAF_HIP_CHECK(hipEventSynchronize(t1), "sync1");
    float ms = 0.0f;
    FAF_HIP_CHECK(hipEventElapsedTime(&ms, t0, t1), "elapsed");
    FAF_HIP_CHECK(hipEventDestroy(t0), "d0");
    FAF_HIP_CHECK(hipEventDestroy(t1), "d1");
    return (double)ms * 1000.0 / (double)iters;
}

Fitq2PartDesc make_part(int64_t rows, uint64_t q_off, uint32_t row_off, int32_t cid) {
    const auto &cm = fitq2::kCodeTable[fitq2::code_index_from_id(cid)];
    return {q_off, row_off, (uint32_t)rows, cid, (uint32_t)cm.words_u32, 0.5f * cm.centre_x2, fitq2::bits_to_f32(cm.unit_bits)};
}

}  // namespace

int main() {
    try {
        hipStream_t stream = nullptr;
        FAF_HIP_CHECK(hipStreamCreate(&stream), "stream");
        Ht4Scratch sc;
        const std::array<int64_t, 10> kMs = {1, 2, 4, 8, 9, 12, 16, 24, 32, 64};

        // 1. Dense crossover benchmark: [N=3072, K=3072] & [N=6144, K=3072]
        const std::array<int32_t, 2> kDenseCids = {fitq2::CODE_FQ6, fitq2::CODE_FQ4P5};
        for (int32_t cid : kDenseCids) {
            const int64_t N = 6144, K = 3072;
            Fitq2PartDesc dp = make_part(N, 0, 0, cid);
            size_t qb = (size_t)(N / 16) * (K / 16) * dp.words_u32 * 4u;
            DeviceBuffer<uint8_t> q_d(qb, "q");
            DeviceBuffer<float> su_d(K, "su"), sv_d(N, "sv"), srow_d(N, "srow");
            DeviceBuffer<Fitq2PartDesc> p_d(1, "p");
            FAF_HIP_CHECK(hipMemcpy(p_d.get(), &dp, sizeof(dp), hipMemcpyHostToDevice), "p");
            Fitq2DeviceView w{q_d.get(), su_d.get(), sv_d.get(), srow_d.get(), p_d.get(), N, K, 1, 0, {dp}};

            DeviceBuffer<uint16_t> x_d(64 * K, "x"), y_d(64 * N, "y");
            std::printf("\n=== Dense FITQ2 Decode vs WMMA (N=%lld K=%lld cid=%d, qb=%.1f MiB) ===\n",
                        (long long)N, (long long)K, cid, (double)qb / (1024.0 * 1024.0));
            std::printf("  %4s | %10s | %10s | %s\n", "M", "decode_us", "wmma_us", "winner");
            for (int64_t M : kMs) {
                double d_us = time_us(stream, [&] { linear_fitq2_decode(x_d.get(), w, y_d.get(), sc, M, Act::BF16, Act::BF16, stream); });
                double w_us = time_us(stream, [&] { linear_fitq2_wmma(x_d.get(), w, y_d.get(), sc, M, Act::BF16, Act::BF16, stream); });
                std::printf("  %4lld | %10.1f | %10.1f | %s\n", (long long)M, d_us, w_us, (w_us < d_us) ? "WMMA" : "DECODE");
            }
        }

        // 2. MoE crossover benchmark: NemoChonk Nano shape (E=512, A=10, K_lat=768, I=4096)
        {
            const int64_t E = 512, A = 10, K_lat = 768, I = 4096;
            const auto &cm1 = fitq2::kCodeTable[fitq2::code_index_from_id(fitq2::CODE_FQ2P5)];
            const auto &cm2 = fitq2::kCodeTable[fitq2::code_index_from_id(fitq2::CODE_FQ3P5)];
            size_t qb1_e = (size_t)(I / 16) * (K_lat / 16) * cm1.words_u32 * 4u;
            size_t qb2_e = (size_t)(K_lat / 16) * (I / 16) * cm2.words_u32 * 4u;

            std::vector<Fitq2PartDesc> p1(E), p2(E);
            for (int64_t e = 0; e < E; ++e) {
                p1[e] = {static_cast<uint64_t>(e) * qb1_e, static_cast<uint32_t>(e * I), (uint32_t)I,
                         cm1.code_id, (uint32_t)cm1.words_u32, 0.5f * cm1.centre_x2, fitq2::bits_to_f32(cm1.unit_bits)};
                p2[e] = {static_cast<uint64_t>(e) * qb2_e, static_cast<uint32_t>(e * K_lat), (uint32_t)K_lat,
                         cm2.code_id, (uint32_t)cm2.words_u32, 0.5f * cm2.centre_x2, fitq2::bits_to_f32(cm2.unit_bits)};
            }
            DeviceBuffer<uint8_t> q1_d((size_t)E * qb1_e, "q1"), q2_d((size_t)E * qb2_e, "q2");
            DeviceBuffer<float> su1_d(E * K_lat, "su1"), sv1_d(E * I, "sv1"), sr1_d(E * I, "sr1");
            DeviceBuffer<float> su2_d(E * I, "su2"), sv2_d(E * K_lat, "sv2"), sr2_d(E * K_lat, "sr2");
            DeviceBuffer<Fitq2PartDesc> p1_d(E, "p1"), p2_d(E, "p2");
            FAF_HIP_CHECK(hipMemcpy(p1_d.get(), p1.data(), (size_t)E * sizeof(Fitq2PartDesc), hipMemcpyHostToDevice), "p1");
            FAF_HIP_CHECK(hipMemcpy(p2_d.get(), p2.data(), (size_t)E * sizeof(Fitq2PartDesc), hipMemcpyHostToDevice), "p2");

            Fitq2DeviceView w1{q1_d.get(), su1_d.get(), sv1_d.get(), sr1_d.get(), p1_d.get(), E * I, K_lat, (int32_t)E, (int32_t)E, {}, true};
            Fitq2DeviceView w2{q2_d.get(), su2_d.get(), sv2_d.get(), sr2_d.get(), p2_d.get(), E * K_lat, I, (int32_t)E, (int32_t)E, {}, true};

            const std::array<int64_t, 9> kMoeMs = {1, 4, 8, 12, 16, 17, 24, 32, 64};
            std::mt19937 rng(621);
            std::uniform_int_distribution<int32_t> u_e(0, (int32_t)E - 1);

            DeviceBuffer<uint16_t> x_d(64 * K_lat, "x"), h_d(64 * A * I, "h"), y_d(64 * K_lat, "y");
            DeviceBuffer<int32_t> ids_d(64 * A, "ids");
            DeviceBuffer<float> coef_d(64 * A, "coef"), partial_d(64 * A * K_lat, "partial"), nw_d(K_lat, "nw");
            size_t ws_bytes = std::max(moe_route_workspace_bytes(64, A, E), moe_dedup_small_bytes(32, A));
            DeviceBuffer<uint8_t> ws_d(ws_bytes, "ws");
            DeviceBuffer<uint32_t> err_d(4, "err");
            FAF_HIP_CHECK(hipMemset(err_d.get(), 0, 16), "err");

            std::printf("\n=== MoE FITQ2 Dedup vs Grouped WMMA (E=512 A=10 K=768 I=4096) ===\n");
            std::printf("  %4s | %10s | %10s | %s\n", "M", "dedup_us", "group_us", "winner");
            for (int64_t M : kMoeMs) {
                std::vector<int32_t> ids_h((size_t)(M * A));
                std::vector<float> coef_h((size_t)(M * A), 0.1f);
                for (auto &v : ids_h) v = u_e(rng);
                FAF_HIP_CHECK(hipMemcpy(ids_d.get(), ids_h.data(), ids_h.size() * 4, hipMemcpyHostToDevice), "ids");
                FAF_HIP_CHECK(hipMemcpy(coef_d.get(), coef_h.data(), coef_h.size() * 4, hipMemcpyHostToDevice), "coef");

                double d_us = -1.0;
                if (M == 1) {
                    d_us = time_us(stream, [&] {
                        linear_fitq2_experts_gather_clamped_relu2(x_d.get(), w1, E, ids_d.get(), M, A, h_d.get(), sc, 16.0f, Act::BF16, err_d.get(), stream);
                        linear_fitq2_experts_combine(h_d.get(), w2, E, ids_d.get(), coef_d.get(), M, A, y_d.get(), sc, Act::BF16, partial_d.get(), err_d.get(), stream, nw_d.get(), 1e-6f);
                    });
                } else if (M <= 32) {
                    d_us = time_us(stream, [&] {
                        moe_dedup_small(ids_d.get(), M, A, E, ws_d.get(), ws_bytes, err_d.get(), stream);
                        linear_fitq2_experts_gather_clamped_relu2_dedup(x_d.get(), w1, E, ids_d.get(), ws_d.get(), ws_bytes, M, A, h_d.get(), sc, 16.0f, Act::BF16, err_d.get(), stream);
                        linear_fitq2_experts_combine_dedup(h_d.get(), w2, E, ids_d.get(), coef_d.get(), ws_d.get(), ws_bytes, partial_d.get(), M, A, y_d.get(), sc, Act::BF16, err_d.get(), stream, nw_d.get(), 1e-6f);
                    });
                }
                double g_us = time_us(stream, [&] {
                    moe_group_routes(ids_d.get(), M, A, E, ws_d.get(), ws_bytes, err_d.get(), stream);
                    linear_fitq2_experts_gather_clamped_relu2_grouped(x_d.get(), w1, E, ids_d.get(), ws_d.get(), ws_bytes, M, A, h_d.get(), sc, 16.0f, Act::BF16, err_d.get(), stream);
                    linear_fitq2_experts_combine_grouped(h_d.get(), w2, E, ids_d.get(), coef_d.get(), ws_d.get(), ws_bytes, partial_d.get(), M, A, y_d.get(), sc, Act::BF16, err_d.get(), stream, nw_d.get(), 1e-6f);
                });
                const char *win = (d_us < 0 || g_us < d_us) ? "GROUPED_WMMA" : (M == 1 ? "SOLO_DECODE" : "DEDUP_DECODE");
                std::printf("  %4lld | %10.1f | %10.1f | %s\n", (long long)M, d_us, g_us, win);
            }
        }
        FAF_HIP_CHECK(hipStreamDestroy(stream), "destroy");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
