#include "common/check.hpp"
#include "formats/safetensors.hpp"
#include <cstring>
#include "runtime/minicpm_vision.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

struct DiffStats {
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    double cos_sim = 0.0;
};

DiffStats compare_bf16(const uint16_t *got_dev, const faf::SafetensorsFile &ref, const std::string &name) {
    const faf::TensorInfo &ti = ref.get(name);
    FAF_CHECK(ti.dtype == faf::Dtype::BF16, "expected BF16 ref tensor ", name);
    const int64_t n = ti.numel();
    std::vector<uint16_t> got((size_t)n);
    FAF_HIP_CHECK(hipMemcpy(got.data(), got_dev, (size_t)n * sizeof(uint16_t), hipMemcpyDeviceToHost), "D2H");
    const auto *exp = static_cast<const uint16_t *>(ref.data(ti));

    double diff_sq = 0.0, ref_sq = 0.0, got_sq = 0.0, dot = 0.0, max_abs = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        uint32_t ug = (uint32_t)got[(size_t)i] << 16, ue = (uint32_t)exp[(size_t)i] << 16;
        float fg = 0.0f, fe = 0.0f; std::memcpy(&fg, &ug, 4); std::memcpy(&fe, &ue, 4);
        const double g = fg, e = fe;
        const double d = g - e;
        diff_sq += d * d;
        ref_sq += e * e;
        got_sq += g * g;
        dot += g * e;
        if (std::abs(d) > max_abs) max_abs = std::abs(d);
    }
    DiffStats s;
    s.rel_l2 = std::sqrt(diff_sq) / std::max(std::sqrt(ref_sq), 1e-12);
    s.max_abs = max_abs;
    s.cos_sim = dot / std::max(std::sqrt(got_sq * ref_sq), 1e-12);
    return s;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <vision.faf> <golden_vision_ref.safetensors> [iters=20]\n", argv[0]);
        return 2;
    }
    const std::string vpath = argv[1];
    const std::string rpath = argv[2];
    const int iters = (argc >= 4) ? std::stoi(argv[3]) : 20;

    faf::MiniCpmVisionTower tower(vpath);
    faf::SafetensorsFile ref(rpath);

    const faf::TensorInfo &pv_ti = ref.get("pixel_values");
    const faf::TensorInfo &ts_ti = ref.get("tgt_sizes");
    FAF_CHECK(pv_ti.dtype == faf::Dtype::BF16, "expected BF16 pixel_values");
    int64_t grid_h = 0, grid_w = 0;
    if (ts_ti.dtype == faf::Dtype::I32) {
        const auto *p = static_cast<const int32_t *>(ref.data(ts_ti));
        grid_h = p[0];
        grid_w = p[1];
    } else if (ts_ti.dtype == faf::Dtype::I64) {
        const auto *p = static_cast<const int64_t *>(ref.data(ts_ti));
        grid_h = p[0];
        grid_w = p[1];
    } else {
        FAF_CHECK(false, "unexpected tgt_sizes dtype");
    }
    std::printf("MiniCPM-o vision parity: grid=%lldx%lld (N=%lld -> %lld -> %lld)\n",
                (long long)grid_h, (long long)grid_w, (long long)(grid_h * grid_w),
                (long long)((grid_h / 2) * (grid_w / 2)), (long long)((grid_h / 4) * (grid_w / 4)));

    faf::MiniCpmVisionScratch sc;
    sc.ensure(tower.dims(), grid_h, grid_w, faf::kernels::Act::BF16);
    FAF_HIP_CHECK(hipMemcpy(sc.pv_raw.get(), ref.data(pv_ti), pv_ti.byte_length, hipMemcpyHostToDevice), "H2D");

    const int64_t n = grid_h * grid_w;
    const int64_t d = tower.dims().hidden;
    faf::DeviceBuffer<uint16_t> dbg_embed((size_t)(n * d), "dbg_embed");
    faf::DeviceBuffer<uint16_t> dbg_l5((size_t)(n * d), "dbg_l5");
    faf::DeviceBuffer<uint16_t> dbg_merger((size_t)((n / 4) * d), "dbg_merger");
    faf::DeviceBuffer<uint16_t> dbg_post((size_t)((n / 4) * d), "dbg_post");
    faf::MiniCpmVisionDebug dbg{dbg_embed.get(), dbg_l5.get(), dbg_merger.get(), dbg_post.get()};

    hipStream_t stream = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&stream), "stream create");

    tower.forward(reinterpret_cast<const uint16_t *>(sc.pv_raw.get()), grid_h, grid_w, sc, stream, &dbg);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "stream sync");

    const auto report = [&](const char *label, const uint16_t *dev, const char *ref_name) {
        const DiffStats s = compare_bf16(dev, ref, ref_name);
        std::printf("  %-16s rel_l2=%.6f  max_abs=%.5f  cos=%.7f\n", label, s.rel_l2, s.max_abs, s.cos_sim);
        return s;
    };

    const DiffStats s_emb = report("vpm.embed_out", dbg_embed.get(), "vpm.embed_out");
    const DiffStats s_l5 = report("vpm.layer5_out", dbg_l5.get(), "vpm.layer5_out");
    const DiffStats s_mrg = report("vpm.merger_out", dbg_merger.get(), "vpm.merger_out");
    const DiffStats s_pln = report("vpm.post_ln_out", dbg_post.get(), "vpm.post_ln_out");
    const DiffStats s_res = report("resampler_out", reinterpret_cast<const uint16_t *>(sc.out.get()), "resampler_out");

    // Warm timing benchmark
    for (int i = 0; i < 5; ++i) {
        tower.forward(reinterpret_cast<const uint16_t *>(sc.pv_raw.get()), grid_h, grid_w, sc, stream, nullptr);
    }
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "stream sync");

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        tower.forward(reinterpret_cast<const uint16_t *>(sc.pv_raw.get()), grid_h, grid_w, sc, stream, nullptr);
    }
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "stream sync");
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
    std::printf("Warm latency (%d iters): %.2f ms/frame (%.1f FPS)\n", iters, ms, 1000.0 / ms);

    FAF_HIP_CHECK(hipStreamDestroy(stream), "stream destroy");

    const bool ok = (s_emb.cos_sim >= 0.9999) && (s_l5.cos_sim >= 0.9995) && (s_mrg.cos_sim >= 0.9995) &&
                    (s_pln.cos_sim >= 0.9995) && (s_res.cos_sim >= 0.9995) && (s_res.rel_l2 < 0.025);
    std::printf("PARITY: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
