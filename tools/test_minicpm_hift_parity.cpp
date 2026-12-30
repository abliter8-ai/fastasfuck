#include "common/check.hpp"
#include "formats/safetensors.hpp"
#include "runtime/minicpm_hift.hpp"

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

DiffStats compare_f32(const float *got_dev, const faf::SafetensorsFile &ref, const std::string &name) {
    const faf::TensorInfo &ti = ref.get(name);
    FAF_CHECK(ti.dtype == faf::Dtype::F32, "expected F32 ref ", name);
    const int64_t n = ti.numel();
    std::vector<float> got((size_t)n);
    FAF_HIP_CHECK(hipMemcpy(got.data(), got_dev, (size_t)n * sizeof(float), hipMemcpyDeviceToHost), "D2H");
    const auto *exp = static_cast<const float *>(ref.data(ti));

    double diff_sq = 0.0, ref_sq = 0.0, got_sq = 0.0, dot = 0.0, max_abs = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double g = got[(size_t)i], e = exp[(size_t)i], d = g - e;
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
        std::fprintf(stderr, "usage: %s <hift_folded.safetensors> <golden_token2wav_ref.safetensors> [iters=10]\n", argv[0]);
        return 2;
    }
    const std::string hpath = argv[1];
    const std::string rpath = argv[2];
    const int iters = (argc >= 4) ? std::stoi(argv[3]) : 10;

    faf::MiniCpmHiftVocoder hift(hpath);
    faf::SafetensorsFile ref(rpath);

    const faf::TensorInfo &mel_ti = ref.get("flow_mel");
    const faf::TensorInfo &src_ti = ref.get("hift_s");
    const int64_t t_mel = mel_ti.shape[1];
    std::printf("MiniCPM-o CausalHiFTGenerator parity: mel=[80, %lld] -> wav=[%lld] (24 kHz)\n",
                (long long)t_mel, (long long)(t_mel * 480));

    faf::DeviceBuffer<float> mel_dev((size_t)mel_ti.numel(), "hift.mel");
    faf::DeviceBuffer<float> src_dev((size_t)src_ti.numel(), "hift.src");
    FAF_HIP_CHECK(hipMemcpy(mel_dev.get(), ref.data(mel_ti), mel_ti.byte_length, hipMemcpyHostToDevice), "mel H2D");
    FAF_HIP_CHECK(hipMemcpy(src_dev.get(), ref.data(src_ti), src_ti.byte_length, hipMemcpyHostToDevice), "src H2D");

    faf::MiniCpmHiftScratch sc;
    sc.ensure(t_mel);

    hipStream_t stream = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&stream), "stream create");

    hift.predict_f0(mel_dev.get(), t_mel, sc, stream);
    hift.decode(mel_dev.get(), src_dev.get(), t_mel, sc, stream);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");

    const DiffStats s_f0 = compare_f32(sc.f0_out.get(), ref, "hift_f0");
    const DiffStats s_wav = compare_f32(sc.wav_out.get(), ref, "wav_out");
    std::printf("  %-10s rel_l2=%.6f max_abs=%.6f cos=%.7f\n", "hift_f0", s_f0.rel_l2, s_f0.max_abs, s_f0.cos_sim);
    std::printf("  %-10s rel_l2=%.6f max_abs=%.6f cos=%.7f\n", "wav_out", s_wav.rel_l2, s_wav.max_abs, s_wav.cos_sim);

    // Warm benchmark
    for (int i = 0; i < 3; ++i) {
        hift.predict_f0(mel_dev.get(), t_mel, sc, stream);
        hift.decode(mel_dev.get(), src_dev.get(), t_mel, sc, stream);
    }
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync warm");
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        hift.predict_f0(mel_dev.get(), t_mel, sc, stream);
        hift.decode(mel_dev.get(), src_dev.get(), t_mel, sc, stream);
    }
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync bench");
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
    std::printf("Warm latency (%d iters): %.2f ms/s (%.1fx real-time)\n", iters, ms, 1000.0 / ms);

    FAF_HIP_CHECK(hipStreamDestroy(stream), "stream destroy");

    const bool ok = (s_f0.cos_sim >= 0.999) && (s_wav.cos_sim >= 0.999);
    std::printf("PARITY: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
