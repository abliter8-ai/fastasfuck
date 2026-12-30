#include "common/bf16.hpp"
#include "common/check.hpp"
#include "formats/safetensors.hpp"
#include "runtime/minicpm_audio.hpp"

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
        const double g = faf::bf16_bits_to_f32(got[(size_t)i]);
        const double e = faf::bf16_bits_to_f32(exp[(size_t)i]);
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
        std::fprintf(stderr, "usage: %s <audio.faf> <golden_audio_ref.safetensors> [iters=30]\n", argv[0]);
        return 2;
    }
    const std::string apath = argv[1];
    const std::string rpath = argv[2];
    const int iters = (argc >= 4) ? std::stoi(argv[3]) : 30;

    faf::MiniCpmAudioTower tower(apath);
    faf::SafetensorsFile ref(rpath);

    const faf::TensorInfo &m0_ti = ref.get("mel0");
    const faf::TensorInfo &m1_ti = ref.get("mel1");
    const int64_t t_mel = m0_ti.shape[1];
    const int64_t t_seq = (t_mel + 1) / 2;
    std::printf("MiniCPM-o streaming Whisper audio parity: mel=[80, %lld] -> seq=%lld -> tokens=%lld\n",
                (long long)t_mel, (long long)t_seq, (long long)(t_seq / tower.dims().pool_step));

    faf::MiniCpmAudioState st;
    st.ensure(tower.dims(), t_mel, faf::kernels::Act::BF16);

    faf::DeviceBuffer<uint16_t> dbg_c2((size_t)(t_seq * tower.dims().d_model), "dbg_c2");
    faf::DeviceBuffer<uint16_t> dbg_apm((size_t)(t_seq * tower.dims().d_model), "dbg_apm");
    faf::MiniCpmAudioDebug dbg{dbg_c2.get(), dbg_apm.get()};

    hipStream_t stream = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&stream), "stream create");

    const auto report = [&](const char *label, const uint16_t *dev, const char *ref_name) {
        const DiffStats s = compare_bf16(dev, ref, ref_name);
        std::printf("  %-14s rel_l2=%.6f  max_abs=%.5f  cos=%.7f\n", label, s.rel_l2, s.max_abs, s.cos_sim);
        return s;
    };

    // Chunk 0 (past_len = 0)
    st.reset();
    FAF_HIP_CHECK(hipMemcpy(st.mel_raw.get(), ref.data(m0_ti), m0_ti.byte_length, hipMemcpyHostToDevice), "mel0 H2D");
    tower.forward_chunk(reinterpret_cast<const uint16_t *>(st.mel_raw.get()), t_mel, st, stream, &dbg);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync 0");
    const DiffStats s_c2 = report("conv2_out0", dbg_c2.get(), "conv2_out0");
    const DiffStats s_a0 = report("apm_out0", dbg_apm.get(), "apm_out0");
    const DiffStats s_o0 = report("audio_out0", reinterpret_cast<const uint16_t *>(st.out.get()), "audio_out0");

    // Chunk 1 (streaming, past_len = 50)
    FAF_HIP_CHECK(hipMemcpy(st.mel_raw.get(), ref.data(m1_ti), m1_ti.byte_length, hipMemcpyHostToDevice), "mel1 H2D");
    tower.forward_chunk(reinterpret_cast<const uint16_t *>(st.mel_raw.get()), t_mel, st, stream, &dbg);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync 1");
    const DiffStats s_a1 = report("apm_out1", dbg_apm.get(), "apm_out1");
    const DiffStats s_o1 = report("audio_out1", reinterpret_cast<const uint16_t *>(st.out.get()), "audio_out1");

    // Warm latency benchmark (1s audio chunk, past_len=0)
    FAF_HIP_CHECK(hipMemcpy(st.mel_raw.get(), ref.data(m0_ti), m0_ti.byte_length, hipMemcpyHostToDevice), "mel0 H2D");
    for (int i = 0; i < 5; ++i) {
        st.reset();
        tower.forward_chunk(reinterpret_cast<const uint16_t *>(st.mel_raw.get()), t_mel, st, stream, nullptr);
    }
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync warm");
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        st.reset();
        tower.forward_chunk(reinterpret_cast<const uint16_t *>(st.mel_raw.get()), t_mel, st, stream, nullptr);
    }
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync bench");
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
    std::printf("Warm latency (%d iters): %.2f ms/chunk (%.1f chunks/s)\n", iters, ms, 1000.0 / ms);

    FAF_HIP_CHECK(hipStreamDestroy(stream), "stream destroy");

    const bool ok = (s_c2.cos_sim >= 0.9995) && (s_a0.cos_sim >= 0.9995) && (s_o0.cos_sim >= 0.9995) &&
                    (s_a1.cos_sim >= 0.9995) && (s_o1.cos_sim >= 0.9995);
    std::printf("PARITY: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
