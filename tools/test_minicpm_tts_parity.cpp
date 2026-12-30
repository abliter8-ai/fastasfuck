#include "common/bf16.hpp"
#include "common/check.hpp"
#include "formats/safetensors.hpp"
#include "runtime/minicpm_tts.hpp"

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
    int32_t got_argmax = -1;
    int32_t ref_argmax = -1;
};

DiffStats compare_bf16(const uint16_t *got_dev, const faf::SafetensorsFile &ref, const std::string &name) {
    const faf::TensorInfo &ti = ref.get(name);
    FAF_CHECK(ti.dtype == faf::Dtype::BF16, "expected BF16 ref tensor ", name);
    const int64_t n = ti.numel();
    std::vector<uint16_t> got((size_t)n);
    FAF_HIP_CHECK(hipMemcpy(got.data(), got_dev, (size_t)n * sizeof(uint16_t), hipMemcpyDeviceToHost), "D2H");
    const auto *exp = static_cast<const uint16_t *>(ref.data(ti));

    double diff_sq = 0.0, ref_sq = 0.0, got_sq = 0.0, dot = 0.0, max_abs = 0.0;
    float best_g = -1e30f, best_e = -1e30f;
    int32_t arg_g = 0, arg_e = 0;
    for (int64_t i = 0; i < n; ++i) {
        const float g = faf::bf16_bits_to_f32(got[(size_t)i]);
        const float e = faf::bf16_bits_to_f32(exp[(size_t)i]);
        if (g > best_g) { best_g = g; arg_g = (int32_t)i; }
        if (e > best_e) { best_e = e; arg_e = (int32_t)i; }
        const double d = (double)g - (double)e;
        diff_sq += d * d;
        ref_sq += (double)e * (double)e;
        got_sq += (double)g * (double)g;
        dot += (double)g * (double)e;
        if (std::abs(d) > max_abs) max_abs = std::abs(d);
    }
    DiffStats s;
    s.rel_l2 = std::sqrt(diff_sq) / std::max(std::sqrt(ref_sq), 1e-12);
    s.max_abs = max_abs;
    s.cos_sim = dot / std::max(std::sqrt(got_sq * ref_sq), 1e-12);
    s.got_argmax = arg_g;
    s.ref_argmax = arg_e;
    return s;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <tts.faf> <golden_tts_ref.safetensors> [iters=50]\n", argv[0]);
        return 2;
    }
    const std::string tpath = argv[1];
    const std::string rpath = argv[2];
    const int iters = (argc >= 4) ? std::stoi(argv[3]) : 50;

    faf::MiniCpmTtsModel tts(tpath);
    faf::SafetensorsFile ref(rpath);

    const faf::TensorInfo &pe_ti = ref.get("prefill_embeds");
    const int64_t t_pre = pe_ti.shape[0];
    std::printf("MiniCPM-o Llama TTS parity: prefill=%lld + 2 decode steps (d=%lld, L=%lld, V=%lld)\n",
                (long long)t_pre, (long long)tts.dims().hidden, (long long)tts.dims().depth,
                (long long)tts.dims().vocab_code);

    faf::MiniCpmTtsState st;
    st.ensure(tts.dims(), t_pre, faf::kernels::Act::BF16);
    faf::DeviceBuffer<uint16_t> pe_dev((size_t)pe_ti.numel(), "tts.prefill");
    FAF_HIP_CHECK(hipMemcpy(pe_dev.get(), ref.data(pe_ti), pe_ti.byte_length, hipMemcpyHostToDevice), "pe H2D");

    hipStream_t stream = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&stream), "stream create");

    // Step 0: prefill
    st.reset();
    tts.forward_embeds(pe_dev.get(), t_pre, st, stream);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync 0");
    const DiffStats s_hs = compare_bf16(reinterpret_cast<const uint16_t *>(st.x.get()), ref, "hs0");
    const DiffStats s_l0 = compare_bf16(reinterpret_cast<const uint16_t *>(st.logits.get()), ref, "logits0");
    std::printf("  %-10s rel_l2=%.6f max_abs=%.5f cos=%.7f\n", "hs0", s_hs.rel_l2, s_hs.max_abs, s_hs.cos_sim);
    std::printf("  %-10s rel_l2=%.6f max_abs=%.5f cos=%.7f top1=%d (ref=%d)\n",
                "logits0", s_l0.rel_l2, s_l0.max_abs, s_l0.cos_sim, s_l0.got_argmax, s_l0.ref_argmax);

    // Step 1: decode tok0
    tts.forward_code_token(s_l0.got_argmax, st, stream);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync 1");
    const DiffStats s_l1 = compare_bf16(reinterpret_cast<const uint16_t *>(st.logits.get()), ref, "logits1");
    std::printf("  %-10s rel_l2=%.6f max_abs=%.5f cos=%.7f top1=%d (ref=%d)\n",
                "logits1", s_l1.rel_l2, s_l1.max_abs, s_l1.cos_sim, s_l1.got_argmax, s_l1.ref_argmax);

    // Step 2: decode tok1
    tts.forward_code_token(s_l1.got_argmax, st, stream);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync 2");
    const DiffStats s_l2 = compare_bf16(reinterpret_cast<const uint16_t *>(st.logits.get()), ref, "logits2");
    std::printf("  %-10s rel_l2=%.6f max_abs=%.5f cos=%.7f top1=%d (ref=%d)\n",
                "logits2", s_l2.rel_l2, s_l2.max_abs, s_l2.cos_sim, s_l2.got_argmax, s_l2.ref_argmax);

    // Warm decode speed benchmark (50 single-token steps)
    st.reset();
    tts.forward_embeds(pe_dev.get(), t_pre, st, stream);
    for (int i = 0; i < 5; ++i) tts.forward_code_token(s_l0.got_argmax, st, stream);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync warm");

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) tts.forward_code_token(s_l0.got_argmax, st, stream);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync bench");
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
    std::printf("Warm decode (%d steps): %.2f ms/tok (%.1f tok/s)\n", iters, ms, 1000.0 / ms);

    FAF_HIP_CHECK(hipStreamDestroy(stream), "stream destroy");

    const bool ok = (s_hs.cos_sim >= 0.999) && (s_l0.got_argmax == s_l0.ref_argmax) &&
                    (s_l1.got_argmax == s_l1.ref_argmax) && (s_l2.got_argmax == s_l2.ref_argmax);
    std::printf("PARITY: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
