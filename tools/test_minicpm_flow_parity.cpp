#include "common/check.hpp"
#include "formats/safetensors.hpp"
#include "runtime/minicpm_flow.hpp"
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
        std::fprintf(stderr, "usage: %s <flow_folded.safetensors> <golden_token2wav_ref.safetensors> [iters=5]\n", argv[0]);
        return 2;
    }
    const std::string fpath = argv[1];
    const std::string rpath = argv[2];
    const int iters = (argc >= 4) ? std::stoi(argv[3]) : 5;

    faf::MiniCpmFlowModel flow(fpath);
    faf::SafetensorsFile ref(rpath);

    const auto &pt_ti = ref.get("prompt_token");
    const auto &pf_ti = ref.get("prompt_feat");
    const auto &spk_ti = ref.get("spk_emb");
    const auto &tok_ti = ref.get("tokens");
    const auto &rn_ti = ref.get("rand_noise");

    const auto *pt = static_cast<const int32_t *>(ref.data(pt_ti));
    const auto *pf = static_cast<const float *>(ref.data(pf_ti));
    const auto *spk = static_cast<const float *>(ref.data(spk_ti));
    const auto *tok = static_cast<const int32_t *>(ref.data(tok_ti));
    const auto *rn = static_cast<const float *>(ref.data(rn_ti));
    const int64_t t_pt = pt_ti.shape[0], t_pf = pf_ti.shape[0], t_tok = tok_ti.shape[0], noise_len = rn_ti.shape[2];

    std::printf("MiniCPM-o Flow Matching parity: prompt=%lld->%lld mel, chunk=%lld tokens\n",
                (long long)t_pt, (long long)t_pf, (long long)t_tok);

    faf::MiniCpmFlowState st;
    hipStream_t stream = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&stream), "stream create");

    std::vector<int32_t> pt_cat(pt, pt + t_pt);
    for (int i = 0; i < 3; ++i) pt_cat.push_back(pt[i]);
    flow.setup_cache(pt_cat.data(), (int64_t)pt_cat.size(), pf, t_pf, spk, rn, noise_len, st, stream);
    const int64_t t_mel = flow.inference_chunk(tok, t_tok, spk, rn, noise_len, /*last_chunk=*/true, st, stream);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");

    const DiffStats s_mel = compare_f32(st.mel_out_ct.get(), ref, "flow_mel");
    std::printf("  %-10s t_mel=%lld rel_l2=%.6f max_abs=%.6f cos=%.7f\n",
                "flow_mel", (long long)t_mel, s_mel.rel_l2, s_mel.max_abs, s_mel.cos_sim);

    // Warm benchmark of inference_chunk (with setup_cache already populated)
    double total_ms = 0.0;
    for (int i = 0; i < iters; ++i) {
        std::vector<int32_t> pt_cat(pt, pt + t_pt);
    for (int i = 0; i < 3; ++i) pt_cat.push_back(pt[i]);
    flow.setup_cache(pt_cat.data(), (int64_t)pt_cat.size(), pf, t_pf, spk, rn, noise_len, st, stream);
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync pre");
        const auto t0 = std::chrono::steady_clock::now();
        flow.inference_chunk(tok, t_tok, spk, rn, noise_len, true, st, stream);
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync chunk");
        total_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    std::printf("Warm inference_chunk (%d iters): %.2f ms/chunk\n", iters, total_ms / iters);

    FAF_HIP_CHECK(hipStreamDestroy(stream), "stream destroy");
    const bool ok = (s_mel.cos_sim >= 0.999);
    std::printf("PARITY: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
