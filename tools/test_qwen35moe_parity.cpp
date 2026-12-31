#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "formats/safetensors.hpp"
#include "runtime/qwen35moe.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace faf;
static float bf16_f32(uint16_t b) { float f; uint32_t u = (uint32_t)b << 16; std::memcpy(&f, &u, 4); return f; }

static std::vector<float> read_sf_f32(const SafetensorsFile &sf, const std::string &name, std::vector<int64_t> &shape) {
    const TensorInfo *ti = sf.find(name);
    FAF_CHECK(ti != nullptr, "golden tensor missing: ", name);
    shape = ti->shape;
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    std::vector<float> out((size_t)n);
    const auto *raw = static_cast<const uint8_t *>(sf.data(*ti));
    if (ti->dtype == Dtype::F32) {
        std::memcpy(out.data(), raw, (size_t)n * 4);
    } else if (ti->dtype == Dtype::BF16) {
        const auto *b = reinterpret_cast<const uint16_t *>(raw);
        for (int64_t i = 0; i < n; ++i) out[(size_t)i] = bf16_f32(b[i]);
    } else {
        FAF_FAIL("unsupported golden dtype for ", name);
    }
    return out;
}

static std::vector<int32_t> read_sf_ids(const SafetensorsFile &sf, const std::string &name) {
    const TensorInfo *ti = sf.find(name);
    FAF_CHECK(ti != nullptr, "golden ids missing: ", name);
    int64_t n = 1;
    for (int64_t d : ti->shape) n *= d;
    std::vector<int32_t> out((size_t)n);
    const auto *raw = static_cast<const uint8_t *>(sf.data(*ti));
    if (ti->dtype == Dtype::I64) {
        const auto *p = reinterpret_cast<const int64_t *>(raw);
        for (int64_t i = 0; i < n; ++i) out[(size_t)i] = (int32_t)p[i];
    } else if (ti->dtype == Dtype::I32) {
        std::memcpy(out.data(), raw, (size_t)n * 4);
    } else {
        FAF_FAIL("unsupported ids dtype");
    }
    return out;
}

static void compare_vec(const std::string &name, const std::vector<float> &got, const std::vector<float> &ref,
                        bool check_top1 = false) {
    FAF_CHECK(got.size() == ref.size(), name, ": size mismatch got=", got.size(), " ref=", ref.size());
    double num = 0.0, den = 0.0, max_abs = 0.0;
    size_t got_top = 0, ref_top = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = (double)got[i] - (double)ref[i];
        num += d * d;
        den += (double)ref[i] * (double)ref[i];
        max_abs = std::max(max_abs, std::abs(d));
        if (got[i] > got[got_top]) got_top = i;
        if (ref[i] > ref[ref_top]) ref_top = i;
    }
    const double rel = std::sqrt(num / std::max(1e-30, den));
    std::printf("%-22s rel_l2=%.6f  max_abs=%.6f", name.c_str(), rel, max_abs);
    if (check_top1) std::printf("  top1=%zu (ref=%zu) %s", got_top, ref_top, got_top == ref_top ? "MATCH" : "DIFF");
    std::printf("\n");
}

int main(int argc, char **argv) {
    FAF_CHECK(argc >= 3, "usage: test_qwen35moe_parity <weights.faf> <golden_stage_tensors.safetensors> [kv8]");
    const std::string weights = argv[1];
    const std::string golden = argv[2];
    const bool use_kv8 = (argc >= 4 && std::string(argv[3]) == "kv8");

    const SafetensorsFile sf(golden);
    const std::vector<int32_t> ids = read_sf_ids(sf, "llm.input_ids");
    std::printf("loaded golden %s (%zu tokens), kv=%s\n", golden.c_str(), ids.size(), use_kv8 ? "q8" : "bf16");

    Qwen35MoeModel model(weights);
    const int64_t T = (int64_t)ids.size();
    Qwen35MoeSession sess(model, std::max<int64_t>(256, T + 32), std::max<int64_t>(128, T),
                          PrefillMath::WmmaBf16, false, use_kv8 ? KvFormat::Q8 : KvFormat::Act, 1, 0);

    std::map<std::string, std::vector<float>> captured;
    sess.set_stage_probe([&](const std::string &name, const void *dev, int64_t rows, int64_t cols,
                             ProbeType type) {
        if (!dev) return;
        const size_t n = (size_t)(rows * cols);
        std::vector<float> host(n);
        if (type == ProbeType::BF16) {
            std::vector<uint16_t> b(n);
            FAF_HIP_CHECK(hipMemcpy(b.data(), dev, n * 2, hipMemcpyDeviceToHost), "probe d2h bf16");
            for (size_t i = 0; i < n; ++i) host[i] = bf16_f32(b[i]);
        } else if (type == ProbeType::F32) {
            FAF_HIP_CHECK(hipMemcpy(host.data(), dev, n * 4, hipMemcpyDeviceToHost), "probe d2h f32");
        }
        captured[name] = std::move(host);
    });

    const std::vector<float> logits = sess.forward(ids, (int64_t)1);
    for (const char *k : {"llm.embed_out", "llm.layer0_out", "llm.layer3_out", "llm.final_norm_out"}) {
        std::vector<int64_t> sh;
        auto ref = read_sf_f32(sf, k, sh);
        auto it = captured.find(k);
        FAF_CHECK(it != captured.end(), "missing captured stage ", k);
        compare_vec(k, it->second, ref, false);
    }
    std::vector<int64_t> lsh;
    const auto lref = read_sf_f32(sf, "llm.logits_last", lsh);
    compare_vec("llm.logits_last", logits, lref, true);
    return 0;
}
