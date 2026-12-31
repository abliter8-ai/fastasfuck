// faf-server: Qwen3.8-Flash-Next and Qwen4-35B-A3B behind the OpenAI / Anthropic HTTP APIs. Loads the
// converted weights, the n-gram table and the tokenizer, then serves on --host:--port (default 0.0.0.0:5300) until
// SIGINT / SIGTERM.
//
// Settings (serve/server_config.hpp): `--config PATH` reads a key = value file
// (deploy/faf-server.conf is the served one), `--name value` flags override it, `--print-config` prints the
// effective settings and exits, `--help` lists every option with its default and range.
// Default paths are under $FAF_MODELS_DIR (else ~/models/strix-infer).

#include "common/check.hpp"
#include "formats/faf.hpp"
#include "runtime/act_pca.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/qwen4exp.hpp"
#include "runtime/qwen4moe.hpp"
#include "runtime/mistral5.hpp"
#include "serve/engine.hpp"
#include "serve/http_server.hpp"
#include "serve/json.hpp"
#include "serve/lm_head_lora.hpp"
#include "serve/log.hpp"
#include "serve/memory_plan.hpp"
#include "serve/prompt_cache.hpp"
#include "serve/qwen4exp_backend.hpp"
#include "serve/qwen4moe_backend.hpp"
#include "serve/qwen35moe_backend.hpp"
#include "serve/mistral5_backend.hpp"
#include "serve/server_config.hpp"
#include "serve/tokenizer.hpp"
#include "serve/vocab_filter.hpp"
#include "serve/mtp_calib.hpp"
#include "serve/vision_request.hpp"
#include "kernels/vision.hpp"  // kernels::kMaxVisionSeq (the attention cap = the resize clamp)

#include <atomic>
#include <cctype>
#include <chrono>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <type_traits>
#include <unistd.h>

using namespace faf;

namespace {

std::string models_dir() {
    const char *env = std::getenv("FAF_MODELS_DIR");
    if (env && *env) return env;
    const char *home = std::getenv("HOME");
    FAF_CHECK(home && *home, "faf-server: neither FAF_MODELS_DIR nor HOME is set");
    return std::string(home) + "/models/strix-infer";
}

std::string fallback_cache_dir() {
    if (const char *cd = std::getenv("CACHE_DIRECTORY"); cd && *cd) {
        // systemd may pass colon-separated directories; use the first.
        std::string s(cd);
        const size_t colon = s.find(':');
        return colon != std::string::npos ? s.substr(0, colon) : s;
    }
    if (const char *xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg) {
        return std::string(xdg) + "/faf";
    }
    return {};
}

// Small per-model calibration caches live under <weights_dir>/calibration/<weights_basename>.* (with optional
// $CACHE_DIRECTORY / $XDG_CACHE_HOME/faf fallback when explicitly configured). Legacy shared names
// (draft2s_pca_r1024.bin, mtp_calib_cache.json) are still checked read-only for backward compatibility, while new
// writes always use per-weights filenames so multiple models sharing a single flat directory never collide.
// Act-PCA cache hits/writability are checked BEFORE loading model weights (< 1 ms fail-fast).
std::string weights_basename(const std::string &weights) {
    const size_t slash = weights.rfind('/');
    return (slash != std::string::npos) ? weights.substr(slash + 1) : weights;
}

struct ActPcaPaths {
    std::string fp;
    std::string primary_write;
    std::string fallback_write;
    std::vector<std::string> read_candidates;
};

ActPcaPaths resolve_act_pca_paths(const std::string &weights, const std::string &model_id, ActPcaTemplate tmpl) {
    const std::vector<std::string> cal_docs = default_act_pca_calibration_docs(tmpl);
    uint64_t cal_hash = 14695981039346656037ULL;
    for (const auto &d : cal_docs) {
        for (unsigned char c : d) {
            cal_hash ^= c;
            cal_hash *= 1099511628211ULL;
        }
        cal_hash ^= 0xFFu;
        cal_hash *= 1099511628211ULL;
    }
    const char *tmpl_name =
        (tmpl == ActPcaTemplate::Qwen4) ? "qwen4" : (tmpl == ActPcaTemplate::Mistral5 ? "mistral5" : "qwen38");
    char cal_tag[64];
    std::snprintf(cal_tag, sizeof(cal_tag), "act_pca_r1024_v3_%s_%016llx", tmpl_name, (unsigned long long)cal_hash);

    ActPcaPaths out;
    out.fp = compute_act_pca_fingerprint(weights, model_id, cal_tag);
    const std::string per_weights_name = weights_basename(weights) + ".pca_r1024.bin";
    const std::string fb_dir = fallback_cache_dir();
    out.primary_write = calibration_primary_path(weights, per_weights_name);
    out.fallback_write = calibration_fallback_path(weights, per_weights_name, fb_dir);
    out.read_candidates.push_back(out.primary_write);
    if (tmpl != ActPcaTemplate::Mistral5) {
        // Legacy shared Qwen filename kept read-only for existing pre-calibrated caches.
        out.read_candidates.push_back(calibration_primary_path(weights, "draft2s_pca_r1024.bin"));
    }
    if (!out.fallback_write.empty()) out.read_candidates.push_back(out.fallback_write);
    if (tmpl != ActPcaTemplate::Mistral5 && !fb_dir.empty()) {
        out.read_candidates.push_back(calibration_fallback_path(weights, "draft2s_pca_r1024.bin", fb_dir));
    }
    return out;
}

ServerConfig::MemoryBreakdown build_memory_breakdown(
    uint64_t exact_weights_bytes, uint64_t exact_lora_bytes, const NgramTableRows *table,
    uint64_t ram_margin_bytes, uint64_t slot_bytes, int64_t slots, int64_t capacity,
    int64_t total_capacity, const std::string &kv_cache, bool spares_off, bool ram_tier_off) {
    ServerConfig::MemoryBreakdown mb;
    mb.ram_margin_bytes = ram_margin_bytes;
    mb.slot_bytes = slot_bytes;
    mb.slots = slots;
    mb.capacity = capacity;
    mb.total_capacity = total_capacity;
    mb.kv_cache = kv_cache;
    mb.spares_off = spares_off;
    mb.ram_tier_off = ram_tier_off;

    auto starts_with = [](const std::string &s, const char *p) { return s.rfind(p, 0) == 0; };
    auto ends_with = [](const std::string &s, const char *p) {
        const size_t n = std::strlen(p);
        return s.size() >= n && s.compare(s.size() - n, n, p) == 0;
    };
    auto contains_ci = [](const std::string &s, const char *p) {
        const size_t n = std::strlen(p);
        if (n > s.size()) return false;
        for (size_t i = 0; i + n <= s.size(); ++i) {
            bool ok = true;
            for (size_t j = 0; j < n; ++j) {
                if (std::tolower((unsigned char)s[i + j]) != std::tolower((unsigned char)p[j])) {
                    ok = false;
                    break;
                }
            }
            if (ok) return true;
        }
        return false;
    };

    uint64_t counted_lora_w = 0;
    for (const auto &kv : GpuMemoryTally::snapshot()) {
        const std::string &name = kv.first;
        const uint64_t bytes = kv.second > 0 ? (uint64_t)kv.second : 0;
        mb.gpu_total_bytes += bytes;
        if (starts_with(name, "faf data region of")) {
            mb.weights_bytes += bytes;
        } else if (contains_ci(name, "lora_z") || contains_ci(name, "LoRA z")) {
            mb.lora_scratch_bytes += bytes;
        } else if (contains_ci(name, "lora")) {
            counted_lora_w += bytes;
        } else if (starts_with(name, "vision ") || starts_with(name, "pixtral ")) {
            mb.vision_bytes += bytes;
        } else if (starts_with(name, "PLE n-gram rows")) {
            mb.ngram_row_cache_bytes += bytes;
        } else if (name == "kv_page_pool" || name == "kv" || name == "m" ||
                   starts_with(name, "K/V tail") ||
                   starts_with(name, "kv8_tail") || starts_with(name, "staged K | V") ||
                   starts_with(name, "recurrent state") || starts_with(name, "conv state") ||
                   name == "gdp_s" || name == "gdp_s_spare" ||
                   starts_with(name, "indexer tail") || starts_with(name, "MTP indexer tail") ||
                   starts_with(name, "snapshot MTP") || starts_with(name, "spare MTP") ||
                   starts_with(name, "MTP previous streams") || starts_with(name, "MTP chain previous streams") ||
                   starts_with(name, "PLE conv state") || starts_with(name, "snapshot PLE conv state") ||
                   starts_with(name, "spare PLE conv state") || starts_with(name, "PLE history") ||
                   starts_with(name, "slot block table") || name == "m5_block_table" ||
                   starts_with(name, "kv copy")) {
            mb.kv_bytes += bytes;
        } else if (starts_with(name, "rabitq.") || starts_with(name, "rabitq_") ||
                   starts_with(name, "lm_head.draft_") || name == "draft" || starts_with(name, "draft2s") ||
                   name == "mtp_pick" || name == "MTP ones" ||
                   starts_with(name, "batched MTP") || starts_with(name, "batched host MTP") ||
                   starts_with(name, "gather_lm_src") || ends_with(name, ".gather_lm_src") ||
                   name == "shortlist fallback src" ||
                   ends_with(name, ".q") || ends_with(name, ".scale") || ends_with(name, ".min") ||
                   ends_with(name, ".E") || ends_with(name, ".row_map") || ends_with(name, ".dot_tmp")) {
            mb.rabitq_mtp_bytes += bytes;
        } else {
            mb.other_gpu_bytes += bytes;
        }
    }
    // Both weights.faf and vision.faf use "faf data region of '...'" which GpuMemoryTally truncates
    // before the quote. Separate vision.faf using the exact base model.weights().data_bytes().
    if (exact_weights_bytes > 0 && mb.weights_bytes > exact_weights_bytes) {
        mb.vision_bytes += mb.weights_bytes - exact_weights_bytes;
        mb.weights_bytes = exact_weights_bytes;
    }
    // GpuMemoryTally truncates category names at the first digit, so per-layer LoRA buffers
    // like "model.layers.0....lora_A" collapse into "model.layers" (other_gpu_bytes). Reconcile
    // using the exact model.lora_bytes() so the total matches gpu_total_bytes without double-counting.
    if (exact_lora_bytes > counted_lora_w) {
        const uint64_t rem = exact_lora_bytes - counted_lora_w;
        mb.other_gpu_bytes = mb.other_gpu_bytes > rem ? (mb.other_gpu_bytes - rem) : 0;
        mb.lora_bytes = exact_lora_bytes;
    } else {
        mb.lora_bytes = counted_lora_w;
    }
    if (table) {
        mb.ngram_in_ram = table->in_ram();
        if (table->in_ram()) {
            mb.ngram_bytes = table->resident_bytes();
        } else {
            const int64_t rc = table->cache_rows();
            if (rc > 0) mb.ngram_row_cache_bytes += (uint64_t)rc * table->cache_bytes_per_row();
        }
    }
    return mb;
}

void preflight_act_pca_writable_if_missing(const ActPcaPaths &paths, int64_t R) {
    for (const std::string &cand : paths.read_candidates) {
        if (has_valid_act_pca_cache(cand, paths.fp, R)) return;
    }
    (void)select_writable_calibration_path(paths.primary_write, paths.fallback_write, "Act-PCA (SPCA v3)");
}

// A model's recommended sampling (its model card), used for every sampling option the configuration leaves unset.
struct ModelSampling {
    double temperature, top_p;
    int64_t top_k;
    double min_p;
};
// Qwen 3.x / Qwen4 thinking mode: temperature 0.6, top_p 0.95, top_k 20, min_p 0.
constexpr ModelSampling kQwenSampling{0.6, 0.95, 20, 0.0};
// Mistral 5 Nano: temperature 0.6 (coding/agent default), top_p 1.0, min_p 0.005, no top_k.
constexpr ModelSampling kMistral5Sampling{0.6, 1.0, 0, 0.005};

// Sampling defaults (what a request that omits a field gets): the configuration's --temperature / --top-p / --top-k /
// --min-p where set (a file or a flag), the model's own recommendation where left at the built-in default; penalties
// default to off (0 / 0 / 1) and whole-response window (0).
SamplingParams sampling_defaults(const ServerSettings &s, const ModelSampling &m) {
    const auto given = [&](const char *k) { return s.setting(k).source != "default"; };
    SamplingParams p;
    p.temperature = given("temperature") ? s.number("temperature") : m.temperature;
    p.top_k = given("top-k") ? s.integer("top-k") : m.top_k;
    p.top_p = given("top-p") ? s.number("top-p") : m.top_p;
    p.min_p = given("min-p") ? s.number("min-p") : m.min_p;
    p.presence_penalty = s.number("presence-penalty");
    p.frequency_penalty = s.number("frequency-penalty");
    p.repetition_penalty = s.number("repetition-penalty");
    p.penalty_last_n = s.integer("penalty-last-n");
    if (p.has_penalties()) {
        slog(LogLevel::Info,
             "startup: sampling defaults temperature=%g top_p=%g top_k=%lld min_p=%g presence_penalty=%g "
             "frequency_penalty=%g repetition_penalty=%g penalty_last_n=%lld",
             p.temperature, p.top_p, (long long)p.top_k, p.min_p, p.presence_penalty, p.frequency_penalty,
             p.repetition_penalty, (long long)p.penalty_last_n);
    } else {
        slog(LogLevel::Info, "startup: sampling defaults temperature=%g top_p=%g top_k=%lld min_p=%g", p.temperature,
             p.top_p, (long long)p.top_k, p.min_p);
    }
    return p;
}

HttpServer *g_server = nullptr;
void on_signal(int) {
    if (g_server) g_server->stop();
}

// Exit status after a GpuFatalError (the GPU context is lost): non-zero, so systemd's Restart=on-failure (or any
// supervisor) starts a fresh process - the only recovery (upstream issue #6).
constexpr int kExitGpuFatal = 3;
// Exit status when the startup memory check refuses (low-memory = fail): deploy/faf-server.service names it in
// RestartPreventExitStatus - a restart would load the weights again only to refuse again.
constexpr int kExitLowMemory = 4;


void run_system_preflight_checks() {
    uint64_t vram_total = 0;
    uint64_t gtt_total = 0;
    try {
        for (int c = 0; c < 4; ++c) {
            std::string p = "/sys/class/drm/card" + std::to_string(c) + "/device/";
            std::ifstream fv(p + "mem_info_vram_total");
            if (fv.is_open()) { fv >> vram_total; }
            std::ifstream fg(p + "mem_info_gtt_total");
            if (fg.is_open()) { fg >> gtt_total; }
            if (vram_total > 0 || gtt_total > 0) break;
        }
    } catch (...) {}

    const double vram_gib = (double)vram_total / (1ull << 30);
    const double gtt_gib = (double)gtt_total / (1ull << 30);
    if (vram_total > 0 || gtt_total > 0) {
        slog(LogLevel::Debug, "preflight: detected GPU memory headroom: VRAM %.1f GiB, GTT %.1f GiB (total visible %.1f GiB)",
             vram_gib, gtt_gib, vram_gib + gtt_gib);
        if ((vram_gib + gtt_gib) < 68.0) {
            slog(LogLevel::Warning, "preflight: WARNING: Total GPU addressable space (%.1f GiB) is under 68 GiB! Weights (~65.9 GiB) + KV cache will exceed available headroom. Recommended: configure BIOS UMA Frame Buffer to 96GB OR boot kernel with amdgpu.gttsize=122880.", vram_gib + gtt_gib);
        }
    }

    try {
        std::ifstream fthp("/sys/kernel/mm/transparent_hugepage/enabled");
        if (fthp.is_open()) {
            std::string line;
            std::getline(fthp, line);
            if (line.find("[always]") != std::string::npos) {
                slog(LogLevel::Warning, "preflight: NOTICE: Transparent Huge Pages is [always]. Under heavy multi-agent concurrency, background khugepaged compaction causes memory bus stalls and ROCm SVM page faults. Recommended: 'echo madvise | sudo tee /sys/kernel/mm/transparent_hugepage/enabled'");
            }
        }
    } catch (...) {}

    try {
        uint64_t swap_total_kb = 0;
        std::ifstream fmem("/proc/meminfo");
        if (fmem.is_open()) {
            std::string key;
            uint64_t val = 0;
            std::string unit;
            while (fmem >> key >> val >> unit) {
                if (key == "SwapTotal:") {
                    swap_total_kb = val;
                    break;
                }
            }
        }
        int swappiness = -1;
        std::ifstream fsw("/proc/sys/vm/swappiness");
        if (fsw.is_open()) fsw >> swappiness;
        if (swap_total_kb > 0 && swappiness > 10) {
            slog(LogLevel::Warning,
                 "preflight: NOTICE: Swap is active (%llu MiB, vm.swappiness=%d). On AMD Strix Halo unified memory "
                 "architecture, direct page reclaim to swap starves GPU memory controllers. Recommended: "
                 "'sudo sysctl -w vm.swappiness=1' or 'sudo swapoff -a'",
                 (unsigned long long)(swap_total_kb / 1024), swappiness);
        }
    } catch (...) {}
}

struct MtpCalibResult {
    MtpHardwareProfile hw;
    float alpha = 0.85f;
    float beta = -0.04f;
    float bias = 0.0f;
};

std::vector<float> parse_mtp_verify_latencies(const std::string &v_lat_cfg) {
    if (v_lat_cfg == "auto" || v_lat_cfg.empty()) return {};
    std::vector<float> grid = {0.0f};
    std::stringstream ss(v_lat_cfg);
    std::string token;
    while (std::getline(ss, token, ',')) {
        size_t start = token.find_first_not_of(" \t");
        size_t end = token.find_last_not_of(" \t");
        FAF_CHECK(start != std::string::npos,
                  "faf-server: --mtp-verify-latencies '", v_lat_cfg, "' has an empty entry");
        const std::string trimmed = token.substr(start, end - start + 1);
        size_t pos = 0;
        float val = 0.0f;
        try {
            val = std::stof(trimmed, &pos);
        } catch (const std::exception &) {
            FAF_FAIL("faf-server: --mtp-verify-latencies has invalid number '", trimmed, "'");
        }
        FAF_CHECK(pos == trimmed.size() && std::isfinite(val) && val > 0.0f,
                  "faf-server: --mtp-verify-latencies entry '", trimmed, "' must be a finite number > 0");
        grid.push_back(val);
    }
    FAF_CHECK(grid.size() >= 2,
              "faf-server: --mtp-verify-latencies '", v_lat_cfg, "' must contain at least one value");
    return grid;
}

struct MtpCalibPaths {
    std::string primary_write;
    std::string fallback_write;
    std::vector<std::string> read_candidates;
};

MtpCalibPaths resolve_mtp_calib_paths(const ServerSettings &settings, const std::string &weights) {
    MtpCalibPaths out;
    const std::string cache_path = settings.text("mtp-calib-cache-file");
    const bool explicit_cache_file = (!cache_path.empty() && cache_path != "off");
    if (explicit_cache_file) {
        out.primary_write = cache_path;
        out.read_candidates.push_back(cache_path);
    } else {
        const std::string per_weights_name = weights_basename(weights) + ".mtp_calib_cache.json";
        const std::string fb_dir = fallback_cache_dir();
        out.primary_write = calibration_primary_path(weights, per_weights_name);
        out.fallback_write = calibration_fallback_path(weights, per_weights_name, fb_dir);
        out.read_candidates.push_back(out.primary_write);
        // Legacy shared filename kept read-only so existing pre-calibrated caches still hit.
        out.read_candidates.push_back(calibration_primary_path(weights, "mtp_calib_cache.json"));
        if (!out.fallback_write.empty()) out.read_candidates.push_back(out.fallback_write);
        if (!fb_dir.empty())
            out.read_candidates.push_back(calibration_fallback_path(weights, "mtp_calib_cache.json", fb_dir));
    }
    return out;
}

// Fail fast BEFORE loading model weights if MTP calibration persistence is enabled and neither primary nor fallback
// destination is writable (unless a candidate file with saved profiles already exists — exact fingerprint matching
// requires loaded model metadata and runs in calibrate_mtp_profile()).
void preflight_mtp_calib_writable(const ServerSettings &settings, const std::string &weights) {
    if (!settings.on("mtp-calib") || !settings.on("mtp-calib-cache")) return;
    const MtpCalibPaths paths = resolve_mtp_calib_paths(settings, weights);
    std::string err;
    if (probe_calibration_file_writable(paths.primary_write, err)) return;
    if (!paths.fallback_write.empty() && probe_calibration_file_writable(paths.fallback_write, err)) return;
    for (const std::string &cand : paths.read_candidates) {
        if (has_any_cached_profile(cand)) return;
    }
    (void)select_writable_calibration_path(paths.primary_write, paths.fallback_write, "MTP calibration");
}

MtpCalibResult calibrate_mtp_profile(const ServerSettings &settings, const ServerConfig &cfg, LmBackend &backend,
                                     const Tokenizer &tok, const std::string &weights, int draft_head_bits,
                                     int64_t vocab_size, bool cal_cands, const std::string &calib_vocab_key,
                                     const std::string &gdn_precision, int grouped_min_tokens, int64_t total_slots,
                                     bool use_mtp) {
    MtpCalibResult out;
    // Hardware latency profile comes from startup calibration / mtp_calib_cache.json (struct defaults as fallback).
    if (auto grid = parse_mtp_verify_latencies(settings.text("mtp-verify-latencies")); !grid.empty())
        out.hw.verify_latencies = std::move(grid);
    out.alpha = (float)settings.number("mtp-alpha");
    out.beta = (float)settings.number("mtp-beta");
    out.bias = (float)settings.number("mtp-bias");

    if (!use_mtp || !settings.on("mtp-calib")) return out;

    uint64_t faf_h = 0, fsize = 0;
    int64_t fmtime = 0;
    const std::string fp = compute_weights_fingerprint(
        weights, cfg.model_id, draft_head_bits, calib_vocab_key, gdn_precision, &faf_h, &fsize, &fmtime,
        grouped_min_tokens);
    const MtpCalibPaths calib_paths = resolve_mtp_calib_paths(settings, weights);
    std::string cache_path = calib_paths.primary_write;
    const std::string &primary_cache_path = calib_paths.primary_write;
    const std::string &fallback_cache_path = calib_paths.fallback_write;
    const std::vector<std::string> &cache_read_candidates = calib_paths.read_candidates;
    std::optional<MtpCalibratedProfile> cached_prof;
    if (settings.on("mtp-calib-cache")) {
        for (const std::string &cand : cache_read_candidates) {
            cached_prof = load_cached_profile(cand, fp);
            if (cached_prof) break;
        }
    }
    if (cached_prof) {
        slog(LogLevel::Debug,
             "startup: [MTP_CALIB] loaded cached profile %s (draft=%.2f ms, solo_v[1]=%.2f ms, solo_v[4]=%.2f ms, "
             "batch_v[4]=%.2f ms, batch_v[16]=%.2f ms, alpha=%.2f, beta=%.3f, bias=%.2f)",
             fp.substr(0, 12).c_str(), cached_prof->hw.draft_step_ms, cached_prof->hw.solo_verify_latencies[1],
             cached_prof->hw.solo_verify_latencies[4], cached_prof->hw.verify_latencies[4],
             cached_prof->hw.verify_latencies[16], cached_prof->acceptance.alpha, cached_prof->acceptance.beta,
             cached_prof->acceptance.bias);
        out.hw = cached_prof->hw;
        out.alpha = cached_prof->acceptance.alpha;
        out.beta = cached_prof->acceptance.beta;
        out.bias = cached_prof->acceptance.bias;
        return out;
    }
    // Fail fast BEFORE spending time on GPU calibration if cache persistence is enabled and unwritable.
    if (settings.on("mtp-calib-cache")) {
        cache_path = select_writable_calibration_path(primary_cache_path, fallback_cache_path, "MTP calibration");
    }

    slog(LogLevel::Info, "startup: MTP calibration profile %s not cached: calibrating on the hardware",
         fp.substr(0, 12).c_str());
    bool calib_ok = false;
    try {
        backend.forward_rows({100}, 1, false, 0);

        std::vector<float> draft_times;
        for (int t = 0; t < 2; ++t) backend.forward_mtp_top2(100, 0);
        for (int t = 0; t < 5; ++t) {
            const auto t0 = std::chrono::steady_clock::now();
            backend.forward_mtp_top2(100, 0);
            draft_times.push_back(
                (float)std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        const float meas_draft_ms = compute_median(draft_times);
        if (meas_draft_ms > 0.1f && meas_draft_ms < 50.0f) out.hw.draft_step_ms = meas_draft_ms;

        if (total_slots >= 2) {
            std::vector<LmBackend::MtpDraftRun> batch_runs;
            for (int s = 0; s < total_slots; ++s) batch_runs.push_back({s, 100 + s, 0});
            std::vector<float> b_times;
            for (int t = 0; t < 2; ++t) backend.forward_mtp_top2_batch(batch_runs);
            for (int t = 0; t < 5; ++t) {
                const auto t0 = std::chrono::steady_clock::now();
                backend.forward_mtp_top2_batch(batch_runs);
                b_times.push_back(
                    (float)std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            const float meas_b_draft_ms = compute_median(b_times);
            if (meas_b_draft_ms > 0.1f && meas_b_draft_ms < 50.0f) out.hw.draft_batch_step_ms = meas_b_draft_ms;
        } else {
            out.hw.draft_batch_step_ms = out.hw.draft_step_ms;
        }

        const std::string calib_text =
            "Write a robust, production-ready asynchronous task execution DAG in Python 3.12 using asyncio. "
            "Tasks are nodes with dependencies; each task has an async execute() method and a timeout. "
            "State and prove the Riemann-Lebesgue Lemma for functions in L1(R) using step functions. "
            "Explain the exact mechanical walk of a 4-level x86_64 page table lookup from VA to PA. "
            "Проанализируйте следующий фрагмент технического текста: The zero-copy Unified Memory "
            "Architecture exposes concurrent lock contention across HSA queue ringbuffers. "
            "Evaluate whether any tool call is warranted: execute_database_drop. "
            "Deficit Round Robin fairness between prefill and decode passes on AMD Strix Halo.";
        const std::vector<int32_t> calib_all = tok.encode(calib_text);
        FAF_CHECK(calib_all.size() >= 128, "Calibration corpus too short: ", calib_all.size());

        if (total_slots >= 4) {
            for (int s = 0; s < 4; ++s) {
                std::vector<int32_t> ptok(calib_all.begin() + s * 16, calib_all.begin() + (s + 1) * 16 + 48);
                backend.forward_rows(s, ptok, 1, false, 0);
            }
        } else {
            std::vector<int32_t> ptok(calib_all.begin(), calib_all.begin() + 64);
            backend.forward_rows(0, ptok, 1, false, 0);
        }

        const int64_t cal_valid = std::min<int64_t>((int64_t)tok.size(), vocab_size);
        std::vector<float> solo_grid(17, 0.0f);
        for (int k = 1; k <= 16; ++k) {
            std::vector<int32_t> test_ids(calib_all.begin(), calib_all.begin() + k);
            std::vector<LmBackend::VerifyRun> runs = {{0, test_ids, nullptr}};
            backend.verify_batch(runs, cal_cands, cal_valid);
            backend.drop_verify(0);
            std::vector<float> k_times;
            for (int t = 0; t < 5; ++t) {
                const auto t0 = std::chrono::steady_clock::now();
                backend.verify_batch(runs, cal_cands, cal_valid);
                const double ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                backend.drop_verify(0);
                k_times.push_back((float)ms);
            }
            solo_grid[k] = compute_median(k_times);
        }
        for (size_t k = 2; k < solo_grid.size(); ++k) {
            if (solo_grid[k] <= solo_grid[k - 1]) solo_grid[k] = solo_grid[k - 1] + 0.5f;
        }
        out.hw.solo_verify_latencies = solo_grid;
        out.hw.verify_base_ms = solo_grid[1];

        const std::vector<int> kNodes = {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24};
        // The calibration grid goes up to 24, but a packed Mistral 5 verify can serve at most 16 rows.
        const int max_rows = static_cast<int>(std::min<int64_t>(kNodes.back(), backend.max_verify_rows()));
        std::map<int, float> node_latencies;
        for (int k : kNodes) {
            if (k > max_rows) break;
            std::vector<LmBackend::VerifyRun> runs;
            if (total_slots >= 4 && k >= 4) {
                const int base_r = k / 4, rem = k % 4;
                size_t offset = 0;
                for (int s = 0; s < 4; ++s) {
                    const int count = base_r + (s < rem ? 1 : 0);
                    if (count > 0) {
                        std::vector<int32_t> slot_ids(calib_all.begin() + offset, calib_all.begin() + offset + count);
                        runs.push_back({s, slot_ids, nullptr});
                        offset += count;
                    }
                }
            } else if (total_slots >= 4) {
                for (int s = 0; s < k; ++s) runs.push_back({s, {calib_all[s * 10]}, nullptr});
            } else {
                std::vector<int32_t> test_ids(calib_all.begin(), calib_all.begin() + k);
                runs.push_back({0, test_ids, nullptr});
            }
            backend.verify_batch(runs, cal_cands, cal_valid);
            for (const auto &r : runs) backend.drop_verify(r.seq);
            std::vector<float> k_times;
            for (int t = 0; t < 5; ++t) {
                const auto t0 = std::chrono::steady_clock::now();
                backend.verify_batch(runs, cal_cands, cal_valid);
                const double ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                for (const auto &r : runs) backend.drop_verify(r.seq);
                k_times.push_back((float)ms);
            }
            node_latencies[k] = compute_median(k_times);
        }
        backend.reset();

        std::vector<float> verify_grid(25, 0.0f);
        for (size_t i = 0; i < node_latencies.size(); ++i) {
            const int n_curr = kNodes[i];
            float lat_curr = node_latencies[n_curr];
            if (i == 0) {
                verify_grid[n_curr] = lat_curr;
            } else {
                const int n_prev = kNodes[i - 1];
                const float lat_prev = verify_grid[n_prev];
                if (lat_curr <= lat_prev) lat_curr = lat_prev + 0.5f;
                for (int j = n_prev + 1; j <= n_curr; ++j) {
                    const float frac = (float)(j - n_prev) / (float)(n_curr - n_prev);
                    verify_grid[j] = lat_prev + frac * (lat_curr - lat_prev);
                }
            }
        }
        const int last = node_latencies.rbegin()->first;
        if (last > 4 && verify_grid[1] > 1.0f) {
            // Preserve the cache format. Extend the cost curve only beyond the scheduler's row budget.
            out.hw.verify_step_ms = std::max(0.1f, (verify_grid[last] - verify_grid[4]) / (last - 4));
            for (int k = last + 1; k <= 24; ++k)
                verify_grid[k] = verify_grid[last] + (k - last) * out.hw.verify_step_ms;
            out.hw.verify_latencies = verify_grid;
        }
        slog(LogLevel::Debug,
             "startup: [MTP_CALIB] live calibration done: draft(1)=%.2f ms, draft(%d)=%.2f ms, solo_v[1]=%.2f ms, "
             "solo_v[4]=%.2f ms, batch_v[4]=%.2f ms, batch_v[%d]=%.2f ms",
             out.hw.draft_step_ms, (int)total_slots, out.hw.draft_batch_step_ms, out.hw.solo_verify_latencies[1],
             out.hw.solo_verify_latencies[4], out.hw.verify_latencies[4], last, out.hw.verify_latencies[last]);
        calib_ok = true;
    } catch (const std::exception &ex) {
        slog(LogLevel::Warning,
             "startup: [MTP_CALIB] live calibration failed (%s); using baseline for this run without caching it",
             ex.what());
        backend.reset();
    }

    if (calib_ok && settings.on("mtp-calib-cache")) {
        MtpCalibratedProfile p_save;
        p_save.fingerprint = fp;
        p_save.model_id = cfg.model_id;
        p_save.weights_path = weights;
        p_save.weights_strix_hash = faf_h;
        p_save.weights_size = fsize;
        p_save.weights_mtime = fmtime;
        p_save.draft_head_bits = draft_head_bits;
        p_save.mtp_vocab_filter = calib_vocab_key;
        p_save.gdn_precision = gdn_precision;
        p_save.grouped_min_tokens = grouped_min_tokens;
        p_save.hw = out.hw;
        p_save.acceptance.alpha = out.alpha;
        p_save.acceptance.beta = out.beta;
        p_save.acceptance.bias = out.bias;
        p_save.acceptance.sample_count = 0;
        FAF_CHECK(save_cached_profile(cache_path, p_save),
                  "startup: [MTP_CALIB] failed to save calibrated profile to '", cache_path,
                  "'. Check disk space and write permissions (or pass --mtp-calib-cache off).");
        slog(LogLevel::Debug, "startup: [MTP_CALIB] saved calibrated profile to %s", cache_path.c_str());
    }
    return out;
}

AblitSpec load_startup_ablit_spec(const ServerSettings &settings, const std::string &preset_name,
                                  std::string &out_label) {
    const std::string spec_opt = settings.text("uncensor-spec");
    if (spec_opt == "builtin") {
        out_label = "builtin:" + preset_name;
        return load_builtin_ablit_spec(preset_name);
    }
    out_label = spec_opt;
    return load_ablit_spec(spec_opt);
}

template <typename ModelT, typename BackendT, int64_t GroupedMinTokens>
int run_with_arch(const ServerSettings &settings, const std::string &weights, const std::string &ngram,
                  const std::string &tokenizer) {
    ServerConfig cfg;
    cfg.host = settings.text("host");
    cfg.port = (int)settings.integer("port");
    cfg.request_read_timeout_s = (int)settings.integer("request-read-timeout-s");
    constexpr bool is_qwen4_moe = std::is_same_v<ModelT, Qwen4MoeModel>;
    constexpr bool is_qwen35_moe = std::is_same_v<ModelT, Qwen35MoeModel>;
    cfg.model_id = settings.setting("model-id").source == "default"
                       ? (is_qwen35_moe ? "minicpm-o-5.5" : (is_qwen4_moe ? "qwen4-35b-a3b" : "qwen3.8-flash-next"))
                       : settings.text("model-id");
    cfg.model_aliases = settings.text("model-aliases");
    cfg.uncensor_model_id = cfg.model_id + "-ablit";
    cfg.api_key = settings.text("api-key");
    const int64_t slot_capacity = settings.integer("slot-capacity");
    const int64_t total_capacity = settings.integer("total-capacity");
    const int64_t total_slots = settings.integer("total-slots");
    if (total_capacity > 0) {
        FAF_CHECK(slot_capacity <= total_capacity,
                    "startup: slot-capacity (", slot_capacity, ") cannot exceed total-capacity (", total_capacity, ")");
    }
    const int64_t chunk = settings.integer("chunk");
    const int64_t chunk_shared = settings.integer("chunk-shared");
    const float yarn_factor = (float)settings.number("rope-yarn-factor");
    const std::string cache_dir = settings.text("prompt-cache-dir");
    const std::string prompt_cache_mode = settings.text("prompt-cache");
    FAF_CHECK(prompt_cache_mode == "on" || prompt_cache_mode == "ram" || prompt_cache_mode == "off",
                "faf-server: --prompt-cache '", prompt_cache_mode, "', expected on, ram or off");
    const bool prompt_cache_ram_only = (prompt_cache_mode == "ram");
    const int64_t cache_gib = prompt_cache_mode == "on" ? settings.integer("prompt-cache-gib") : 0;
    const bool use_prompt_cache = prompt_cache_ram_only || cache_gib > 0;
    PromptCache::Options cache_opts;
    cache_opts.disk = !prompt_cache_ram_only;
    cache_opts.ram_margin = (uint64_t)settings.integer("prompt-cache-ram-margin-gib") << 30;
    cache_opts.idle_seconds = settings.number("prompt-cache-idle-s");
    cache_opts.write_gib_per_hour = settings.number("prompt-cache-write-gib-per-hour");
    cache_opts.checkpoints_per_chain = (int)settings.integer("prompt-cache-checkpoints");
    cache_opts.delta_max_tokens = settings.integer("prompt-cache-delta-max-tokens");
    cache_opts.disk_free_margin = (uint64_t)settings.integer("prompt-cache-disk-free-gib") << 30;
    PrecisionOptions precision;
    precision.gdn = kernels::DrPrecision::Exact;
    precision.attention = kernels::AttnPrecision::Exact;
    const KvFormat kv_format = parse_kv_format(settings.text("kv-cache"));  // an unknown value fails startup
    cfg.chat_template = (is_qwen4_moe || is_qwen35_moe) ? ChatTemplate::Qwen4 : ChatTemplate::FlashNext;
    const bool use_mtp = settings.on("mtp");
    const bool draft_head_2stage = settings.on("draft-head-2stage");
    const bool lm_head_2stage = settings.on("lm-head-2stage");
    const std::string lm_head_mode = [&]() -> std::string {
        if (!lm_head_2stage) return "full";
        const char *e = std::getenv("FAF_LM_HEAD_MODE");
        if (!e || !e[0] || std::strcmp(e, "rabitq") == 0) return "rabitq";
        if (std::strcmp(e, "full") == 0) return "full";
        FAF_CHECK(false, "faf-server: unknown FAF_LM_HEAD_MODE='", e, "' (expected rabitq or full)");
        return "rabitq";
    }();
    const bool want_lm_rq_mode = (lm_head_mode == "rabitq");
    const int64_t mtp_draft = settings.integer("mtp-draft");
    const float mtp_margin = (float)settings.number("mtp-margin");
    const std::string mtp_gate_rule = settings.text("mtp-gate-rule");
    const std::string sampled_gate = settings.text("sampled-gate");
    const std::string mtp_lut_mode = settings.text("mtp-lut-mode");
    FAF_CHECK(mtp_lut_mode == "auto" || mtp_lut_mode == "static",
                "faf-server: --mtp-lut-mode '", mtp_lut_mode, "', expected auto or static");
    const std::string mtp_speculative = settings.text("mtp-speculative");
    FAF_CHECK(mtp_speculative == "auto" || mtp_speculative == "on" || mtp_speculative == "off",
                "faf-server: --mtp-speculative '", mtp_speculative, "', expected auto, on or off");
    const float mtp_lut_step_penalty = (float)settings.number("mtp-lut-step-penalty");
    const float mtp_ema_decay = (float)settings.number("mtp-ema-decay");
    const bool ngram_in_ram = settings.on("ngram-in-ram");
    const int64_t ngram_cache_rows = ngram_in_ram ? 0 : settings.integer("ngram-cache-rows");
    const std::string capture_dir = settings.text("capture-dir");  // empty: no capture
    const bool think_nudge = settings.on("think-nudge");
    const bool tool_loop_guard = settings.on("tool-loop-guard");
    const bool think_loop_abort = settings.on("think-loop-abort");
    const bool think_end_guard = settings.on("think-end-guard");
    const bool text_end_guard = settings.on("text-end-guard");
    const bool literal_tags =
        settings.auto_on("literal-tags", literal_tags_default(std::is_same_v<ModelT, Qwen4MoeModel> || std::is_same_v<ModelT, Qwen35MoeModel>));
    const bool think_close_on_call = settings.on("think-close-on-call");
    ThinkWatch::Policy nudge_policy;
    nudge_policy.rate = settings.number("think-nudge-rate");
    nudge_policy.min_tokens = settings.integer("think-nudge-min-tokens");
    const std::string nudge_wording = settings.text("think-nudge-wording");
    think_nudge1_text(nudge_wording);  // an unknown wording fails startup, naming the choices
    cfg.thinking_default = settings.on("thinking");
    cfg.thinking_cap = settings.integer("thinking-cap");
    cfg.thinking_cap_grace = settings.integer("thinking-cap-grace");
    if (cfg.thinking_cap > 0)
        slog(LogLevel::Debug, "startup: thinking capped at %lld tokens (then up to %lld more to a sentence end)",
             (long long)cfg.thinking_cap, (long long)cfg.thinking_cap_grace);
    cfg.defaults = sampling_defaults(settings, kQwenSampling);
    const Tokenizer tok(tokenizer);
    slog(LogLevel::Debug, "startup: tokenizer %s (%d tokens)", tokenizer.c_str(), tok.size());

    // Early validation: check MTP vocabulary filter before loading weights (~50 s)
    const std::string vocab_filter_spec_raw = settings.text("mtp-vocab-filter");
    const vocab_filter::FilterSpec filter_spec = vocab_filter::parse_filter(vocab_filter_spec_raw);
    const bool is_filtered = !vocab_filter::is_all(filter_spec);

    // Uncensor spec: always loaded so <model-id> and <model-id>-ablit are both served from one weight load.
    const std::string uncensor_preset =
        (std::is_same_v<ModelT, Qwen4MoeModel> || std::is_same_v<ModelT, Qwen35MoeModel>) ? "qwen4-35b-a3b-uncensor" : "qwen-uncensor-think";
    std::string uncensor_spec_path;
    AblitSpec ablit_spec;
    const ConfigSetting &uncensor_opt = settings.setting("uncensor-spec");
    const auto sibling_spec = std::filesystem::path(weights).parent_path() / "uncensor_spec.json";
    std::error_code sibling_ec;
    if (is_qwen35_moe && uncensor_opt.source == "default" &&
        std::filesystem::is_regular_file(sibling_spec, sibling_ec)) {
        uncensor_spec_path = sibling_spec.string();
        ablit_spec = load_ablit_spec(uncensor_spec_path);
    } else {
        ablit_spec = load_startup_ablit_spec(settings, uncensor_preset, uncensor_spec_path);
    }
    FAF_CHECK(ablit_spec.rank == 1,
              "faf-server: uncensor on qwen only supports rank-1 direction (got rank=", ablit_spec.rank,
              ") in '", uncensor_spec_path, "'");

    // Unified PEFT LoRA (--lora / --lora-scale; --lm-head-lora / --lm-head-lora-scale are deprecated aliases):
    // read and validated before loading weights.
    const std::string lora_path = settings.text("lora");  // empty: off
    const double lora_strength = settings.number("lora-scale");
    std::optional<LoraAdapter> full_lora;
    uint64_t lora_est_device_bytes = 0;
    uint64_t lora_est_host_bytes = 0;
    uint64_t lora_est_scratch_bytes = 0;
    if (!lora_path.empty()) {
        LoraAdapter adapter = load_lora(lora_path, lora_strength);
        if (!adapter.is_noop()) {
            lora_est_host_bytes = adapter.host_bytes();
            lora_est_device_bytes = adapter.estimated_device_bytes();
            lora_est_scratch_bytes = adapter.estimated_scratch_bytes(chunk, total_slots);
        }
        full_lora = std::move(adapter);
    }

    // Vision: path to vision.faf / vision.strixw, legacy "on" (sibling of --weights), or "off".
    // Preprocessor values come from preprocessor_config.json next to the tokenizer.
    const std::string vision_val = settings.text("vision");
    const bool vision = !vision_val.empty();
    const std::string vision_weights = [&] {
        if (!vision) return std::string();
        if (vision_val != "on") return vision_val;
        const size_t slash = weights.rfind('/');
        FAF_CHECK(slash != std::string::npos && slash > 0, "faf-server: --weights '", weights,
                    "' is not a plain path - can't find sibling vision.faf or vision.strixw");
        const std::string dir = weights.substr(0, slash);
        if (std::filesystem::exists(dir + "/vision.faf")) return dir + "/vision.faf";
        return dir + "/vision.strixw";
    }();
    // Before the ~30 s weight load: a missing tower file is a setup mistake, named with both ways out.
    if (vision) {
        const size_t ts = tokenizer.rfind('/');
        const std::string pp = ts == std::string::npos ? std::string("preprocessor_config.json")
                                                       : tokenizer.substr(0, ts) + "/preprocessor_config.json";
        for (const std::string &need : {vision_weights, pp})
            FAF_CHECK(std::filesystem::is_regular_file(need), "faf-server: vision is enabled but ", need,
                        " is missing - download it from the weights repo, check the vision path, or set vision = off");
    }
    // Early fail-fast before weight/table loading if ngram-in-ram = on cannot possibly fit in available RAM.
    if (ngram_in_ram && std::filesystem::is_regular_file(ngram)) {
        const NgramTableFile hdr(ngram);
        const uint64_t table_bytes = (uint64_t)hdr.info().rows * (uint64_t)hdr.info().row_bytes();
        const uint64_t aligned_bytes = NgramTableRows::align_table_bytes(table_bytes);
        const uint64_t avail = proc_mem_available();
        const uint64_t need = aligned_bytes + kLowMemoryFloor;
        if (avail < need) {
            slog(LogLevel::Error,
                 "fatal: ngram-in-ram = on requires %.2f GiB (table) + %.1f GiB (floor) = %.2f GiB, "
                 "but only %.2f GiB MemAvailable before loading weights. Set ngram-in-ram = off or free memory.",
                 (double)aligned_bytes / (double)(1ull << 30), (double)kLowMemoryFloor / (double)(1ull << 30),
                 (double)need / (double)(1ull << 30), (double)avail / (double)(1ull << 30));
            std::fflush(nullptr);
            return kExitLowMemory;
        }
    }
    // Fail fast BEFORE loading 50-70 GiB weights / allocating KV if any enabled disk cache is missing/unwritable.
    if (use_prompt_cache && !prompt_cache_ram_only) PromptCache::probe_dir_writable(cache_dir);
    if (use_mtp) preflight_mtp_calib_writable(settings, weights);
    constexpr int64_t kLmPcaRankEarly = 1024;
    if ((use_mtp && draft_head_2stage) || want_lm_rq_mode) {
        const ActPcaTemplate pca_tmpl = (is_qwen4_moe || is_qwen35_moe) ? ActPcaTemplate::Qwen4 : ActPcaTemplate::Qwen38;
        preflight_act_pca_writable_if_missing(resolve_act_pca_paths(weights, cfg.model_id, pca_tmpl), kLmPcaRankEarly);
    }
    ModelT model(weights, ngram, kernels::Act::BF16, /*allow_truncated=*/false, ngram_cache_rows, yarn_factor,
                 vision_weights, ngram_in_ram);
    if (model.has_ngram_rows()) {
        if (const NgramTableRows *nt = dynamic_cast<const NgramTableRows *>(&model.ngram_rows()); nt && nt->in_ram()) {
            slog(LogLevel::Info,
                 "startup: PLE table resident: %.2f GiB loaded in %.2f s (ngram-in-ram = on, thp = madvise, mlock = %s)",
                 (double)nt->resident_bytes() / (double)(1ull << 30), nt->load_seconds(),
                 nt->mlock_ok() ? "ok" : "warn");
            if (!nt->mlock_ok()) {
                slog(LogLevel::Warning,
                     "startup: mlock() for resident PLE table returned errno %d (%s); continuing unlocked",
                     nt->mlock_errno(), std::strerror(nt->mlock_errno()));
            }
        }
    }
    if (yarn_factor > 1.0f)
        slog(LogLevel::Debug, "startup: YaRN factor %g: %lld positions (%lld trained), cos/sin factor %.4f",
             (double)yarn_factor, (long long)model.dims().max_positions(), (long long)model.dims().trained_positions,
             (double)model.rope_scale());
    if (full_lora) {
        const auto &D = model.dims();
        if constexpr (!is_qwen35_moe) {
            const LoraModelSpec lspec = make_qwen4_lora_spec(
                weights, is_qwen4_moe ? "qwen4moe" : "qwen4exp", D.d, D.vocab, D.layers, D.is_attention,
                model.shared_separate(), D.gk, D.gv, D.conv_c, D.gz, D.hq, D.hkv, D.hd, D.idx_h, D.idx_d, D.inter);
            full_lora->check_model(lspec);
        } else {
            FAF_FAIL("faf-server: LoRA for qwen35moe is not yet wired in Phase 1");
        }
    }
    // MTP drafts score a compact / Q4 copy of the draft vocabulary's LM head rows (or two-stage Act-PCA built
    // below once Qwen4ExpSession is ready for calibration if cached file is absent).
    std::vector<int32_t> compact_ids;
    int64_t eu_ascii_boundary = 0;
    const bool want_draft_2s = use_mtp && model.has_mtp() && draft_head_2stage && model.lm_head().bits == 8;
    const bool want_lm_rq = want_lm_rq_mode && model.lm_head().bits == 8;
    if (use_mtp && model.has_mtp()) {
        const auto t0 = std::chrono::steady_clock::now();
        if (is_filtered) {
            const int64_t max_v = std::min((int64_t)tok.size(), model.dims().vocab);
            compact_ids = vocab_filter::filter_vocabulary(tok, filter_spec, max_v, &eu_ascii_boundary);
            if (!want_draft_2s) {
                model.make_draft_head(compact_ids);
                const double dur_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                slog(LogLevel::Debug,
                     "startup: MTP draft head: compact Q%d filter '%s' retained %lld / %lld tokens (%.1f%%), %.1f MB, "
                     "eu_ascii_start=%lld, made in %.2f s",
                     model.draft_head().bits, filter_spec.canonical.c_str(), (long long)compact_ids.size(),
                     (long long)model.dims().vocab, 100.0 * (double)compact_ids.size() / (double)model.dims().vocab,
                     (double)model.draft_head_bytes() / 1e6, (long long)eu_ascii_boundary, dur_s);
            }
        } else if (!want_draft_2s) {
            slog(LogLevel::Debug, "startup: MTP draft head: using loaded Q%d LM head directly", model.lm_head().bits);
            slog(LogLevel::Warning,
                 "startup: WARNING: --mtp-vocab-filter is set to 'all' (full %lld-token Q%d draft head): "
                 "MTP drafting will be slower and you are losing decode tok/s. "
                 "Read docs/CONFIGURATION.md and configure a filter for your languages (e.g. 'en', 'en+ru', 'en+eu', 'en+ja').",
                 (long long)model.dims().vocab, model.lm_head().bits);
        }
    }
    std::unique_ptr<vision::ServedVision> served_vision;
    if (vision) {
        FAF_CHECK(model.has_vision(), "faf-server: vision is enabled but the model loaded without a tower");
        const size_t slash = tokenizer.rfind('/');
        FAF_CHECK(slash != std::string::npos && slash > 0, "faf-server: --tokenizer '", tokenizer,
                    "' is not a plain path - can't find the checkpoint's config files");
        served_vision = std::make_unique<vision::ServedVision>(vision::load_vision_config(
            tokenizer.substr(0, slash) + "/preprocessor_config.json", tokenizer.substr(0, slash) + "/config.json",
            kernels::kMaxVisionSeq));
        // The runtime scatters the tower's merged rows at kVisionImageTokenId positions of the id stream; the
        // request path expands the checkpoint's own image_token_id. Two sources of truth - they must agree,
        // or every image forward fails later with a row-count message. Fail at startup naming both.
        FAF_CHECK(served_vision->image_token_id == kVisionImageTokenId,
                    "faf-server: config.json image_token_id = ", (int)served_vision->image_token_id,
                    ", but the runtime scatters merged image rows at id ", (int)kVisionImageTokenId,
                    " (runtime/qwen4exp.hpp kVisionImageTokenId) - this checkpoint's image token is not served");
        served_vision->vision_weights = vision_weights;
        cfg.vision = served_vision.get();
        cfg.vision_preprocess_limit = settings.integer("vision-preprocess-limit");
        slog(LogLevel::Debug, "startup: vision on - tower %s (image_token_id %d, resize clamp %lld patches, "
                     "mean %.2f/%.2f/%.2f std %.2f/%.2f/%.2f), at most %lld image preprocesses at once",
             vision_weights.c_str(), (int)served_vision->image_token_id, (long long)served_vision->cfg.max_patches,
             served_vision->cfg.mean[0], served_vision->cfg.mean[1], served_vision->cfg.mean[2],
             served_vision->cfg.std[0], served_vision->cfg.std[1], served_vision->cfg.std[2],
             (long long)cfg.vision_preprocess_limit);
    }
    BackendT backend(model, slot_capacity, chunk, use_mtp, /*mtp_vocab=*/0, precision, kv_format, total_slots,
                     total_capacity);
    backend.set_draft_vocab_filter(filter_spec.canonical);
    backend.set_ablit(ablit_spec);
    backend.set_ablit_per_request(true);
    backend.set_ablit_enabled(false);
    slog(LogLevel::Debug, "startup: uncensor per-request (%s -> %s, hidden=%lld, layers=%zu)",
         cfg.uncensor_model_id.c_str(), uncensor_spec_path.c_str(),
         (long long)ablit_spec.hidden, ablit_spec.attn_w.size());
    slog(LogLevel::Debug, "startup: KV cache: statically pre-committed KvPagePool (%s pool tokens, max %s/slot, %lld slots)",
         fmt_n(total_capacity > 0 ? total_capacity : slot_capacity * total_slots).c_str(),
         fmt_n(slot_capacity).c_str(), (long long)total_slots);
    if (total_slots > 1)
        slog(LogLevel::Debug, "startup: %lld slots: %lld conversations at once, each at slot-capacity %s (total-capacity: %s)",
             (long long)total_slots, (long long)total_slots, fmt_n(slot_capacity).c_str(),
             total_capacity > 0 ? fmt_n(total_capacity).c_str() : "unconstrained");
    slog(LogLevel::Debug, "startup: KV cache: pure static flat pre-allocation (zero VMM overcommit, infinite uptime)");
    slog(LogLevel::Debug, "startup: precision %s%s", precision.describe().c_str(),
         precision.exact() ? "" : " (faster, less exact math than all-exact)");
    if (log_enabled(LogLevel::Debug)) {
        // Where the GPU memory went (all of it is system RAM here - the prompt cache's RAM tier gets what's left).
        const auto tally = GpuMemoryTally::snapshot();
        int64_t total = 0;
        for (const auto &c : tally) total += c.second;
        std::string top;
        for (size_t i = 0; i < tally.size(); ++i) {
            if (tally[i].second < (64ll << 20)) break;  // largest first: the rest is small
            char item[160];
            std::snprintf(item, sizeof item, "%s%s %.2f", i ? ", " : "", tally[i].first.c_str(),
                          (double)tally[i].second / (1ull << 30));
            top += item;
        }
        slog(LogLevel::Debug, "startup: GPU memory %.1f GiB in %zu buffer kinds; GiB per kind (>= 64 MiB): %s",
             (double)total / (1ull << 30), tally.size(), top.c_str());
    }
    std::string degraded;  // what the memory plan turned down (Engine::Options::degraded)
    bool mem_spares_off = false, mem_ram_tier_off = false;
    {
        // The startup memory check (serve/memory_plan.hpp, upstream issue #6): every GPU buffer is allocated now.
        int64_t gpu_total = 0;
        for (const auto &c : GpuMemoryTally::snapshot()) gpu_total += c.second;
        const NgramTableRows *table =
            model.has_ngram_rows() ? dynamic_cast<const NgramTableRows *>(&model.ngram_rows()) : nullptr;
        MemoryPlanInput mi;
        mi.adapt = parse_low_memory(settings.text("low-memory"));
        mi.mem_available = proc_mem_available();
        // Account for lm_head_rabitq weights + lazy workspace (~380-590 MiB) not yet allocated before plan_memory().
        if (want_lm_rq) {
            const int64_t n_pad = ((model.dims().vocab + 255) / 256) * 256;
            const int64_t sub_r = (is_qwen4_moe || is_qwen35_moe) ? 128 : 64;
            const size_t est_head = (size_t)n_pad * (size_t)(model.dims().d / 4 + sub_r + 40);
            const size_t est_ws = kernels::rabitq_workspace_bytes(
                kernels::kRabitqMaxBatchT, n_pad, model.dims().d, 6, kernels::kRabitqDefaultSurv0Cap,
                kernels::kRabitqDefaultSurv1Cap, kernels::kRabitqDefaultSurv2Cap, sub_r, 0);
            gpu_total += (int64_t)(est_head + est_ws);
        }
        mi.gpu_bytes = (uint64_t)gpu_total;
        mi.prompt_cache = use_prompt_cache;
        mi.ram_margin = cache_opts.ram_margin;
        mi.capacity = slot_capacity;
        mi.state_bytes = [&backend](int64_t n) { return backend.state_bytes_at(n); };
        mi.row_cache_rows = table ? table->cache_rows() : 0;
        mi.row_cache_row_bytes = table ? table->cache_bytes_per_row() : 0;
        mi.row_cache_min_rows = std::min<int64_t>(mi.row_cache_rows, NgramTableRows::kDefaultCacheRows);
        mi.ngram_in_ram = table && table->in_ram();
        mi.ngram_table_bytes = (table && table->in_ram()) ? table->resident_bytes() : 0;
        mi.ngram_table_preallocated = mi.ngram_in_ram;
        mi.slots = total_slots;
        mi.slot_bytes = backend.state_bytes_at(slot_capacity);
        mi.lora_device_bytes = lora_est_device_bytes;
        mi.lora_host_bytes = lora_est_host_bytes;
        mi.lora_scratch_bytes = lora_est_scratch_bytes;
        mi.lora_preallocated = false;
        const MemoryPlan plan = plan_memory(mi);
        for (const std::string &l : plan.info) slog(LogLevel::Debug, "%s", l.c_str());
        if (plan.refuse) {
            slog(LogLevel::Error, "fatal: %s", plan.refusal.c_str());
            std::fflush(nullptr);
            return kExitLowMemory;
        }
        for (const std::string &l : plan.warnings) slog(LogLevel::Warning, "startup: %s", l.c_str());
        if (plan.spares_off) cache_opts.max_spares = 0, cache_opts.prefault = false, mem_spares_off = true;
        if (plan.ram_tier_off) cache_opts.ram_tier = false, cache_opts.ram_margin = kLowMemoryFloor, mem_ram_tier_off = true;
        if (table && plan.row_cache_rows != table->cache_rows()) {
            table->resize_cache(plan.row_cache_rows);
            slog(LogLevel::Info, "startup: memory: MemAvailable %.1f GiB after the row cache shrink",
                 (double)proc_mem_available() / (1ull << 30));
        }
        cache_opts.status_note = plan.status;
        degraded = plan.status;
    }
    std::vector<uint16_t> e_bf16;
    if (want_draft_2s || want_lm_rq) {
        constexpr int64_t kDraftPcaRank = 512;
        constexpr int64_t kLmPcaRank = 1024;
        const ActPcaTemplate pca_tmpl = (is_qwen4_moe || is_qwen35_moe) ? ActPcaTemplate::Qwen4 : ActPcaTemplate::Qwen38;
        const std::vector<std::string> cal_docs = default_act_pca_calibration_docs(pca_tmpl);
        const auto t_2s0 = std::chrono::steady_clock::now();
        const ActPcaPaths pca_paths = resolve_act_pca_paths(weights, cfg.model_id, pca_tmpl);
        bool pca_hit = false;
        for (const std::string &cand : pca_paths.read_candidates) {
            if (load_act_pca_cache(cand, pca_paths.fp, kLmPcaRank, model.dims().d, e_bf16)) {
                pca_hit = true;
                break;
            }
        }
        if (!pca_hit) {
            const std::string pca_save_path =
                select_writable_calibration_path(pca_paths.primary_write, pca_paths.fallback_write, "Act-PCA (SPCA v3)");
            std::vector<uint16_t> u_cal;
            for (size_t di = 0; di < cal_docs.size(); ++di) {
                const std::vector<int32_t> cal_ids = tok.encode(cal_docs[di]);
                const int mtp_steps = (di == 0 && use_mtp && model.has_mtp()) ? 64 : 0;
                const std::vector<uint16_t> ud = backend.session().capture_calibration_hidden_states(cal_ids, mtp_steps);
                u_cal.insert(u_cal.end(), ud.begin(), ud.end());
            }
            const int64_t n_cal = (int64_t)u_cal.size() / model.dims().d;
            e_bf16 = compute_act_pca_basis_bf16(u_cal.data(), n_cal, model.dims().d, kLmPcaRank);
            FAF_CHECK(save_act_pca_cache(pca_save_path, pca_paths.fp, kLmPcaRank, model.dims().d, e_bf16),
                      "startup: failed to save Act-PCA cache (SPCA v3) to '", pca_save_path,
                      "'. Check disk space and write permissions.");
            slog(LogLevel::Debug, "startup: Act-PCA basis R=%lld (SPCA v3) computed from %lld hidden states and cached to %s",
                 (long long)kLmPcaRank, (long long)n_cal, pca_save_path.c_str());
        }
        if (want_draft_2s) {
            std::vector<uint16_t> e_draft(e_bf16.begin(), e_bf16.begin() + (ptrdiff_t)(kDraftPcaRank * model.dims().d));
            model.make_draft_head_2s(e_draft, kDraftPcaRank, compact_ids, /*M_cand=*/512, /*cap=*/1024, /*threads=*/16);
            const double dur_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_2s0).count();
            slog(LogLevel::Debug,
                 "startup: MTP draft head: two-stage Act-PCA (R=%lld, M=512, exact Q8 gather) filter '%s' "
                 "retained %lld / %lld tokens (%.1f%%), %.1f MB, %s in %.2f s",
                 (long long)kDraftPcaRank, filter_spec.canonical.c_str(), (long long)model.draft_head_2s().V,
                 (long long)model.dims().vocab, 100.0 * (double)model.draft_head_2s().V / (double)model.dims().vocab,
                 (double)model.draft_head_2s_bytes() / 1e6, pca_hit ? "cache-hit" : "calibrated", dur_s);
        }
    }
    if (want_lm_rq) {
        kernels::RabitqHeadConfig rq_cfg;
        rq_cfg.prefix_dim = model.dims().d;  // P == K skips stage1_tail_kernel completely
        rq_cfg.x_bits = 6;
        rq_cfg.z = kernels::kRabitqDefaultZ;
        rq_cfg.use_mean = true;
        rq_cfg.mean_scale = 0.0f;
        if (const char *e = std::getenv("FAF_RABITQ_P"); e && e[0]) rq_cfg.prefix_dim = std::stoll(e);
        if (const char *e = std::getenv("FAF_RABITQ_XBITS"); e && e[0]) rq_cfg.x_bits = std::stoi(e);
        if (const char *e = std::getenv("FAF_RABITQ_Z"); e && e[0]) rq_cfg.z = std::stof(e);
        int64_t want_sub_r = (is_qwen4_moe || is_qwen35_moe) ? 128 : 64;
        if (const char *e = std::getenv("FAF_RABITQ_SUB_R"); e && e[0]) want_sub_r = std::stoll(e);
        if (want_sub_r > 0) {
            FAF_CHECK(want_sub_r <= 1024, "startup: FAF_RABITQ_SUB_R=", want_sub_r, " exceeds Act-PCA rank 1024");
            if (!e_bf16.empty()) {
                rq_cfg.sub_R = want_sub_r;
                if (const char *eh = std::getenv("FAF_RABITQ_SUB_HI"); eh && eh[0]) rq_cfg.sub_hi = std::stoll(eh);
                rq_cfg.sub_e_bf16 = e_bf16.data();
            } else {
                slog(LogLevel::Warning,
                     "startup: Act-PCA basis unavailable; building Split-RaBitQ with sub_R=0 (higher fallback rate expected)");
            }
        }
        const auto t_rq0 = std::chrono::steady_clock::now();
        model.make_lm_head_rabitq(rq_cfg, /*threads=*/16);
        const double rq_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_rq0).count();
        const auto &rq = model.lm_head_rabitq();
        slog(LogLevel::Info,
             "startup: verify LM head: Subspace-Deflated Split-RaBitQ (R=%lld [hi=%lld q8, lo=%lld q4], "
             "P=%lld, x_bits=%d, z=%.2f) %.1f MiB (prefix %.1f MiB), built in %.2f s",
             (long long)rq.sub_R, (long long)rq.sub_hi, (long long)rq.sub_lo, (long long)rq.P,
             rq.x_bits, rq.z, (double)rq.bytes / (1024.0 * 1024.0),
             (rq.N_pad * rq.P / 8.0) / (1024.0 * 1024.0), rq_s);
    }
    // The LM-head LoRA goes on here: after the Act-PCA calibration above (its forwards see the model without the
    // adapter, so the cached basis - and with it lm-head-lora = off - is what it was before the option existed)
    // and before the MTP calibration below (whose verify timings and acceptance fit are the adapter's own; the
    // key below gives each adapter and strength its profile and leaves the profiles without one valid).
    std::string lora_key;
    if (full_lora) {
        model.set_lora(*full_lora);
        if (full_lora->is_noop()) {
            slog(LogLevel::Info,
                 "startup: lora: lora-scale=0 -> validated '%s' (%zu modules), running as exact Bit-ID no-op",
                 full_lora->source.c_str(), full_lora->modules.size());
        } else {
            char fp[32];
            std::snprintf(fp, sizeof fp, "+lora_%016llx", (unsigned long long)full_lora->fingerprint);
            lora_key = fp;
            slog(LogLevel::Info,
                 "startup: lora source=%s base=%s rank=%lld modules=%zu hidden=%d lm_head=%d scale=%.6g strength=%.6g gpu=%.1fMB rabitq=%s mtp=frozen",
                 full_lora->source.c_str(), full_lora->base_model.empty() ? "-" : full_lora->base_model.c_str(),
                 (long long)full_lora->rank, full_lora->modules.size(),
                 full_lora->has_hidden_layers() ? 1 : 0, full_lora->has_lm_head() ? 1 : 0,
                 (double)full_lora->scale, lora_strength, (double)model.lora_bytes() / 1e6,
                 (model.has_lm_head_rabitq() && !model.has_lm_head_lora()) ? "on"
                     : (model.has_lm_head_rabitq() ? "bypassed" : "off"));
            if (full_lora->rounded > 0)
                slog(LogLevel::Warning,
                     "startup: lora: %lld of the adapter's values aren't BF16 values and were rounded to nearest "
                     "(largest change %g) - the delta is kept in BF16",
                     (long long)full_lora->rounded, (double)full_lora->max_rounding);
        }
        full_lora.reset();  // host copy released once uploaded to device
    }
    std::unique_ptr<PromptCache> cache;
    if (prompt_cache_ram_only) {
        cache = std::make_unique<PromptCache>("", 0, backend.state_fingerprint(), cache_opts);
        slog(LogLevel::Debug, "startup: prompt cache: RAM-only mode (zero disk I/O), margin %.0f GiB",
             (double)cache_opts.ram_margin / (1ull << 30));
    } else if (cache_gib > 0) {
        cache = std::make_unique<PromptCache>(cache_dir, (uint64_t)cache_gib << 30, backend.state_fingerprint(), cache_opts);
        const PromptCacheStats s = cache->stats();
        slog(LogLevel::Debug, "startup: prompt cache %s: %lld entries, %.1f of %lld GiB (%lld invalid dropped)",
             cache_dir.c_str(), (long long)s.entries, (double)s.bytes / (1ull << 30), (long long)cache_gib, (long long)s.invalid);
        const std::string idle_desc =
            cache_opts.idle_seconds <= 0 ? "idle write off (evict-only)"
                                         : "idle write after " + std::to_string((long long)cache_opts.idle_seconds) + " s";
        slog(LogLevel::Debug, "startup: prompt cache RAM tier: margin %.0f GiB, %s, budget %.0f GiB/h, "
             "disk free margin %.0f GiB", (double)cache_opts.ram_margin / (1ull << 30), idle_desc.c_str(),
             cache_opts.write_gib_per_hour, (double)cache_opts.disk_free_margin / (1ull << 30));
        // Disk space (logged only; whether low space should adapt too is open): the cap is reachable when the
        // filesystem's free space minus the free margin covers what the cache doesn't hold yet. Short of it, the cache
        // stays smaller (disk_room_locked's rule) - and with no room at all, nothing is written.
        const double gib = (double)(1ull << 30);
        const uint64_t free = cache->disk_free_now(), margin = cache_opts.disk_free_margin;
        const uint64_t cap = (uint64_t)cache_gib << 30, used = (uint64_t)s.bytes;
        const uint64_t usable = used + (free > margin ? free - margin : 0);  // what the cache can grow to
        if (usable >= cap)
            slog(LogLevel::Debug, "startup: disk: %.0f GiB free on the prompt cache's filesystem; the %lld GiB cap fits "
                 "(%.1f GiB used, %.0f GiB kept free)", free / gib, (long long)cache_gib, used / gib, margin / gib);
        else
            slog(LogLevel::Warning, "startup: WARNING: disk: %.0f GiB free on the prompt cache's filesystem (%s): the "
                 "cache can grow to %.1f GiB, not its %lld GiB cap (%.1f GiB used, %.0f GiB kept free by "
                 "prompt-cache-disk-free-gib)%s - fewer conversations survive a switch or a restart. Free disk space, or "
                 "lower prompt-cache-gib / prompt-cache-disk-free-gib", free / gib, cache_dir.c_str(), usable / gib,
                 (long long)cache_gib, used / gib, margin / gib,
                 free <= margin ? "; below the free margin: no entry is written" : "");
    }
    const std::string lm_rq_key = model.has_lm_head_rabitq()
                                      ? ("+rabitq_r" + std::to_string(model.lm_head_rabitq().sub_R) + "_p" +
                                         std::to_string(model.lm_head_rabitq().P) + "_xb" +
                                         std::to_string(model.lm_head_rabitq().x_bits))
                                      : "";
    const std::string calib_vocab_key =
        vocab_filter::cache_key(filter_spec, compact_ids) +
        (model.has_draft_head_2s() ? "+2s_r512_m512" : "") +
        lm_rq_key +
        ([] { const char *v = std::getenv("FAF_Q6_DENSE_KS1"); return !(v && v[0] == '0' && !v[1]); }()
             ? "+q6_dense_ks1"
             : "") +
        lora_key +
        "+solo16";  // the solo verify grid covers 1..16 rows (deeper MTP chains): older 1..12/1..8 caches recalibrate once

    const int draft_head_bits = (model.draft_head().bits > 0) ? model.draft_head().bits : model.lm_head().bits;
    const MtpCalibResult calib = calibrate_mtp_profile(
        settings, cfg, backend, tok, weights, draft_head_bits, model.dims().vocab,
        model.has_lm_head_rabitq(),
        calib_vocab_key, "exact", static_cast<int>(GroupedMinTokens), total_slots, use_mtp);
    const MtpHardwareProfile &hw_prof = calib.hw;
    const float eff_alpha = calib.alpha, eff_beta = calib.beta, eff_bias = calib.bias;

    Engine::Options eng_opts;
    eng_opts.cache = cache.get();
    eng_opts.mtp_hw_profile = hw_prof;
    eng_opts.mtp_alpha = eff_alpha;
    eng_opts.mtp_beta = eff_beta;
    eng_opts.mtp_bias = eff_bias;
    eng_opts.mtp_margin = mtp_margin;
    eng_opts.mtp_draft = mtp_draft;
    eng_opts.suffix_draft = settings.on("suffix-draft");
    eng_opts.suffix_draft_max = settings.integer("suffix-draft-max");
    eng_opts.suffix_min_match = (int)settings.integer("suffix-min-match");
    eng_opts.mtp_escalating_margin = settings.on("mtp-escalating-margin");
    eng_opts.mtp_margin_slope = (float)settings.number("mtp-margin-slope");
    eng_opts.set_mtp_gate_rule(mtp_gate_rule);
    eng_opts.set_sampled_gate(sampled_gate);
    eng_opts.set_mtp_lut_mode(mtp_lut_mode);
    eng_opts.set_mtp_speculative(mtp_speculative);
    eng_opts.mtp_lut_step_penalty = mtp_lut_step_penalty;
    eng_opts.mtp_ema_decay = mtp_ema_decay;
    slog(LogLevel::Debug, "startup: MTP gate rule greedy=%s, sampled=%s, lut_mode=%s (step_penalty=%.3f, ema_decay=%.2f)",
         eng_opts.mtp_gate_rule_str().c_str(), eng_opts.sampled_gate_str().c_str(),
         eng_opts.mtp_lut_mode_str().c_str(), eng_opts.mtp_lut_step_penalty, eng_opts.mtp_ema_decay);
    slog(LogLevel::Debug, "startup: MTP speculative sampling (T > 0): %s", eng_opts.mtp_speculative_str().c_str());
    eng_opts.think_nudge = think_nudge;
    eng_opts.tool_loop_guard = tool_loop_guard;
    eng_opts.think_loop_abort = think_loop_abort;
    eng_opts.think_nudge_policy = nudge_policy;
    eng_opts.think_nudge_wording = nudge_wording;
    eng_opts.think_end_guard = think_end_guard;
    eng_opts.text_end_guard = text_end_guard;
    eng_opts.literal_tags = literal_tags;
    eng_opts.think_close_on_call = think_close_on_call;
    eng_opts.qwen4_think_close = (cfg.chat_template == ChatTemplate::Qwen4);
    eng_opts.shared_chunk = chunk_shared;
    eng_opts.prefill_yield_batches = settings.integer("prefill-yield");
    eng_opts.prefix_index = settings.on("prefix-index");
    eng_opts.share_running_prefill = settings.on("share-running-prefill");
    eng_opts.degraded = degraded;
    slog(LogLevel::Info, "startup: think-block / tool-call guard %s, text guard %s, literal tags %s%s, think close before a call %s",
         think_end_guard ? "on" : "off", text_end_guard ? "on" : "off", literal_tags ? "on" : "off",
         settings.setting("literal-tags").value == "auto" ? " (auto)" : "", think_close_on_call ? "on" : "off");
    if (think_nudge)
        slog(LogLevel::Debug, "startup: thinking nudge on: %.0f%% self-copy over %lld tokens past %lld, wording %s",
             100.0 * nudge_policy.rate, (long long)nudge_policy.window, (long long)nudge_policy.min_tokens,
             nudge_wording.c_str());
    else
        slog(LogLevel::Debug, "startup: thinking nudge off");
    slog(LogLevel::Debug, "startup: thinking %s for requests that don't say", cfg.thinking_default ? "on" : "off");
    if (!capture_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(capture_dir, ec);
        FAF_CHECK(!ec, "--capture-dir ", capture_dir, ": ", ec.message());
        eng_opts.capture_dir = capture_dir;
        slog(LogLevel::Info, "startup: capturing every request's tokens and MTP steps to %s", capture_dir.c_str());
    }
    std::atomic<bool> gpu_fatal{false};
    HttpServer *server_ptr = nullptr;  // set before serving; on_fatal only runs once a request did
    eng_opts.on_fatal = [&](const std::string &) {
        gpu_fatal = true;
        if (server_ptr) server_ptr->stop();
    };
    const uint64_t qwen_slot_bytes = backend.state_bytes_at(slot_capacity);
    const std::string qwen_kv_name = kv_format_name(kv_format);
    const NgramTableRows *qwen_ngram_table =
        model.has_ngram_rows() ? dynamic_cast<const NgramTableRows *>(&model.ngram_rows()) : nullptr;
    const uint64_t qwen_ram_margin = cache_opts.ram_margin;
    cfg.memory_breakdown = [&model, qwen_ngram_table, qwen_ram_margin, qwen_slot_bytes, total_slots,
                            slot_capacity, total_capacity, qwen_kv_name, mem_spares_off, mem_ram_tier_off]() {
        return build_memory_breakdown((uint64_t)model.weights().data_bytes(), (uint64_t)model.lora_bytes(),
                                      qwen_ngram_table, qwen_ram_margin, qwen_slot_bytes, total_slots,
                                      slot_capacity, total_capacity, qwen_kv_name, mem_spares_off, mem_ram_tier_off);
    };
    Engine engine(backend, tok, eng_opts);
    HttpServer server(engine, tok, cfg);
    const int port = server.bind();
    server_ptr = &server;
    g_server = &server;
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    slog(LogLevel::Debug, "startup: %s", backend.describe().c_str());
    // The startup summary: what serves, in what memory, with which features, where. The detail behind each line -
    // every setting, the GPU memory per buffer kind, the memory plan, the draft heads, the calibration - is debug.
    // A log line never stops the server: a field that throws (a missing key, /proc unreadable) leaves a warning.
    if (log_enabled(LogLevel::Info)) try {
        const double gib = (double)(1ull << 30);
        const std::string layout = model.weights().file().summarize_layout();
        int64_t gpu_total = 0;
        for (const auto &c : GpuMemoryTally::snapshot()) gpu_total += c.second;
        slog(LogLevel::Info, "startup: model %s: %s, %lld layers, layout %s, %.1f GiB of weights loaded in %.1f s (%s)",
             cfg.model_id.c_str(), std::is_same_v<ModelT, Qwen35MoeModel> ? "qwen35moe" : (std::is_same_v<ModelT, Qwen4MoeModel> ? "qwen4moe" : "qwen4exp"),
             (long long)model.dims().layers, layout.c_str(),
             (double)model.weights().data_bytes() / gib, model.weights().load_seconds(), weights.c_str());
        const std::string total_cap = total_capacity > 0 ? ", total-capacity " + fmt_n(total_capacity) : std::string();
        slog(LogLevel::Info, "startup: memory: GPU %.1f GiB, MemAvailable %.1f GiB; KV %s, %lld slot%s x %s tokens%s, pre-committed; "
             "precision %s", (double)gpu_total / gib, (double)proc_mem_available() / gib, kv_format_name(kv_format),
             (long long)total_slots, total_slots == 1 ? "" : "s", fmt_n(slot_capacity).c_str(), total_cap.c_str(),
             precision.describe().c_str());
        const std::string mtp = use_mtp && model.has_mtp()
                                    ? "on (draft " + std::to_string((long long)mtp_draft) + ", vocab " +
                                          filter_spec.canonical + (model.has_draft_head_2s() ? ", two-stage head" : "") + ")"
                                    : std::string("off");
        std::string pc = "off";
        if (cache && prompt_cache_ram_only) {
            pc = "ram-only";
        } else if (cache) {
            const PromptCacheStats cs = cache->stats();
            char buf[96];
            std::snprintf(buf, sizeof buf, "on (%lld entries, %.1f of %lld GiB on disk)", (long long)cs.entries,
                          (double)cs.bytes / gib, (long long)cache_gib);
            pc = buf;
        }
        slog(LogLevel::Info, "startup: features: mtp %s, suffix-draft %s, vision %s, prompt-cache %s, thinking %s, ablit %s%s",
             mtp.c_str(), eng_opts.suffix_draft ? "on" : "off", vision ? "on" : "off", pc.c_str(),
             cfg.thinking_default ? "on" : "off", cfg.uncensor_model_id.c_str(),
             lora_key.empty() ? "" : ", lora on");
    } catch (const std::exception &e) {
        slog(LogLevel::Warning, "startup: summary incomplete: %s", e.what());
    }
    slog(LogLevel::Info, "startup: serving %s on %s:%d (log-level %s, log-format %s)", cfg.model_id.c_str(),
         cfg.host.c_str(), port, settings.text("log-level").c_str(), settings.text("log-format").c_str());
    server.serve();
    g_server = nullptr;
    if (gpu_fatal) {
        // No destructors past this point: the backend's would call HIP on the lost context (and may hang there). The
        // prompt cache is host memory only: its shutdown rule still writes the RAM entries before the exit.
        slog(LogLevel::Error, "fatal: the GPU context is lost (%s); exiting with status %d for a restart",
             engine.fatal_error().c_str(), kExitGpuFatal);
        cache.reset();
        std::fflush(nullptr);
        std::_Exit(kExitGpuFatal);
    }
    {
        const auto &gs = lm2s_guard_stats();
        const uint64_t chk = gs.rows_checked.load(std::memory_order_relaxed);
        if (chk > 0) {
            const uint64_t unc = gs.rows_uncovered.load(std::memory_order_relaxed);
            const uint64_t fb = gs.rows_fallback.load(std::memory_order_relaxed);
            slog(LogLevel::Info, "shutdown: lm2s guard checked=%llu uncovered=%llu fallback=%llu (%.2f%%)",
                 (unsigned long long)chk, (unsigned long long)unc, (unsigned long long)fb,
                 100.0 * (double)fb / (double)chk);
        }
    }
    slog(LogLevel::Info, "stopped");
    return 0;
}

int run_mistral5(const ServerSettings &settings, const std::string &weights, const std::string &tokenizer_in) {
    ServerConfig cfg;
    cfg.host = settings.text("host");
    cfg.port = (int)settings.integer("port");
    cfg.request_read_timeout_s = (int)settings.integer("request-read-timeout-s");
    cfg.model_id = settings.setting("model-id").source == "default" ? "mistral-5-nano" : settings.text("model-id");
    cfg.model_aliases = settings.text("model-aliases");
    cfg.uncensor_model_id = cfg.model_id + "-ablit";
    cfg.api_key = settings.text("api-key");
    const int64_t slot_capacity = settings.integer("slot-capacity");
    const int64_t total_capacity = settings.integer("total-capacity");
    const int64_t chunk = (settings.setting("chunk").source == "default") ? 16384 : settings.integer("chunk");
    const int64_t chunk_shared = settings.integer("chunk-shared");
    const int64_t total_slots = settings.integer("total-slots");
    if (total_capacity > 0) {
        FAF_CHECK(slot_capacity <= total_capacity,
                    "startup: slot-capacity (", slot_capacity, ") cannot exceed total-capacity (", total_capacity, ")");
    }
    const std::string cache_dir = settings.text("prompt-cache-dir");
    const std::string prompt_cache_mode = settings.text("prompt-cache");
    FAF_CHECK(prompt_cache_mode == "on" || prompt_cache_mode == "ram" || prompt_cache_mode == "off",
                "faf-server: --prompt-cache '", prompt_cache_mode, "', expected on, ram or off");
    const bool prompt_cache_ram_only = (prompt_cache_mode == "ram");
    const int64_t cache_gib = prompt_cache_mode == "on" ? settings.integer("prompt-cache-gib") : 0;
    const bool use_prompt_cache = prompt_cache_ram_only || cache_gib > 0;
    PromptCache::Options cache_opts;
    cache_opts.disk = !prompt_cache_ram_only;
    cache_opts.ram_margin = (uint64_t)settings.integer("prompt-cache-ram-margin-gib") << 30;
    cache_opts.idle_seconds = settings.number("prompt-cache-idle-s");
    cache_opts.write_gib_per_hour = settings.number("prompt-cache-write-gib-per-hour");
    cache_opts.checkpoints_per_chain = (int)settings.integer("prompt-cache-checkpoints");
    cache_opts.delta_max_tokens = settings.integer("prompt-cache-delta-max-tokens");
    cache_opts.disk_free_margin = (uint64_t)settings.integer("prompt-cache-disk-free-gib") << 30;

    std::string resolved_tok = tokenizer_in;
    if (!std::filesystem::is_regular_file(resolved_tok)) {
        const auto p_dir = std::filesystem::path(tokenizer_in).parent_path();
        const auto w_dir = std::filesystem::path(weights).parent_path();
        if (std::filesystem::is_regular_file(p_dir / "tekken.json")) resolved_tok = (p_dir / "tekken.json").string();
        else if (std::filesystem::is_regular_file(w_dir / "tekken.json")) resolved_tok = (w_dir / "tekken.json").string();
    }
    const Tokenizer tok(resolved_tok);
    slog(LogLevel::Debug, "startup: tokenizer %s (%d tokens, tekken=%s)", resolved_tok.c_str(), tok.size(),
         tok.is_tekken() ? "yes" : "no");

    cfg.chat_template = ChatTemplate::Mistral5;

    cfg.defaults = sampling_defaults(settings, kMistral5Sampling);

    cfg.thinking_default = settings.on("thinking");
    cfg.thinking_cap = settings.integer("thinking-cap");
    cfg.thinking_cap_grace = settings.integer("thinking-cap-grace");

    const std::string vision_val = settings.text("vision");
    std::string vision_weights;
    if (!vision_val.empty()) {
        if (vision_val != "on") {
            if (!std::filesystem::is_regular_file(vision_val)) {
                FAF_FAIL("faf-server: vision path ", vision_val, " is missing");
            }
            vision_weights = vision_val;
        } else {
            const std::filesystem::path w_dir = std::filesystem::path(weights).parent_path();
            const std::string cand = w_dir.empty() ? "vision.faf" : (w_dir / "vision.faf").string();
            if (std::filesystem::is_regular_file(cand)) {
                vision_weights = cand;
            } else {
                FAF_FAIL("faf-server: vision = on but ", cand, " is missing");
            }
        }
    }
    std::optional<vision::ServedVision> served_vision;
    if (!vision_weights.empty()) {
        vision::ServedVision sv;
        sv.cfg = vision::PreprocConfig::pixtral_default();
        sv.vision_weights = vision_weights;
        FafFile vf(vision_weights);
        auto meta_i32 = [&](const char *k, int32_t def) -> int32_t {
            auto it = vf.meta().find(k);
            return it == vf.meta().end() ? def : std::stoi(it->second);
        };
        sv.image_token_id = meta_i32("image_token_id", 10);
        sv.image_break_token_id = meta_i32("image_break_token_id", 12);
        sv.image_end_token_id = meta_i32("image_end_token_id", 13);
        served_vision = std::move(sv);
    }
    cfg.vision_preprocess_limit = settings.integer("vision-preprocess-limit");
    cfg.vision = served_vision ? &*served_vision : nullptr;

    const bool use_mtp = settings.on("mtp");
    const bool draft_head_2stage = settings.on("draft-head-2stage");
    const bool lm_head_2stage = settings.on("lm-head-2stage");
    const std::string lm_head_mode = [&]() -> std::string {
        if (!lm_head_2stage) return "full";
        const char *e = std::getenv("FAF_LM_HEAD_MODE");
        if (!e || !e[0] || std::strcmp(e, "rabitq") == 0) return "rabitq";
        if (std::strcmp(e, "full") == 0) return "full";
        FAF_CHECK(false, "faf-server: unknown FAF_LM_HEAD_MODE='", e, "' (expected rabitq or full)");
        return "rabitq";
    }();
    const bool want_lm_rq_mode = (lm_head_mode == "rabitq");
    const int64_t mtp_draft = settings.integer("mtp-draft");
    const std::string vocab_filter_spec_raw = settings.text("mtp-vocab-filter");
    const vocab_filter::FilterSpec filter_spec = vocab_filter::parse_filter(vocab_filter_spec_raw);
    const bool is_filtered = !vocab_filter::is_all(filter_spec);

    std::string uncensor_spec_path;
    const AblitSpec ablit_spec = load_startup_ablit_spec(settings, "mistral5-nano-uncensor", uncensor_spec_path);

    // Fail fast BEFORE loading ~51 GiB weights / allocating KV if any enabled disk cache is missing/unwritable.
    if (use_prompt_cache && !prompt_cache_ram_only) PromptCache::probe_dir_writable(cache_dir);
    if (use_mtp) preflight_mtp_calib_writable(settings, weights);
    constexpr int64_t kLmPcaRankEarly = 1024;
    if ((use_mtp && draft_head_2stage) || want_lm_rq_mode) {
        preflight_act_pca_writable_if_missing(resolve_act_pca_paths(weights, cfg.model_id, ActPcaTemplate::Mistral5),
                                              kLmPcaRankEarly);
    }
    const std::string m5_lora_path = settings.text("lora");
    const double m5_lora_strength = settings.number("lora-scale");
    std::optional<LoraAdapter> m5_full_lora;
    uint64_t m5_lora_dev_b = 0, m5_lora_host_b = 0, m5_lora_scr_b = 0;
    if (!m5_lora_path.empty()) {
        LoraAdapter adapter = load_lora(m5_lora_path, m5_lora_strength);
        if (!adapter.is_noop()) {
            m5_lora_host_b = adapter.host_bytes();
            m5_lora_dev_b = adapter.estimated_device_bytes();
            m5_lora_scr_b = adapter.estimated_scratch_bytes(chunk, total_slots);
        }
        m5_full_lora = std::move(adapter);
    }
    Mistral5Model model(weights, kernels::Act::BF16, /*allow_truncated=*/false, vision_weights);
    if (m5_full_lora) {
        const auto &D = model.dims();
        std::vector<Mistral5LoraBlockDesc> descs;
        for (const auto &bi : D.blocks) descs.push_back({bi.mixer, bi.ffn});
        m5_full_lora->check_model(make_mistral5_lora_spec(
            weights, D.d, D.vocab, descs, D.q_dim(), D.kv_dim(), D.idx_heads, D.idx_dim, D.hidden_dim,
            D.exp_hidden, D.exp_latent, D.gdp_hk, D.gdp_hv, D.gdp_dk, D.gdp_dv, D.gdp_nh,
            m5_full_lora->is_hf_block_indexed()));
    }

    std::vector<int32_t> compact_ids;
    int64_t eu_ascii_boundary = 0;
    const bool want_draft_2s = use_mtp && model.has_mtp() && draft_head_2stage && model.lm_head().bits == 8;
    const bool want_lm_rq = want_lm_rq_mode && model.lm_head().bits == 8;
    if (use_mtp && model.has_mtp()) {
        if (is_filtered) {
            const int64_t max_v = std::min<int64_t>(tok.size(), model.dims().vocab);
            compact_ids = vocab_filter::filter_vocabulary(tok, filter_spec, max_v, &eu_ascii_boundary);
            if (!want_draft_2s) {
                model.make_draft_head(compact_ids);
                slog(LogLevel::Debug, "startup: MTP draft head: compact Q8 filter '%s' retained %zu / %lld tokens",
                     filter_spec.canonical.c_str(), compact_ids.size(), (long long)model.dims().vocab);
            }
        }
    }

    const KvFormat kv_format = parse_kv_format(settings.text("kv-cache"));
    const bool kv_q8 = (kv_format == KvFormat::Q8);
    const kernels::AttnPrecision attn_prec = kernels::AttnPrecision::Exact;
    Mistral5Backend backend(model, slot_capacity, chunk, use_mtp, total_slots, total_capacity, kv_q8);
    backend.set_precision(attn_prec);
    backend.set_draft_vocab_filter(filter_spec.canonical);
    backend.set_ablit(ablit_spec);
    backend.set_ablit_per_request(true);
    backend.set_ablit_enabled(false);
    slog(LogLevel::Debug, "startup: uncensor per-request (%s -> %s, hidden=%lld, layers=%zu)",
         cfg.uncensor_model_id.c_str(), uncensor_spec_path.c_str(),
         (long long)ablit_spec.hidden, ablit_spec.attn_w.size());
    slog(LogLevel::Debug, "startup: KV cache: statically pre-committed KvPagePool (%s, %s pool tokens, max %s/slot, %lld slots)",
         kv_q8 ? "q8" : "bf16",
         fmt_n(total_capacity > 0 ? total_capacity : slot_capacity * total_slots).c_str(),
         fmt_n(slot_capacity).c_str(), (long long)total_slots);

    std::string degraded;
    bool mem_spares_off = false, mem_ram_tier_off = false;
    {
        int64_t gpu_total = 0;
        for (const auto &c : GpuMemoryTally::snapshot()) gpu_total += c.second;
        MemoryPlanInput mi;
        mi.adapt = parse_low_memory(settings.text("low-memory"));
        mi.mem_available = proc_mem_available();
        if (want_lm_rq) {
            const int64_t n_pad = ((model.dims().vocab + 255) / 256) * 256;
            const int64_t sub_r = 64;
            const size_t est_head = (size_t)n_pad * (size_t)(model.dims().d / 4 + sub_r + 40);
            const size_t est_ws = kernels::rabitq_workspace_bytes(
                32, n_pad, model.dims().d, 6, kernels::kRabitqDefaultSurv0Cap, kernels::kRabitqDefaultSurv1Cap,
                kernels::kRabitqDefaultSurv2Cap, sub_r, 0);
            gpu_total += (int64_t)(est_head + est_ws);
        }
        mi.gpu_bytes = (uint64_t)gpu_total;
        mi.prompt_cache = use_prompt_cache;
        mi.ram_margin = cache_opts.ram_margin;
        mi.capacity = slot_capacity;
        mi.state_bytes = [&backend](int64_t n) { return backend.state_bytes_at(n); };
        mi.slots = total_slots;
        mi.slot_bytes = backend.state_bytes_at(slot_capacity);
        mi.lora_device_bytes = m5_lora_dev_b;
        mi.lora_host_bytes = m5_lora_host_b;
        mi.lora_scratch_bytes = m5_lora_scr_b;
        mi.lora_preallocated = false;
        const MemoryPlan plan = plan_memory(mi);
        for (const std::string &l : plan.info) slog(LogLevel::Debug, "%s", l.c_str());
        if (plan.refuse) {
            slog(LogLevel::Error, "fatal: %s", plan.refusal.c_str());
            std::fflush(nullptr);
            return kExitLowMemory;
        }
        for (const std::string &l : plan.warnings) slog(LogLevel::Warning, "startup: %s", l.c_str());
        if (plan.spares_off) cache_opts.max_spares = 0, cache_opts.prefault = false, mem_spares_off = true;
        if (plan.ram_tier_off) cache_opts.ram_tier = false, cache_opts.ram_margin = kLowMemoryFloor, mem_ram_tier_off = true;
        cache_opts.status_note = plan.status;
        degraded = plan.status;
    }

    std::vector<uint16_t> e_bf16;
    if (want_draft_2s || want_lm_rq) {
        constexpr int64_t kDraftPcaRank = 512;
        constexpr int64_t kLmPcaRank = 1024;
        const auto t_2s0 = std::chrono::steady_clock::now();
        const std::vector<std::string> cal_docs = default_act_pca_calibration_docs(ActPcaTemplate::Mistral5);
        const ActPcaPaths pca_paths = resolve_act_pca_paths(weights, cfg.model_id, ActPcaTemplate::Mistral5);
        bool pca_hit = false;
        for (const std::string &cand : pca_paths.read_candidates) {
            if (load_act_pca_cache(cand, pca_paths.fp, kLmPcaRank, model.dims().d, e_bf16)) {
                pca_hit = true;
                break;
            }
        }
        if (!pca_hit) {
            const std::string pca_save_path =
                select_writable_calibration_path(pca_paths.primary_write, pca_paths.fallback_write, "Act-PCA (SPCA v3)");
            std::vector<uint16_t> u_cal;
            for (size_t di = 0; di < cal_docs.size(); ++di) {
                std::vector<int32_t> cal_ids;
                if (tok.is_tekken()) cal_ids.push_back(1);  // BOS
                const auto enc = tok.encode(cal_docs[di]);
                cal_ids.insert(cal_ids.end(), enc.begin(), enc.end());
                const int mtp_steps = (di == 0 && use_mtp && model.has_mtp()) ? 64 : 0;
                const std::vector<uint16_t> ud = backend.session().capture_calibration_hidden_states(cal_ids, mtp_steps);
                u_cal.insert(u_cal.end(), ud.begin(), ud.end());
            }
            const int64_t n_cal = static_cast<int64_t>(u_cal.size()) / model.dims().d;
            e_bf16 = compute_act_pca_basis_bf16(u_cal.data(), n_cal, model.dims().d, kLmPcaRank);
            FAF_CHECK(save_act_pca_cache(pca_save_path, pca_paths.fp, kLmPcaRank, model.dims().d, e_bf16),
                      "startup: failed to save Act-PCA cache (SPCA v3) to '", pca_save_path,
                      "'. Check disk space and write permissions.");
            slog(LogLevel::Info, "startup: Act-PCA basis R=%lld (SPCA v3) computed from %lld hidden states and cached to %s",
                 (long long)kLmPcaRank, (long long)n_cal, pca_save_path.c_str());
        }
        if (want_draft_2s) {
            std::vector<uint16_t> e_draft(e_bf16.begin(), e_bf16.begin() + (ptrdiff_t)(kDraftPcaRank * model.dims().d));
            model.make_draft_head_2s(e_draft, kDraftPcaRank, compact_ids, /*M_cand=*/512, /*cap=*/1024, /*threads=*/16);
            const double dur_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_2s0).count();
            slog(LogLevel::Info,
                 "startup: MTP draft head: two-stage Act-PCA (R=%lld, M=512, exact Q8 gather) filter '%s' "
                 "retained %lld / %lld tokens (%.1f%%), %.1f MB, %s in %.2f s",
                 (long long)kDraftPcaRank, filter_spec.canonical.c_str(), (long long)model.draft_head_2s().V,
                 (long long)model.dims().vocab, 100.0 * (double)model.draft_head_2s().V / (double)model.dims().vocab,
                 (double)model.draft_head_2s_bytes() / 1e6, pca_hit ? "cache-hit" : "calibrated", dur_s);
        }
    }
    if (want_lm_rq) {
        kernels::RabitqHeadConfig rq_cfg;
        rq_cfg.prefix_dim = model.dims().d;  // P == K skips stage1_tail_kernel completely
        rq_cfg.x_bits = 6;
        rq_cfg.z = kernels::kRabitqDefaultZ;
        rq_cfg.use_mean = true;
        rq_cfg.mean_scale = 0.0f;
        if (const char *e = std::getenv("FAF_RABITQ_P"); e && e[0]) rq_cfg.prefix_dim = std::stoll(e);
        if (const char *e = std::getenv("FAF_RABITQ_XBITS"); e && e[0]) rq_cfg.x_bits = std::stoi(e);
        if (const char *e = std::getenv("FAF_RABITQ_Z"); e && e[0]) rq_cfg.z = std::stof(e);
        int64_t want_sub_r = 64;
        if (const char *e = std::getenv("FAF_RABITQ_SUB_R"); e && e[0]) want_sub_r = std::stoll(e);
        if (want_sub_r > 0) {
            FAF_CHECK(want_sub_r <= 1024, "startup: FAF_RABITQ_SUB_R=", want_sub_r, " exceeds Act-PCA rank 1024");
            if (!e_bf16.empty()) {
                rq_cfg.sub_R = want_sub_r;
                if (const char *eh = std::getenv("FAF_RABITQ_SUB_HI"); eh && eh[0]) rq_cfg.sub_hi = std::stoll(eh);
                rq_cfg.sub_e_bf16 = e_bf16.data();
            } else {
                slog(LogLevel::Warning,
                     "startup: Act-PCA basis unavailable; building Split-RaBitQ with sub_R=0 (higher fallback rate expected)");
            }
        }
        const auto t_rq0 = std::chrono::steady_clock::now();
        model.make_lm_head_rabitq(rq_cfg, /*threads=*/16);
        const double rq_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_rq0).count();
        const auto &rq = model.lm_head_rabitq();
        slog(LogLevel::Info,
             "startup: verify LM head: Subspace-Deflated Split-RaBitQ (R=%lld [hi=%lld q8, lo=%lld q4], "
             "P=%lld, x_bits=%d, z=%.2f) %.1f MiB (prefix %.1f MiB), built in %.2f s",
             (long long)rq.sub_R, (long long)rq.sub_hi, (long long)rq.sub_lo, (long long)rq.P,
             rq.x_bits, rq.z, (double)rq.bytes / (1024.0 * 1024.0),
             (rq.N_pad * rq.P / 8.0) / (1024.0 * 1024.0), rq_s);
    }

    if (m5_full_lora) {
        model.set_lora(*m5_full_lora);
        if (m5_full_lora->is_noop()) {
            slog(LogLevel::Info,
                 "startup: lora: lora-scale=0 -> validated '%s' (%zu modules), running as exact Bit-ID no-op",
                 m5_full_lora->source.c_str(), m5_full_lora->modules.size());
        } else {
            backend.set_lora_fingerprint(model.lora_fingerprint());
            slog(LogLevel::Info,
                 "startup: lora source=%s rank=%lld modules=%zu hidden=%d lm_head=%d scale=%.6g strength=%.6g gpu=%.1fMB rabitq=%s mtp=frozen",
                 m5_full_lora->source.c_str(), (long long)m5_full_lora->rank, m5_full_lora->modules.size(),
                 m5_full_lora->has_hidden_layers() ? 1 : 0, m5_full_lora->has_lm_head() ? 1 : 0,
                 (double)m5_full_lora->scale, m5_lora_strength, (double)model.lora_bytes() / 1e6,
                 (model.has_lm_head_rabitq() && !model.has_lm_head_lora()) ? "on" : (model.has_lm_head_rabitq() ? "bypassed" : "off"));
        }
        m5_full_lora.reset();
    }
    std::unique_ptr<PromptCache> cache;
    if (prompt_cache_ram_only) {
        cache = std::make_unique<PromptCache>("", 0, backend.state_fingerprint(), cache_opts);
        slog(LogLevel::Debug, "startup: prompt cache: RAM-only mode (zero disk I/O), margin %.0f GiB",
             (double)cache_opts.ram_margin / (1ull << 30));
    } else if (cache_gib > 0) {
        cache = std::make_unique<PromptCache>(cache_dir, (uint64_t)cache_gib << 30, backend.state_fingerprint(), cache_opts);
        const PromptCacheStats s = cache->stats();
        slog(LogLevel::Debug, "startup: prompt cache %s: %lld entries, %.1f of %lld GiB (%lld invalid dropped)",
             cache_dir.c_str(), (long long)s.entries, (double)s.bytes / (1ull << 30), (long long)cache_gib, (long long)s.invalid);
    }
    const std::string lm_rq_key = model.has_lm_head_rabitq()
                                      ? ("+rabitq_r" + std::to_string(model.lm_head_rabitq().sub_R) + "_p" +
                                         std::to_string(model.lm_head_rabitq().P) + "_xb" +
                                         std::to_string(model.lm_head_rabitq().x_bits))
                                      : "";
    const std::string calib_vocab_key =
        vocab_filter::cache_key(filter_spec, compact_ids) +
        (model.has_draft_head_2s() ? "+2s_r512_m512" : "") +
        lm_rq_key +
        (kv_q8 ? "+kvq8" : "") +
        (model.lora_fingerprint() != 0 ? [&] { char b[32]; std::snprintf(b, sizeof b, "+lora_%016llx", (unsigned long long)model.lora_fingerprint()); return std::string(b); }() : std::string()) +
        "+mistral5_solo16_batch16";

    const int draft_head_bits = (model.draft_head().bits > 0) ? model.draft_head().bits : model.lm_head().bits;
    const MtpCalibResult calib = calibrate_mtp_profile(
        settings, cfg, backend, tok, weights, draft_head_bits, model.dims().vocab,
        model.has_lm_head_rabitq(),
        calib_vocab_key, "exact", 8, total_slots, use_mtp && model.has_mtp());
    const MtpHardwareProfile &hw_prof = calib.hw;
    const float eff_alpha = calib.alpha, eff_beta = calib.beta, eff_bias = calib.bias;

    const std::string capture_dir = settings.text("capture-dir");
    ThinkWatch::Policy nudge_policy;
    nudge_policy.rate = settings.number("think-nudge-rate");
    nudge_policy.min_tokens = settings.integer("think-nudge-min-tokens");
    const std::string nudge_wording = settings.text("think-nudge-wording");
    think_nudge1_text(nudge_wording);

    Engine::Options eng_opts;
    eng_opts.mtp_hw_profile = hw_prof;
    eng_opts.mtp_alpha = eff_alpha;
    eng_opts.mtp_beta = eff_beta;
    eng_opts.mtp_bias = eff_bias;
    eng_opts.mtp_margin = (float)settings.number("mtp-margin");
    eng_opts.mtp_draft = mtp_draft;
    eng_opts.suffix_draft = settings.on("suffix-draft");
    eng_opts.suffix_draft_max = settings.integer("suffix-draft-max");
    eng_opts.suffix_min_match = (int)settings.integer("suffix-min-match");
    eng_opts.mtp_escalating_margin = settings.on("mtp-escalating-margin");
    eng_opts.mtp_margin_slope = (float)settings.number("mtp-margin-slope");
    eng_opts.set_mtp_gate_rule(settings.text("mtp-gate-rule"));
    eng_opts.set_sampled_gate(settings.text("sampled-gate"));
    eng_opts.set_mtp_lut_mode(settings.text("mtp-lut-mode"));
    eng_opts.set_mtp_speculative(settings.text("mtp-speculative"));
    eng_opts.mtp_lut_step_penalty = (float)settings.number("mtp-lut-step-penalty");
    eng_opts.mtp_ema_decay = (float)settings.number("mtp-ema-decay");
    eng_opts.think_nudge = settings.on("think-nudge");
    eng_opts.tool_loop_guard = settings.on("tool-loop-guard");
    eng_opts.think_loop_abort = settings.on("think-loop-abort");
    eng_opts.think_nudge_policy = nudge_policy;
    eng_opts.think_nudge_wording = nudge_wording;
    eng_opts.think_end_guard = settings.on("think-end-guard");
    eng_opts.text_end_guard = settings.on("text-end-guard");
    eng_opts.literal_tags = false;
    eng_opts.think_close_on_call = false;  // Mistral 5 can rehearse [TOOL_CALLS] inside [THINK] before closing [/THINK]
    eng_opts.shared_chunk = chunk_shared;
    eng_opts.prefill_yield_batches = settings.integer("prefill-yield");
    eng_opts.prefix_index = settings.on("prefix-index");
    eng_opts.share_running_prefill = settings.on("share-running-prefill");
    eng_opts.cache = cache.get();
    eng_opts.degraded = degraded;
    if (!capture_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(capture_dir, ec);
        FAF_CHECK(!ec, "--capture-dir ", capture_dir, ": ", ec.message());
        eng_opts.capture_dir = capture_dir;
        slog(LogLevel::Info, "startup: capturing every request's tokens and MTP steps to %s", capture_dir.c_str());
    }

    std::atomic<bool> gpu_fatal{false};
    HttpServer *server_ptr = nullptr;
    eng_opts.on_fatal = [&](const std::string &) {
        gpu_fatal = true;
        if (server_ptr) server_ptr->stop();
    };
    const uint64_t m5_slot_bytes = backend.state_bytes_at(slot_capacity);
    const std::string m5_kv_name = kv_q8 ? "q8" : "bf16";
    const uint64_t m5_ram_margin = cache_opts.ram_margin;
    cfg.memory_breakdown = [&model, m5_ram_margin, m5_slot_bytes, total_slots, slot_capacity, total_capacity,
                            m5_kv_name, mem_spares_off, mem_ram_tier_off]() {
        return build_memory_breakdown((uint64_t)model.weights().data_bytes(), (uint64_t)model.lora_bytes(),
                                      nullptr, m5_ram_margin, m5_slot_bytes, total_slots, slot_capacity,
                                      total_capacity, m5_kv_name, mem_spares_off, mem_ram_tier_off);
    };
    Engine engine(backend, tok, eng_opts);
    HttpServer server(engine, tok, cfg);
    const int port = server.bind();
    server_ptr = &server;
    g_server = &server;
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    const double gib = (double)(1ull << 30);
    const auto &meta = model.weights().file().meta();
    const std::string pack = meta.count("pack") ? meta.at("pack") : "near-native";
    const std::string layout = model.weights().file().summarize_layout();
    slog(LogLevel::Info, "startup: model %s: mistral5 (%s), %lld blocks, layout %s, %.1f GiB loaded in %.1f s (%s)",
         cfg.model_id.c_str(), pack.c_str(), (long long)model.dims().n_blocks, layout.c_str(),
         (double)model.weights().data_bytes() / gib, model.weights().load_seconds(), weights.c_str());
    slog(LogLevel::Info, "startup: features: mtp %s, draft-2s %s, lm-rabitq %s, suffix-draft %s, thinking %s, vision %s, ablit %s",
         (use_mtp && model.has_mtp()) ? "on" : "off", model.has_draft_head_2s() ? "on" : "off",
         model.has_lm_head_rabitq() ? "on" : "off", eng_opts.suffix_draft ? "on" : "off",
         cfg.thinking_default ? "on" : "off", model.has_vision() ? "on" : "off",
         cfg.uncensor_model_id.c_str());
    slog(LogLevel::Info, "startup: serving %s on %s:%d", cfg.model_id.c_str(), cfg.host.c_str(), port);
    server.serve();
    g_server = nullptr;
    if (gpu_fatal) {
        cache.reset();
        std::fflush(nullptr);
        std::_Exit(kExitGpuFatal);
    }
    {
        const auto &gs = lm2s_guard_stats();
        const uint64_t chk = gs.rows_checked.load(std::memory_order_relaxed);
        if (chk > 0) {
            const uint64_t unc = gs.rows_uncovered.load(std::memory_order_relaxed);
            const uint64_t fb = gs.rows_fallback.load(std::memory_order_relaxed);
            slog(LogLevel::Info, "shutdown: lm2s guard checked=%llu uncovered=%llu fallback=%llu (%.2f%%)",
                 (unsigned long long)chk, (unsigned long long)unc, (unsigned long long)fb,
                 100.0 * (double)fb / (double)chk);
        }
    }
    slog(LogLevel::Info, "stopped");
    return 0;
}

int run(int argc, char **argv) {
    ServerSettings settings(faf_server_options(models_dir()));
    settings.load(std::vector<std::string>(argv + 1, argv + argc));
    if (settings.help()) {
        std::fputs(settings.usage("faf-server").c_str(), stdout);
        return 0;
    }
    const int64_t slot_capacity = settings.integer("slot-capacity");
    const int64_t total_capacity = settings.integer("total-capacity");
    FAF_CHECK(total_capacity == 0 || slot_capacity <= total_capacity,
              "startup: slot-capacity (", slot_capacity, ") cannot exceed total-capacity (", total_capacity, ")");
    (void)parse_log_format(settings.text("log-format"));
    if (settings.print_config()) {
        std::fputs(settings.render().c_str(), stdout);
        return 0;
    }
    // First: every line below is filtered and formatted by them.
    set_log_level(parse_log_level(settings.text("log-level")));
    set_log_format(parse_log_format(settings.text("log-format")));
    run_system_preflight_checks();
    std::string cfg_list;
    for (const std::string &p : settings.config_paths()) {
        if (!cfg_list.empty()) cfg_list += ", ";
        cfg_list += p;
    }
    slog(LogLevel::Info, "startup: config file(s) %s",
         cfg_list.empty() ? "none (defaults and flags only)" : cfg_list.c_str());
    // The settings that differ from their defaults (info); every one with its source at debug. A secret's value
    // (config_option_secret: the API key) prints as *** - logs travel (journal, json to an aggregator).
    for (const ConfigOption &o : settings.options()) {
        if (!o.alias_for.empty()) continue;  // the canonical option carries the value
        const ConfigSetting &s = settings.setting(o.name);
        // Always log arch-overridden options (model-id) when explicitly set, even if equal to the
        // static schema default (qwen4moe and mistral5 substitute different defaults when source == "default").
        const bool arch_default = (o.name == "model-id");
        const bool overridden = s.source != "default" && (arch_default || s.value != o.default_value);
        const bool masked = config_option_secret(o.name) && s.value != "off";
        if (overridden || log_enabled(LogLevel::Debug))
            slog(overridden ? LogLevel::Info : LogLevel::Debug, "startup: config %s = %s (%s)", o.name.c_str(),
                 masked ? "***" : s.value.c_str(), s.source.c_str());
    }
    (void)parse_mtp_verify_latencies(settings.text("mtp-verify-latencies"));
    const std::string weights = settings.text("weights"), ngram = settings.text("ngram");
    const std::string tokenizer = settings.text("tokenizer");
    const std::string arch = FafFile(weights).meta("arch");
    if (arch == "mistral5")
        return run_mistral5(settings, weights, tokenizer);
    if (arch == "qwen35moe")
        return run_with_arch<Qwen35MoeModel, Qwen35MoeBackend, Qwen35MoeSession::kGroupedMinTokens>(
            settings, weights, "", tokenizer);
    if (arch == "qwen4moe")
        return run_with_arch<Qwen4MoeModel, Qwen4MoeBackend, Qwen4MoeSession::kGroupedMinTokens>(
            settings, weights, ngram, tokenizer);
    FAF_CHECK(arch == "qwen4exp", "faf-server: '", weights, "' has unsupported arch '", arch,
              "' (expected qwen4exp, qwen4moe, qwen35moe, or mistral5)");
    return run_with_arch<Qwen4ExpModel, Qwen4ExpBackend, Qwen4ExpSession::kGroupedMinTokens>(
        settings, weights, ngram, tokenizer);
}

}  // namespace

int main(int argc, char **argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception &e) {
        slog(LogLevel::Error, "fatal: %s", e.what());
        return 1;
    }
}
