#include "common/check.hpp"
#include "formats/faf.hpp"
#include "formats/q8.hpp"
#include "formats/safetensors.hpp"
#include "kernels/fitq2_swar.h"
#include "runtime/fitq2_device.hpp"
#include "serve/json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <memory>
#include <unordered_map>
#include <vector>

using namespace faf;
namespace fs = std::filesystem;

namespace {

struct SafetensorsSet {
    struct Entry {
        const SafetensorsFile *file = nullptr;
        const TensorInfo *info = nullptr;
    };
    std::vector<std::unique_ptr<SafetensorsFile>> shards;
    std::unordered_map<std::string, Entry> map;

    explicit SafetensorsSet(const std::vector<std::string> &paths) {
        shards.reserve(paths.size());
        for (const auto &p : paths) {
            shards.push_back(std::make_unique<SafetensorsFile>(p));
            const SafetensorsFile *sf = shards.back().get();
            for (const auto &ti : sf->tensors()) {
                map.emplace(ti.name, Entry{sf, &ti});
            }
        }
    }
    const Entry &get(const std::string &name) const {
        auto it = map.find(name);
        FAF_CHECK(it != map.end(), "missing safetensors tensor '", name, "'");
        return it->second;
    }
};


std::string read_text(const std::string &path) {
    std::ifstream f(path);
    FAF_CHECK(f.good(), "cannot open ", path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            bits = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

void to_f32(const SafetensorsSet::Entry &se, float *dst, int64_t n) {
    const void *src = se.file->data(*se.info);
    if (se.info->dtype == Dtype::F32) {
        std::memcpy(dst, src, static_cast<size_t>(n) * 4);
    } else if (se.info->dtype == Dtype::BF16) {
        const auto *p = static_cast<const uint16_t *>(src);
        for (int64_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(p[i]);
    } else if (se.info->dtype == Dtype::F16) {
        const auto *p = static_cast<const uint16_t *>(src);
        for (int64_t i = 0; i < n; ++i) dst[i] = fp16_to_f32(p[i]);
    } else {
        FAF_FAIL("unsupported dtype in to_f32 for ", se.info->name);
    }
}

void to_bf16(const SafetensorsSet::Entry &se, uint16_t *dst, int64_t n) {
    const void *src = se.file->data(*se.info);
    if (se.info->dtype == Dtype::BF16) {
        std::memcpy(dst, src, static_cast<size_t>(n) * 2);
    } else if (se.info->dtype == Dtype::F32) {
        const auto *p = static_cast<const float *>(src);
        for (int64_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(p[i]);
    } else if (se.info->dtype == Dtype::F16) {
        const auto *p = static_cast<const uint16_t *>(src);
        for (int64_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(fp16_to_f32(p[i]));
    } else {
        FAF_FAIL("unsupported dtype in to_bf16 for ", se.info->name);
    }
}

Q8Weight quantize_q8_parallel(const float *w, int64_t N, int64_t K, int64_t G, int threads) {
    const int nt = std::max(1, std::min(threads, static_cast<int>(N)));
    std::vector<Q8Weight> parts(static_cast<size_t>(nt));
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(nt));
    const int64_t rows_per = (N + nt - 1) / nt;
    for (int t = 0; t < nt; ++t) {
        const int64_t r0 = std::min(N, static_cast<int64_t>(t) * rows_per);
        const int64_t r1 = std::min(N, r0 + rows_per);
        pool.emplace_back([&, t, r0, r1]() {
            if (r1 > r0) parts[static_cast<size_t>(t)] = quantize_q8(w + r0 * K, r1 - r0, K, G);
        });
    }
    for (auto &th : pool) th.join();

    Q8Weight out;
    out.N = N; out.K = K; out.G = G;
    out.q.resize(static_cast<size_t>(N * K));
    out.scale.resize(static_cast<size_t>(N * (K / G)));
    out.minv.resize(static_cast<size_t>(N * (K / G)));
    size_t q_off = 0, s_off = 0;
    for (int t = 0; t < nt; ++t) {
        if (parts[static_cast<size_t>(t)].q.empty()) continue;
        std::memcpy(out.q.data() + q_off, parts[static_cast<size_t>(t)].q.data(), parts[static_cast<size_t>(t)].q.size());
        std::memcpy(out.scale.data() + s_off, parts[static_cast<size_t>(t)].scale.data(), parts[static_cast<size_t>(t)].scale.size() * 2);
        std::memcpy(out.minv.data() + s_off, parts[static_cast<size_t>(t)].minv.data(), parts[static_cast<size_t>(t)].minv.size() * 2);
        q_off += parts[static_cast<size_t>(t)].q.size();
        s_off += parts[static_cast<size_t>(t)].scale.size();
    }
    return out;
}

void fwht128_inplace(float *x) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
}

// Exact CPU dequantization of a single FITQ 2.0 matrix [N, K] (used only for lm_head -> Q8_G64 so 2-stage Act-PCA works)
std::vector<float> dequant_fitq2_to_f32_parallel(const SafetensorsSet &reader, const std::string &base_name,
                                                 int64_t N, int64_t K, int threads) {
    const auto &se_trel = reader.get(base_name + ".trellis");
    const auto &se_suh = reader.get(base_name + ".suh");
    const auto &se_svh = reader.get(base_name + ".svh");
    const auto &se_fitq = reader.get(base_name + ".fitq");
    const auto &se_srow = reader.get(base_name + ".fitq_srow");

    int32_t code_id = 0;
    FAF_CHECK(se_fitq.info->byte_length == 4, "bad .fitq scalar for ", base_name);
    std::memcpy(&code_id, se_fitq.file->data(*se_fitq.info), 4);
    const int cidx = fitq2::code_index_from_id(code_id);
    FAF_CHECK(cidx >= 0, "unknown FITQ2 code_id ", code_id, " for ", base_name);
    const auto meta = fitq2::kCodeTable[cidx];
    const float centre = 0.5f * static_cast<float>(meta.centre_x2);
    const float unit = fitq2::bits_to_f32(meta.unit_bits);
    const size_t words_u32 = static_cast<size_t>(meta.words_u32);
    const int64_t kt = K / 16, nt = N / 16;
    FAF_CHECK(se_trel.info->byte_length == static_cast<size_t>(kt * nt) * words_u32 * 4,
              "trellis size mismatch for ", base_name);
    const bool plain8_2d = (code_id == fitq2::CODE_PLAIN8 && se_trel.info->shape.size() == 2);

    std::vector<float> su(static_cast<size_t>(K)), sv(static_cast<size_t>(N)), srow(static_cast<size_t>(N));
    to_f32(se_suh, su.data(), K);
    to_f32(se_svh, sv.data(), N);
    to_f32(se_srow, srow.data(), N);

    const uint32_t *trel = static_cast<const uint32_t *>(se_trel.file->data(*se_trel.info));
    std::vector<float> out(static_cast<size_t>(N * K));
    constexpr float kHadScale = 0.08838834764831844156f;  // 1 / sqrt(128)

    // Process in 128-row strips (each strip is independent for both H_128_K and H_128_N!)
    const int64_t n_strips = N / 128;
    const int nt_use = std::max(1, std::min(threads, static_cast<int>(n_strips)));
    std::vector<std::thread> pool;
    for (int t = 0; t < nt_use; ++t) {
        pool.emplace_back([&, t]() {
            float col_buf[128];
            for (int64_t strip = t; strip < n_strips; strip += nt_use) {
                const int64_t n0 = strip * 128;
                // 1. Unpack 128 rows and unrotate along K
                for (int64_t r = 0; r < 128; ++r) {
                    const int64_t n = n0 + r;
                    const int64_t tn = n >> 4;
                    const int row_in_tile = static_cast<int>(n & 15);
                    const float row_scale = unit * srow[static_cast<size_t>(n)];
                    float *dst_row = out.data() + static_cast<size_t>(n) * static_cast<size_t>(K);
                    for (int64_t tk = 0; tk < kt; ++tk) {
                        uint32_t r4[4];
                        if (plain8_2d) {
                            const uint8_t *trel_u8 = reinterpret_cast<const uint8_t *>(trel);
                            std::memcpy(r4, trel_u8 + static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(tk * 16), 16);
                        } else {
                            const uint32_t *tp = trel + (static_cast<size_t>(tk) * static_cast<size_t>(nt) + static_cast<size_t>(tn)) * words_u32;
                            fitq2::decode_row_by_id(code_id, tp, row_in_tile, r4);
                        }
                        float *d = dst_row + tk * 16;
                        for (int i = 0; i < 4; ++i) {
                            const uint32_t w = r4[i];
                            d[4 * i + 0] = (static_cast<float>((w >> 0) & 0xFFu) - centre) * row_scale;
                            d[4 * i + 1] = (static_cast<float>((w >> 8) & 0xFFu) - centre) * row_scale;
                            d[4 * i + 2] = (static_cast<float>((w >> 16) & 0xFFu) - centre) * row_scale;
                            d[4 * i + 3] = (static_cast<float>((w >> 24) & 0xFFu) - centre) * row_scale;
                        }
                    }
                    for (int64_t k0 = 0; k0 < K; k0 += 128) {
                        fwht128_inplace(dst_row + k0);
                        for (int j = 0; j < 128; ++j) {
                            dst_row[k0 + j] *= kHadScale * su[static_cast<size_t>(k0 + j)];
                        }
                    }
                }
                // 2. Unrotate along N (columns of this 128-row strip)
                for (int64_t k = 0; k < K; ++k) {
                    for (int r = 0; r < 128; ++r) {
                        col_buf[r] = out[static_cast<size_t>(n0 + r) * static_cast<size_t>(K) + static_cast<size_t>(k)];
                    }
                    fwht128_inplace(col_buf);
                    for (int r = 0; r < 128; ++r) {
                        out[static_cast<size_t>(n0 + r) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
                            col_buf[r] * (kHadScale * sv[static_cast<size_t>(n0 + r)]);
                    }
                }
            }
        });
    }
    for (auto &th : pool) th.join();

    se_trel.file->drop_pages(*se_trel.info);
    se_suh.file->drop_pages(*se_suh.info);
    se_svh.file->drop_pages(*se_svh.info);
    se_srow.file->drop_pages(*se_srow.info);
    return out;
}

std::string json_num_str(const json::Value &obj, const char *key) {
    const auto *v = obj.find(key);
    FAF_CHECK(v != nullptr, "missing key '", key, "' in config.json");
    if (v->is_int()) return v->int_literal();
    if (v->is_number()) {
        std::ostringstream oss;
        oss << v->as_double(key);
        return oss.str();
    }
    return v->as_string(key);
}

enum class TaskKind { F32, BF16, Q8FromPlain, Q8FromFitq2, Fitq2Native };

struct Fitq2PartPlan {
    std::string base_name;  // without .trellis/.suh/.svh/.fitq/.fitq_srow
    int64_t rows = 0;
    int64_t row_off = 0;
    int32_t code_id = 0;
    uint32_t words_u32 = 0;
    float centre = 0.0f;
    float unit = 1.0f;
    uint64_t q_off = 0;
    uint64_t q_bytes = 0;
};

struct ConvertTask {
    std::string faf_name;
    TaskKind kind = TaskKind::F32;
    FafEncoding enc = FafEncoding::F32;
    std::vector<int64_t> shape;
    int64_t group_size = 0;
    int64_t experts = 0;
    std::vector<std::string> src_names;       // for F32/BF16/Q8
    std::vector<Fitq2PartPlan> fitq2_parts;   // for Fitq2Native
};

}  // namespace

int main(int argc, char **argv) {
    std::string ckpt_dir, out_path, pack_tag = "fitq2";
    int threads = 16;
    bool q8_embeddings = true;
    int max_blocks = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&]() -> std::string {
            FAF_CHECK(i + 1 < argc, "missing argument after ", a);
            return argv[++i];
        };
        if (a == "--checkpoint") ckpt_dir = need();
        else if (a == "--out") out_path = need();
        else if (a == "--pack-tag") pack_tag = need();
        else if (a == "--threads") threads = std::stoi(need());
        else if (a == "--bf16-embeddings") q8_embeddings = false;
        else if (a == "--max-blocks") max_blocks = std::stoi(need());
        else FAF_FAIL("unknown flag: ", a);
    }
    FAF_CHECK(!ckpt_dir.empty() && !out_path.empty(),
              "usage: convert_mistral5_fitq2 --checkpoint DIR --out FILE.faf [--pack-tag TAG] [--threads N]");

    const auto cfg_root = json::Value::parse(read_text(ckpt_dir + "/config.json"));
    const auto *tc = cfg_root.find("text_config");
    FAF_CHECK(tc && tc->is_object(), "missing text_config in config.json");

    const std::string pattern = tc->find("hybrid_layer_pattern")->as_string("hybrid_layer_pattern");
    const int64_t dim = tc->find("hidden_size")->as_int("hidden_size");
    const int64_t hidden_dim = tc->find("intermediate_size")->as_int("intermediate_size");
    const int64_t vocab_size = tc->find("vocab_size")->as_int("vocab_size");
    const int64_t n_heads = tc->find("num_attention_heads")->as_int("num_attention_heads");
    const int64_t head_dim = tc->find("head_dim")->as_int("head_dim");
    const int64_t n_kv_heads = tc->find("num_key_value_heads")->as_int("num_key_value_heads");
    const int64_t idx_heads = tc->find("dsa_n_heads")->as_int("dsa_n_heads");
    const int64_t idx_dim = tc->find("dsa_head_dim")->as_int("dsa_head_dim");
    const int64_t num_experts = tc->find("moe_num_experts")->as_int("moe_num_experts");
    const int64_t exp_hidden = tc->find("moe_expert_hidden_dim")->as_int("moe_expert_hidden_dim");
    const int64_t exp_latent = tc->find("moe_expert_latent_dim")->as_int("moe_expert_latent_dim");
    const int64_t gdp_hk = tc->find("gdp_n_qk_heads")->as_int("gdp_n_qk_heads");
    const int64_t gdp_hv = tc->find("gdp_n_v_heads")->as_int("gdp_n_v_heads");
    const int64_t gdp_dk = tc->find("gdp_qk_head_dim")->as_int("gdp_qk_head_dim");
    const int64_t gdp_dv = tc->find("gdp_v_head_dim")->as_int("gdp_v_head_dim");
    const int64_t gdp_conv = tc->find("gdp_conv_kernel_size")->as_int("gdp_conv_kernel_size");
    const int64_t gdp_nh = tc->find("gdp_num_householder")->as_int("gdp_num_householder");
    const int64_t num_res = tc->find("wide_residual_num_streams")->as_int("wide_residual_num_streams");

    struct BlockInfo { int idx; char mixer; char ffn; };
    std::vector<BlockInfo> blocks;
    for (size_t i = 0; i < pattern.size();) {
        char m = pattern[i];
        FAF_CHECK(m == 'M' || m == '*', "bad pattern char");
        char f = 0;
        if (i + 1 < pattern.size() && (pattern[i + 1] == '-' || pattern[i + 1] == 'E')) {
            f = pattern[i + 1];
            i += 2;
        } else {
            i += 1;
        }
        blocks.push_back({static_cast<int>(blocks.size()), m, f});
        if (max_blocks > 0 && static_cast<int>(blocks.size()) >= max_blocks) break;
    }
    const bool truncated = (max_blocks > 0 && max_blocks < 40);

    // Collect model-*.safetensors shards
    std::vector<std::string> shards;
    for (const auto &entry : fs::directory_iterator(ckpt_dir)) {
        const std::string fn = entry.path().filename().string();
        if (fn.rfind("model-", 0) == 0 && fn.size() > 12 && fn.substr(fn.size() - 12) == ".safetensors") {
            shards.push_back(entry.path().string());
        }
    }
    std::sort(shards.begin(), shards.end());
    FAF_CHECK(!shards.empty(), "no model-*.safetensors in ", ckpt_dir);
    std::printf("Opening %zu safetensors shards from %s...\n", shards.size(), ckpt_dir.c_str());
    std::fflush(stdout);
    SafetensorsSet reader(shards);

    // Metadata matching Mistral5Model::Mistral5Model
    std::map<std::string, std::string> meta;
    meta["arch"] = "mistral5";
    meta["pack"] = pack_tag;
    if (truncated) meta["truncated"] = "1";
    meta["dim"] = std::to_string(dim);
    meta["n_blocks"] = std::to_string(blocks.size());
    meta["hybrid_layer_pattern"] = pattern;
    meta["head_dim"] = std::to_string(head_dim);
    meta["n_heads"] = std::to_string(n_heads);
    meta["n_kv_heads"] = std::to_string(n_kv_heads);
    meta["hidden_dim"] = std::to_string(hidden_dim);
    meta["vocab_size"] = std::to_string(vocab_size);
    meta["norm_eps"] = json_num_str(*tc, "rms_norm_eps");
    meta["max_position_embeddings"] = json_num_str(*tc, "max_position_embeddings");
    meta["squared_relu_tanh_clamp_scale"] = json_num_str(*tc, "squared_relu_tanh_clamp_scale");
    meta["dsa_topk"] = json_num_str(*tc, "dsa_topk");
    meta["dsa_n_heads"] = std::to_string(idx_heads);
    meta["dsa_head_dim"] = std::to_string(idx_dim);
    meta["dsa_norm_eps"] = json_num_str(*tc, "dsa_norm_eps");
    meta["moe_num_experts"] = std::to_string(num_experts);
    meta["moe_top_k"] = json_num_str(*tc, "moe_num_experts_per_tok");
    meta["moe_routed_scale"] = json_num_str(*tc, "moe_routed_scale");
    meta["moe_expert_hidden_dim"] = std::to_string(exp_hidden);
    meta["moe_expert_latent_dim"] = std::to_string(exp_latent);
    meta["gdp_n_qk_heads"] = std::to_string(gdp_hk);
    meta["gdp_n_v_heads"] = std::to_string(gdp_hv);
    meta["gdp_qk_head_dim"] = std::to_string(gdp_dk);
    meta["gdp_v_head_dim"] = std::to_string(gdp_dv);
    meta["gdp_conv_kernel_size"] = std::to_string(gdp_conv);
    meta["gdp_num_householder"] = std::to_string(gdp_nh);
    meta["wide_residual_num_residuals"] = std::to_string(num_res);
    meta["wide_residual_max_forget"] = json_num_str(*tc, "wide_residual_max_forget");
    meta["mtp_n_layers"] = json_num_str(*tc, "mtp_num_hidden_layers");
    meta["mtp_depth"] = json_num_str(*tc, "mtp_depth");

    constexpr int64_t kG8 = 64;
    std::vector<ConvertTask> tasks;

    auto add_plain = [&](std::string faf_name, TaskKind kind, FafEncoding enc, std::vector<int64_t> shape,
                         int64_t gs, std::vector<std::string> srcs) {
        ConvertTask t;
        t.faf_name = std::move(faf_name);
        t.kind = kind;
        t.enc = enc;
        t.shape = std::move(shape);
        t.group_size = gs;
        t.src_names = std::move(srcs);
        tasks.push_back(std::move(t));
    };

    auto add_fitq2 = [&](std::string faf_name, int64_t N, int64_t K, int64_t experts,
                         const std::vector<std::pair<std::string, int64_t>> &parts_spec) {
        ConvertTask t;
        t.faf_name = std::move(faf_name);
        t.kind = TaskKind::Fitq2Native;
        t.enc = FafEncoding::FITQ2;
        t.shape = {N, K};
        t.experts = experts;
        uint64_t q_off = 0;
        int64_t row_off = 0;
        const int64_t kt = K / 16;
        for (const auto &[base_name, rows] : parts_spec) {
            const auto &se_fitq = reader.get(base_name + ".fitq");
            int32_t code_id = 0;
            FAF_CHECK(se_fitq.info->byte_length == 4, "bad .fitq for ", base_name);
            std::memcpy(&code_id, se_fitq.file->data(*se_fitq.info), 4);
            const int cidx = fitq2::code_index_from_id(code_id);
            FAF_CHECK(cidx >= 0, "unknown code_id ", code_id, " for ", base_name);
            const auto cm = fitq2::kCodeTable[cidx];
            const uint64_t q_bytes = static_cast<uint64_t>((rows / 16) * kt) * static_cast<uint64_t>(cm.words_u32) * 4ull;
            const auto &se_trel = reader.get(base_name + ".trellis");
            FAF_CHECK(se_trel.info->byte_length == q_bytes, "trellis bytes mismatch for ", base_name,
                      " got ", se_trel.info->byte_length, " expected ", q_bytes);
            Fitq2PartPlan pp;
            pp.base_name = base_name;
            pp.rows = rows;
            pp.row_off = row_off;
            pp.code_id = code_id;
            pp.words_u32 = static_cast<uint32_t>(cm.words_u32);
            pp.centre = 0.5f * static_cast<float>(cm.centre_x2);
            pp.unit = fitq2::bits_to_f32(cm.unit_bits);
            pp.q_off = q_off;
            pp.q_bytes = q_bytes;
            t.fitq2_parts.push_back(std::move(pp));
            q_off += q_bytes;  // every tile is multiple of 16 bytes -> q_off stays 16-byte aligned
            row_off += rows;
        }
        FAF_CHECK(row_off == N, "FITQ2 rows mismatch for ", t.faf_name);
        t.group_size = static_cast<int64_t>(q_off);
        tasks.push_back(std::move(t));
    };

    // Globals
    add_plain("tok_embeddings.weight", q8_embeddings ? TaskKind::Q8FromPlain : TaskKind::BF16,
              q8_embeddings ? FafEncoding::Q8RowMajor : FafEncoding::BF16,
              {vocab_size, dim}, q8_embeddings ? kG8 : 0, {"model.language_model.embed_tokens.weight"});
    add_plain("wide_residual_readout.read_logit", TaskKind::F32, FafEncoding::F32, {num_res}, 0,
              {"model.language_model.wide_residual_readout.read_logit"});
    add_plain("norm.weight", TaskKind::F32, FafEncoding::F32, {dim}, 0, {"model.language_model.norm.weight"});
    // lm_head dequantized from 6-bit FITQ2 -> Q8_G64 so 2-stage Act-PCA works natively
    add_plain("lm_head.weight", TaskKind::Q8FromFitq2, FafEncoding::Q8RowMajor, {vocab_size, dim}, kG8, {"lm_head"});

    const int64_t gdp_q_dim = gdp_hk * gdp_dk;
    const int64_t gdp_k_dim = gdp_hk * gdp_nh * gdp_dk;
    const int64_t gdp_v_dim = gdp_hv * gdp_nh * gdp_dv;
    const int64_t gdp_o_dim = gdp_hv * gdp_dv;
    const int64_t gdp_conv_c = gdp_q_dim + gdp_k_dim + gdp_v_dim;
    const int64_t q_dim = n_heads * head_dim;
    const int64_t kv_dim = n_kv_heads * head_dim;

    for (const auto &b : blocks) {
        const std::string bp = "blk." + std::to_string(b.idx) + ".";
        const std::string hp = "model.language_model.layers." + std::to_string(b.idx) + ".";

        add_plain(bp + "attn_read_logit", TaskKind::F32, FafEncoding::F32, {num_res}, 0, {hp + "attention_connection.reader.read_logit"});
        add_plain(bp + "attn_write_logit", TaskKind::F32, FafEncoding::F32, {num_res}, 0, {hp + "attention_connection.writer.write_logit"});
        add_plain(bp + "attn_ret_logit", TaskKind::F32, FafEncoding::F32, {num_res}, 0, {hp + "attention_connection.writer.retention_logit"});
        add_plain(bp + "attn_norm", TaskKind::F32, FafEncoding::F32, {dim}, 0, {hp + "attention_norm.weight"});

        if (b.mixer == 'M') {
            add_fitq2(bp + "gdp_in_proj", gdp_conv_c + gdp_o_dim, dim, 0, {
                {hp + "mixer.q_proj", gdp_q_dim},
                {hp + "mixer.k_proj", gdp_k_dim},
                {hp + "mixer.v_proj", gdp_v_dim},
                {hp + "mixer.o_gate_proj", gdp_o_dim},
            });
            add_plain(bp + "gdp_decay_beta", TaskKind::BF16, FafEncoding::BF16, {gdp_hv + gdp_hv * gdp_nh, dim}, 0,
                      {hp + "mixer.decay_proj.weight", hp + "mixer.beta_proj.weight"});
            add_plain(bp + "gdp_conv1d", TaskKind::F32, FafEncoding::F32, {gdp_conv_c, gdp_conv}, 0, {hp + "mixer.conv1d.weight"});
            add_plain(bp + "gdp_A_log", TaskKind::F32, FafEncoding::F32, {gdp_hv}, 0, {hp + "mixer.A_log"});
            add_plain(bp + "gdp_dt_bias", TaskKind::F32, FafEncoding::F32, {gdp_hv}, 0, {hp + "mixer.dt_bias"});
            add_plain(bp + "gdp_o_norm", TaskKind::F32, FafEncoding::F32, {gdp_o_dim}, 0, {hp + "mixer.o_norm.weight"});
            add_fitq2(bp + "gdp_wo", dim, gdp_o_dim, 0, {{hp + "mixer.o_proj", dim}});
        } else {
            add_fitq2(bp + "attn_qkv", q_dim + 2 * kv_dim, dim, 0, {
                {hp + "mixer.q_proj", q_dim},
                {hp + "mixer.k_proj", kv_dim},
                {hp + "mixer.v_proj", kv_dim},
            });
            add_fitq2(bp + "attn_wo", dim, q_dim, 0, {{hp + "mixer.o_proj", dim}});
            add_plain(bp + "idx_q_norm_w", TaskKind::F32, FafEncoding::F32, {dim}, 0, {hp + "mixer.indexer_q_input_norm.weight"});
            add_plain(bp + "idx_q_norm_b", TaskKind::F32, FafEncoding::F32, {dim}, 0, {hp + "mixer.indexer_q_input_norm.bias"});
            add_plain(bp + "idx_wq_b", TaskKind::Q8FromPlain, FafEncoding::Q8RowMajor, {idx_heads * idx_dim, dim}, kG8,
                      {hp + "mixer.indexer_wq_b.weight"});
            add_plain(bp + "idx_wk", TaskKind::BF16, FafEncoding::BF16, {idx_dim, dim}, 0, {hp + "mixer.indexer_wk.weight"});
            add_plain(bp + "idx_k_norm_w", TaskKind::F32, FafEncoding::F32, {idx_dim}, 0, {hp + "mixer.indexer_k_norm.weight"});
            add_plain(bp + "idx_k_norm_b", TaskKind::F32, FafEncoding::F32, {idx_dim}, 0, {hp + "mixer.indexer_k_norm.bias"});
            add_plain(bp + "idx_weights_proj", TaskKind::F32, FafEncoding::F32, {idx_heads, dim}, 0, {hp + "mixer.indexer_weights_proj.weight"});
        }

        if (b.ffn == '-') {
            add_plain(bp + "ffn_read_logit", TaskKind::F32, FafEncoding::F32, {num_res}, 0, {hp + "ffn_connection.reader.read_logit"});
            add_plain(bp + "ffn_write_logit", TaskKind::F32, FafEncoding::F32, {num_res}, 0, {hp + "ffn_connection.writer.write_logit"});
            add_plain(bp + "ffn_ret_logit", TaskKind::F32, FafEncoding::F32, {num_res}, 0, {hp + "ffn_connection.writer.retention_logit"});
            add_plain(bp + "ffn_norm", TaskKind::F32, FafEncoding::F32, {dim}, 0, {hp + "ffn_norm.weight"});
            add_fitq2(bp + "ffn_w1", hidden_dim, dim, 0, {{hp + "ffn.w1", hidden_dim}});
            add_fitq2(bp + "ffn_w2", dim, hidden_dim, 0, {{hp + "ffn.w2", dim}});
        } else if (b.ffn == 'E') {
            add_plain(bp + "ffn_read_logit", TaskKind::F32, FafEncoding::F32, {num_res}, 0, {hp + "ffn_connection.reader.read_logit"});
            add_plain(bp + "ffn_write_logit", TaskKind::F32, FafEncoding::F32, {num_res}, 0, {hp + "ffn_connection.writer.write_logit"});
            add_plain(bp + "ffn_ret_logit", TaskKind::F32, FafEncoding::F32, {num_res}, 0, {hp + "ffn_connection.writer.retention_logit"});
            add_plain(bp + "ffn_norm", TaskKind::F32, FafEncoding::F32, {dim}, 0, {hp + "ffn_norm.weight"});
            add_plain(bp + "moe_shortcut_read_logit", TaskKind::F32, FafEncoding::F32, {num_res}, 0, {hp + "ffn.shortcut_moe_reader.read_logit"});
            add_plain(bp + "moe_shortcut_pre_norm", TaskKind::F32, FafEncoding::F32, {dim}, 0, {hp + "ffn.shortcut_moe_pre_norm.weight"});
            add_plain(bp + "moe_gate", TaskKind::BF16, FafEncoding::BF16, {num_experts, dim}, 0, {hp + "ffn.gate.weight"});
            add_plain(bp + "moe_router_bias", TaskKind::F32, FafEncoding::F32, {num_experts}, 0, {hp + "ffn.router_biases"});
            add_fitq2(bp + "moe_down_proj", exp_latent, dim, 0, {{hp + "ffn.routed_expert_down_proj", exp_latent}});
            add_plain(bp + "moe_expert_norm", TaskKind::F32, FafEncoding::F32, {exp_latent}, 0, {hp + "ffn.routed_expert_norm.weight"});
            add_fitq2(bp + "moe_up_proj", dim, exp_latent, 0, {{hp + "ffn.routed_expert_up_proj", dim}});
            add_fitq2(bp + "shared_w1", exp_hidden, dim, 0, {{hp + "ffn.shared_w1", exp_hidden}});
            add_fitq2(bp + "shared_w2", dim, exp_hidden, 0, {{hp + "ffn.shared_w2", dim}});

            std::vector<std::pair<std::string, int64_t>> e_w1, e_w2;
            e_w1.reserve(static_cast<size_t>(num_experts));
            e_w2.reserve(static_cast<size_t>(num_experts));
            for (int64_t e = 0; e < num_experts; ++e) {
                e_w1.emplace_back(hp + "ffn.experts." + std::to_string(e) + ".w1", exp_hidden);
                e_w2.emplace_back(hp + "ffn.experts." + std::to_string(e) + ".w2", exp_latent);
            }
            add_fitq2(bp + "experts.w1", num_experts * exp_hidden, exp_latent, num_experts, e_w1);
            add_fitq2(bp + "experts.w2", num_experts * exp_latent, exp_hidden, num_experts, e_w2);
        }
    }

    // MTP head (s125 restored BF16 dense -> Q8_G64 + native FITQ2 routed experts)
    if (!truncated) {
        add_plain("mtp.linear", TaskKind::Q8FromPlain, FafEncoding::Q8RowMajor, {dim, dim * 2}, kG8, {"mtp.fc.weight"});
        add_plain("mtp.norm", TaskKind::F32, FafEncoding::F32, {dim}, 0, {"mtp.norm.weight"});
        add_plain("mtp.norm_e", TaskKind::F32, FafEncoding::F32, {dim}, 0, {"mtp.pre_fc_norm_embedding.weight"});
        add_plain("mtp.norm_h", TaskKind::F32, FafEncoding::F32, {dim}, 0, {"mtp.pre_fc_norm_hidden.weight"});

        const std::string mp = "mtp.layers.0.";
        const std::string bp = "mtp.0.";
        add_plain(bp + "attn_norm", TaskKind::F32, FafEncoding::F32, {dim}, 0, {mp + "attention_norm.weight"});
        add_plain(bp + "attn_qkv", TaskKind::Q8FromPlain, FafEncoding::Q8RowMajor, {q_dim + 2 * kv_dim, dim}, kG8,
                  {mp + "mixer.q_proj.weight", mp + "mixer.k_proj.weight", mp + "mixer.v_proj.weight"});
        add_plain(bp + "attn_wo", TaskKind::Q8FromPlain, FafEncoding::Q8RowMajor, {dim, q_dim}, kG8, {mp + "mixer.o_proj.weight"});
        add_plain(bp + "idx_q_norm_w", TaskKind::F32, FafEncoding::F32, {dim}, 0, {mp + "mixer.indexer_q_input_norm.weight"});
        add_plain(bp + "idx_q_norm_b", TaskKind::F32, FafEncoding::F32, {dim}, 0, {mp + "mixer.indexer_q_input_norm.bias"});
        add_plain(bp + "idx_wq_b", TaskKind::Q8FromPlain, FafEncoding::Q8RowMajor, {idx_heads * idx_dim, dim}, kG8,
                  {mp + "mixer.indexer_wq_b.weight"});
        add_plain(bp + "idx_wk", TaskKind::BF16, FafEncoding::BF16, {idx_dim, dim}, 0, {mp + "mixer.indexer_wk.weight"});
        add_plain(bp + "idx_k_norm_w", TaskKind::F32, FafEncoding::F32, {idx_dim}, 0, {mp + "mixer.indexer_k_norm.weight"});
        add_plain(bp + "idx_k_norm_b", TaskKind::F32, FafEncoding::F32, {idx_dim}, 0, {mp + "mixer.indexer_k_norm.bias"});
        add_plain(bp + "idx_weights_proj", TaskKind::F32, FafEncoding::F32, {idx_heads, dim}, 0, {mp + "mixer.indexer_weights_proj.weight"});

        add_plain(bp + "ffn_norm", TaskKind::F32, FafEncoding::F32, {dim}, 0, {mp + "ffn_norm.weight"});
        add_plain(bp + "moe_shortcut_pre_norm", TaskKind::F32, FafEncoding::F32, {dim}, 0, {mp + "ffn.shortcut_moe_pre_norm.weight"});
        add_plain(bp + "moe_gate", TaskKind::BF16, FafEncoding::BF16, {num_experts, dim}, 0, {mp + "ffn.gate.weight"});
        add_plain(bp + "moe_router_bias", TaskKind::F32, FafEncoding::F32, {num_experts}, 0, {mp + "ffn.router_biases"});
        add_plain(bp + "moe_down_proj", TaskKind::Q8FromPlain, FafEncoding::Q8RowMajor, {exp_latent, dim}, kG8,
                  {mp + "ffn.routed_expert_down_proj.weight"});
        add_plain(bp + "moe_expert_norm", TaskKind::F32, FafEncoding::F32, {exp_latent}, 0, {mp + "ffn.routed_expert_norm.weight"});
        add_plain(bp + "moe_up_proj", TaskKind::Q8FromPlain, FafEncoding::Q8RowMajor, {dim, exp_latent}, kG8,
                  {mp + "ffn.routed_expert_up_proj.weight"});
        add_plain(bp + "shared_w1", TaskKind::Q8FromPlain, FafEncoding::Q8RowMajor, {exp_hidden, dim}, kG8,
                  {mp + "ffn.shared_w1.weight"});
        add_plain(bp + "shared_w2", TaskKind::Q8FromPlain, FafEncoding::Q8RowMajor, {dim, exp_hidden}, kG8,
                  {mp + "ffn.shared_w2.weight"});

        std::vector<std::pair<std::string, int64_t>> e_w1, e_w2;
        e_w1.reserve(static_cast<size_t>(num_experts));
        e_w2.reserve(static_cast<size_t>(num_experts));
        for (int64_t e = 0; e < num_experts; ++e) {
            e_w1.emplace_back(mp + "ffn.experts." + std::to_string(e) + ".w1", exp_hidden);
            e_w2.emplace_back(mp + "ffn.experts." + std::to_string(e) + ".w2", exp_latent);
        }
        add_fitq2(bp + "experts.w1", num_experts * exp_hidden, exp_latent, num_experts, e_w1);
        add_fitq2(bp + "experts.w2", num_experts * exp_latent, exp_hidden, num_experts, e_w2);
    }

    // Build FafTensor plan
    std::vector<FafTensor> faf_tensors;
    faf_tensors.reserve(tasks.size());
    for (const auto &t : tasks) {
        FafTensor ft;
        ft.name = t.faf_name;
        ft.encoding = t.enc;
        ft.shape = t.shape;
        ft.group_size = t.group_size;
        ft.experts = t.experts;
        if (t.kind == TaskKind::Fitq2Native && t.experts == 0) {
            for (const auto &pp : t.fitq2_parts) {
                ft.parts.push_back({pp.base_name, pp.row_off, pp.rows});
            }
        }
        faf_tensors.push_back(std::move(ft));
    }

    std::printf("Planning %zu .faf tensors -> %s...\n", faf_tensors.size(), out_path.c_str());
    std::fflush(stdout);
    fs::create_directories(fs::path(out_path).parent_path());
    FafWriter writer(out_path, std::move(meta), std::move(faf_tensors));
    std::printf("Planned file size: %.2f GiB\n", static_cast<double>(writer.file_bytes()) / (1024.0 * 1024.0 * 1024.0));
    std::fflush(stdout);

    for (size_t i = 0; i < tasks.size(); ++i) {
        const auto &t = tasks[i];
        if (t.kind == TaskKind::F32) {
            int64_t total = 1;
            for (int64_t d : t.shape) total *= d;
            std::vector<float> buf(static_cast<size_t>(total));
            int64_t off = 0;
            for (const auto &s : t.src_names) {
                const auto &se = reader.get(s);
                int64_t n = se.info->numel();
                to_f32(se, buf.data() + off, n);
                se.file->drop_pages(*se.info);
                off += n;
            }
            FAF_CHECK(off == total, "F32 size mismatch for ", t.faf_name);
            writer.write(i, FafRole::Data, buf.data(), buf.size() * 4);
        } else if (t.kind == TaskKind::BF16) {
            int64_t total = 1;
            for (int64_t d : t.shape) total *= d;
            std::vector<uint16_t> buf(static_cast<size_t>(total));
            int64_t off = 0;
            for (const auto &s : t.src_names) {
                const auto &se = reader.get(s);
                int64_t n = se.info->numel();
                to_bf16(se, buf.data() + off, n);
                se.file->drop_pages(*se.info);
                off += n;
            }
            FAF_CHECK(off == total, "BF16 size mismatch for ", t.faf_name);
            writer.write(i, FafRole::Data, buf.data(), buf.size() * 2);
        } else if (t.kind == TaskKind::Q8FromPlain) {
            const int64_t N = t.shape[0], K = t.shape[1];
            std::vector<float> buf(static_cast<size_t>(N * K));
            int64_t off = 0;
            for (const auto &s : t.src_names) {
                const auto &se = reader.get(s);
                int64_t n = se.info->numel();
                to_f32(se, buf.data() + off, n);
                se.file->drop_pages(*se.info);
                off += n;
            }
            FAF_CHECK(off == N * K, "Q8 size mismatch for ", t.faf_name);
            Q8Weight q8 = quantize_q8_parallel(buf.data(), N, K, t.group_size, threads);
            writer.write(i, FafRole::Q, q8.q.data(), q8.q.size());
            writer.write(i, FafRole::Scale, q8.scale.data(), q8.scale.size() * 2);
            writer.write(i, FafRole::Min, q8.minv.data(), q8.minv.size() * 2);
        } else if (t.kind == TaskKind::Q8FromFitq2) {
            const int64_t N = t.shape[0], K = t.shape[1];
            std::printf("  Dequantizing FITQ2 %s [%lld, %lld] -> Q8_G64 (%d threads)...\n",
                        t.faf_name.c_str(), (long long)N, (long long)K, threads);
            std::fflush(stdout);
            std::vector<float> buf = dequant_fitq2_to_f32_parallel(reader, t.src_names[0], N, K, threads);
            Q8Weight q8 = quantize_q8_parallel(buf.data(), N, K, t.group_size, threads);
            writer.write(i, FafRole::Q, q8.q.data(), q8.q.size());
            writer.write(i, FafRole::Scale, q8.scale.data(), q8.scale.size() * 2);
            writer.write(i, FafRole::Min, q8.minv.data(), q8.minv.size() * 2);
        } else if (t.kind == TaskKind::Fitq2Native) {
            const int64_t N = t.shape[0], K = t.shape[1];
            const int64_t P = static_cast<int64_t>(t.fitq2_parts.size());
            const int64_t kt = K / 16;

            std::vector<uint8_t> q_buf(static_cast<size_t>(t.group_size));
            std::vector<float> su_buf(static_cast<size_t>(P * K));
            std::vector<float> sv_buf(static_cast<size_t>(N));
            std::vector<float> srow_buf(static_cast<size_t>(N));
            std::vector<Fitq2PartDesc> desc_buf(static_cast<size_t>(P));

            // Multi-threaded transpose [K/16, rows/16, tile_bytes] -> [rows/16, K/16, tile_bytes] + su/sv/srow copy
            const int nt_use = std::max(1, std::min(threads, static_cast<int>(P)));
            std::vector<std::thread> pool;
            for (int tid = 0; tid < nt_use; ++tid) {
                pool.emplace_back([&, tid]() {
                    for (int64_t p = tid; p < P; p += nt_use) {
                        const auto &pp = t.fitq2_parts[static_cast<size_t>(p)];
                        const auto &se_trel = reader.get(pp.base_name + ".trellis");
                        const auto &se_suh = reader.get(pp.base_name + ".suh");
                        const auto &se_svh = reader.get(pp.base_name + ".svh");
                        const auto &se_srow = reader.get(pp.base_name + ".fitq_srow");

                        const uint8_t *src = static_cast<const uint8_t *>(se_trel.file->data(*se_trel.info));
                        uint8_t *dst = q_buf.data() + pp.q_off;
                        const size_t tile_bytes = static_cast<size_t>(pp.words_u32) * 4u;
                        const int64_t nt_p = pp.rows / 16;
                        if (pp.code_id == fitq2::CODE_PLAIN8 && se_trel.info->shape.size() == 2) {
                            FAF_CHECK(se_trel.info->dtype == Dtype::U8 &&
                                          se_trel.info->shape[0] == pp.rows &&
                                          se_trel.info->shape[1] == K,
                                      "plain8 .trellis shape/dtype mismatch for ", pp.base_name);
                            for (int64_t tn = 0; tn < nt_p; ++tn) {
                                for (int64_t tk = 0; tk < kt; ++tk) {
                                    uint8_t *dst_tile = dst + (static_cast<size_t>(tn) * static_cast<size_t>(kt) + static_cast<size_t>(tk)) * tile_bytes;
                                    for (int64_t f = 0; f < 16; ++f) {
                                        const size_t src_row_off = static_cast<size_t>(tn * 16 + f) * static_cast<size_t>(K) + static_cast<size_t>(tk * 16);
                                        std::memcpy(dst_tile + static_cast<size_t>(f) * 16u, src + src_row_off, 16u);
                                    }
                                }
                            }
                        } else {
                            FAF_CHECK(se_trel.info->shape.size() == 3 &&
                                          se_trel.info->shape[0] == kt &&
                                          se_trel.info->shape[1] == nt_p &&
                                          static_cast<size_t>(se_trel.info->shape[2]) * 2u == tile_bytes,
                                      "trellis 3D shape mismatch for ", pp.base_name,
                                      " rank=", se_trel.info->shape.size());
                            for (int64_t tn = 0; tn < nt_p; ++tn) {
                                for (int64_t tk = 0; tk < kt; ++tk) {
                                    const size_t src_off = (static_cast<size_t>(tk) * static_cast<size_t>(nt_p) + static_cast<size_t>(tn)) * tile_bytes;
                                    const size_t dst_off = (static_cast<size_t>(tn) * static_cast<size_t>(kt) + static_cast<size_t>(tk)) * tile_bytes;
                                    std::memcpy(dst + dst_off, src + src_off, tile_bytes);
                                }
                            }
                        }

                        to_f32(se_suh, su_buf.data() + static_cast<size_t>(p) * static_cast<size_t>(K), K);
                        to_f32(se_svh, sv_buf.data() + static_cast<size_t>(pp.row_off), pp.rows);
                        to_f32(se_srow, srow_buf.data() + static_cast<size_t>(pp.row_off), pp.rows);

                        Fitq2PartDesc d;
                        d.q_off = pp.q_off;
                        d.row_off = static_cast<uint32_t>(pp.row_off);
                        d.rows = static_cast<uint32_t>(pp.rows);
                        d.code_id = pp.code_id;
                        d.words_u32 = pp.words_u32;
                        d.centre = pp.centre;
                        d.unit = pp.unit;
                        desc_buf[static_cast<size_t>(p)] = d;

                        se_trel.file->drop_pages(*se_trel.info);
                        se_suh.file->drop_pages(*se_suh.info);
                        se_svh.file->drop_pages(*se_svh.info);
                        se_srow.file->drop_pages(*se_srow.info);
                    }
                });
            }
            for (auto &th : pool) th.join();

            writer.write(i, FafRole::Q, q_buf.data(), q_buf.size());
            writer.write(i, FafRole::Su, su_buf.data(), su_buf.size() * 4);
            writer.write(i, FafRole::Sv, sv_buf.data(), sv_buf.size() * 4);
            writer.write(i, FafRole::Scale, srow_buf.data(), srow_buf.size() * 4);
            writer.write(i, FafRole::Min, desc_buf.data(), desc_buf.size() * sizeof(Fitq2PartDesc));
        }

        if ((i + 1) % 50 == 0 || i + 1 == tasks.size()) {
            std::printf("  [%zu / %zu] %s\n", i + 1, tasks.size(), t.faf_name.c_str());
            std::fflush(stdout);
        }
    }

    const uint64_t total_bytes = writer.file_bytes();
    writer.finish();
    std::printf("Done: %s (%.2f GiB, %zu tensors)\n", out_path.c_str(),
                static_cast<double>(total_bytes) / (1024.0 * 1024.0 * 1024.0), tasks.size());
    return 0;
}
