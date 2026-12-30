#include "formats/convert_qwen35moe.hpp"

#include "common/check.hpp"
#include "formats/convert_common.hpp"
#include "formats/faf.hpp"
#include "formats/safetensors.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace faf {
namespace {

namespace fs = std::filesystem;

std::string utc_now_iso() {
    std::time_t t = std::time(nullptr);
    std::tm tm{};
    gmtime_r(&t, &tm);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02dZ",
                  tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec);
    return buf;
}

class ShardSet {
public:
    explicit ShardSet(const std::string &dir) {
        std::vector<std::string> paths;
        for (const auto &e : fs::directory_iterator(dir)) {
            if (e.is_regular_file() && e.path().extension() == ".safetensors")
                paths.push_back(e.path().string());
        }
        std::sort(paths.begin(), paths.end());
        FAF_CHECK(!paths.empty(), "convert_qwen35moe --vision: no .safetensors files in '", dir, "'");
        for (const auto &p : paths) {
            auto sf = std::make_unique<SafetensorsFile>(p);
            const size_t idx = files_.size();
            for (const TensorInfo &ti : sf->tensors()) {
                index_[ti.name] = {idx, &ti};
            }
            files_.push_back(std::move(sf));
        }
    }

    bool has(const std::string &name) const { return index_.find(name) != index_.end(); }

    const TensorInfo &info(const std::string &name) const {
        auto it = index_.find(name);
        FAF_CHECK(it != index_.end(), "convert_qwen35moe --vision: missing tensor '", name, "'");
        return *it->second.second;
    }

    const uint8_t *bytes(const std::string &name) const {
        auto it = index_.find(name);
        FAF_CHECK(it != index_.end(), "convert_qwen35moe --vision: missing tensor '", name, "'");
        return static_cast<const uint8_t *>(files_[it->second.first]->data(*it->second.second));
    }

private:
    std::vector<std::unique_ptr<SafetensorsFile>> files_;
    std::unordered_map<std::string, std::pair<size_t, const TensorInfo *>> index_;
};

struct VisionItem {
    FafTensor tensor;
    std::vector<uint8_t> data;
};

VisionItem copy_bf16(const ShardSet &src, const std::string &name) {
    const TensorInfo &ti = src.info(name);
    FAF_CHECK(ti.dtype == Dtype::BF16, "convert_qwen35moe --vision: expected BF16 for '", name, "'");
    VisionItem item;
    item.tensor.name = name;
    item.tensor.encoding = FafEncoding::BF16;
    item.tensor.shape = ti.shape;
    item.tensor.components = faf_components(item.tensor);
    item.data.resize(ti.byte_length);
    std::memcpy(item.data.data(), src.bytes(name), ti.byte_length);
    return item;
}

VisionItem fuse_qkv_bf16(const ShardSet &src, const std::string &prefix, const std::string &suffix, bool is_weight) {
    const TensorInfo &tq = src.info(prefix + "q_proj." + suffix);
    const TensorInfo &tk = src.info(prefix + "k_proj." + suffix);
    const TensorInfo &tv = src.info(prefix + "v_proj." + suffix);
    FAF_CHECK(tq.dtype == Dtype::BF16 && tk.dtype == Dtype::BF16 && tv.dtype == Dtype::BF16,
              "convert_qwen35moe --vision: expected BF16 for ", prefix, "q/k/v_proj.", suffix);
    FAF_CHECK(tq.shape == tk.shape && tq.shape == tv.shape,
              "convert_qwen35moe --vision: q/k/v shape mismatch under ", prefix);
    VisionItem item;
    item.tensor.name = prefix + "qkv." + suffix;
    item.tensor.encoding = FafEncoding::BF16;
    if (is_weight) {
        FAF_CHECK(tq.shape.size() == 2, "convert_qwen35moe --vision: expected 2D q/k/v weight");
        item.tensor.shape = {tq.shape[0] * 3, tq.shape[1]};
    } else {
        FAF_CHECK(tq.shape.size() == 1, "convert_qwen35moe --vision: expected 1D q/k/v bias");
        item.tensor.shape = {tq.shape[0] * 3};
    }
    item.tensor.components = faf_components(item.tensor);
    item.data.resize(tq.byte_length + tk.byte_length + tv.byte_length);
    std::memcpy(item.data.data(), src.bytes(tq.name), tq.byte_length);
    std::memcpy(item.data.data() + tq.byte_length, src.bytes(tk.name), tk.byte_length);
    std::memcpy(item.data.data() + tq.byte_length + tk.byte_length, src.bytes(tv.name), tv.byte_length);
    return item;
}

VisionItem pad_patch_embed_bf16(const ShardSet &src, const std::string &name, int64_t pad_k) {
    const TensorInfo &ti = src.info(name);
    FAF_CHECK(ti.dtype == Dtype::BF16 && ti.shape.size() == 4,
              "convert_qwen35moe --vision: expected 4D BF16 patch_embedding.weight");
    const int64_t out_c = ti.shape[0];
    const int64_t raw_k = ti.shape[1] * ti.shape[2] * ti.shape[3];
    FAF_CHECK(pad_k >= raw_k && (pad_k % 16) == 0, "convert_qwen35moe --vision: bad pad_k");
    VisionItem item;
    item.tensor.name = name;
    item.tensor.encoding = FafEncoding::BF16;
    item.tensor.shape = {out_c, pad_k};
    item.tensor.components = faf_components(item.tensor);
    item.data.assign((size_t)(out_c * pad_k) * 2, 0);
    const uint8_t *raw = src.bytes(name);
    for (int64_t r = 0; r < out_c; ++r) {
        std::memcpy(item.data.data() + (size_t)(r * pad_k) * 2, raw + (size_t)(r * raw_k) * 2, (size_t)raw_k * 2);
    }
    return item;
}

void write_minicpm_vision_faf(const ConvertOptions &opt, const MiniCpmVisionConfig &vc, ConvertResult &res) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::string final_path = opt.out_dir + "/vision.faf";
    const std::string partial = final_path + ".partial";
    FAF_CHECK(!fs::exists(final_path), "convert_qwen35moe --vision: '", final_path, "' already exists");
    fs::create_directories(opt.out_dir);

    const ShardSet src(opt.src_dir);
    const int64_t raw_k = 3 * vc.patch_size * vc.patch_size;
    const int64_t pad_k = ((raw_k + 15) / 16) * 16;

    std::vector<VisionItem> items;
    items.reserve((size_t)(vc.depth * 10 + 32));

    // Embeddings
    items.push_back(pad_patch_embed_bf16(src, "vpm.embeddings.patch_embedding.weight", pad_k));
    items.push_back(copy_bf16(src, "vpm.embeddings.patch_embedding.bias"));
    items.push_back(copy_bf16(src, "vpm.embeddings.position_embedding.weight"));

    // 27 SigLIP encoder layers
    for (int64_t i = 0; i < vc.depth; ++i) {
        const std::string p = "vpm.encoder.layers." + std::to_string(i) + ".";
        items.push_back(copy_bf16(src, p + "layer_norm1.weight"));
        items.push_back(copy_bf16(src, p + "layer_norm1.bias"));
        items.push_back(fuse_qkv_bf16(src, p + "self_attn.", "weight", true));
        items.push_back(fuse_qkv_bf16(src, p + "self_attn.", "bias", false));
        items.push_back(copy_bf16(src, p + "self_attn.out_proj.weight"));
        items.push_back(copy_bf16(src, p + "self_attn.out_proj.bias"));
        items.push_back(copy_bf16(src, p + "layer_norm2.weight"));
        items.push_back(copy_bf16(src, p + "layer_norm2.bias"));
        items.push_back(copy_bf16(src, p + "mlp.fc1.weight"));
        items.push_back(copy_bf16(src, p + "mlp.fc1.bias"));
        items.push_back(copy_bf16(src, p + "mlp.fc2.weight"));
        items.push_back(copy_bf16(src, p + "mlp.fc2.bias"));
    }

    // vit_merger (inserted at layer insert_layer_id)
    {
        const std::string p = "vpm.vit_merger.";
        items.push_back(copy_bf16(src, p + "layer_norm1.weight"));
        items.push_back(copy_bf16(src, p + "layer_norm1.bias"));
        items.push_back(fuse_qkv_bf16(src, p + "self_attn.", "weight", true));
        items.push_back(fuse_qkv_bf16(src, p + "self_attn.", "bias", false));
        items.push_back(copy_bf16(src, p + "self_attn.out_proj.weight"));
        items.push_back(copy_bf16(src, p + "self_attn.out_proj.bias"));
        items.push_back(copy_bf16(src, p + "pre_norm.weight"));
        items.push_back(copy_bf16(src, p + "pre_norm.bias"));
        items.push_back(copy_bf16(src, p + "linear_1.weight"));
        items.push_back(copy_bf16(src, p + "linear_1.bias"));
        items.push_back(copy_bf16(src, p + "linear_2.weight"));
        items.push_back(copy_bf16(src, p + "linear_2.bias"));
    }

    // post_layernorm + resampler
    items.push_back(copy_bf16(src, "vpm.post_layernorm.weight"));
    items.push_back(copy_bf16(src, "vpm.post_layernorm.bias"));
    items.push_back(copy_bf16(src, "resampler.mlp.0.pre_norm.weight"));
    items.push_back(copy_bf16(src, "resampler.mlp.0.pre_norm.bias"));
    items.push_back(copy_bf16(src, "resampler.mlp.0.linear_1.weight"));
    items.push_back(copy_bf16(src, "resampler.mlp.0.linear_1.bias"));
    items.push_back(copy_bf16(src, "resampler.mlp.0.linear_2.weight"));
    items.push_back(copy_bf16(src, "resampler.mlp.0.linear_2.bias"));

    std::vector<FafTensor> tensors;
    tensors.reserve(items.size());
    uint64_t out_bytes = 0;
    for (const auto &it : items) {
        tensors.push_back(it.tensor);
        out_bytes += it.data.size();
    }

    std::map<std::string, std::string> meta = {
        {"arch", "qwen35moe"},
        {"kind", "vision"},
        {"vision_family", "minicpm_siglip"},
        {"layout", "bf16"},
        {"source_dir", opt.src_dir},
        {"source_fingerprint", checkpoint_fingerprint(opt.src_dir)},
        {"converter_git", opt.git},
        {"created", utc_now_iso()},
        {"depth", std::to_string(vc.depth)},
        {"hidden_size", std::to_string(vc.hidden_size)},
        {"num_heads", std::to_string(vc.num_heads)},
        {"intermediate_size", std::to_string(vc.intermediate_size)},
        {"patch_size", std::to_string(vc.patch_size)},
        {"image_size", std::to_string(vc.image_size)},
        {"insert_layer_id", std::to_string(vc.insert_layer_id)},
        {"out_hidden_size", std::to_string(vc.out_hidden_size)},
        {"layer_norm_eps", std::to_string(vc.layer_norm_eps)},
        {"complete", "yes"},
    };
    if (!vc.raw_json.empty()) meta["vision_config"] = vc.raw_json;

    FafWriter writer(partial, meta, tensors);
    for (size_t i = 0; i < items.size(); ++i) {
        writer.write(i, FafRole::Data, items[i].data.data(), items[i].data.size());
    }
    writer.finish();

    const int threads = opt.threads > 0 ? opt.threads : (int)std::max(1u, std::thread::hardware_concurrency());
    {
        const FafFile check(partial);
        FAF_CHECK(check.tensors().size() == tensors.size(), "convert_qwen35moe --vision: tensor count mismatch");
        check.verify_hashes(threads);
    }
    fs::rename(partial, final_path);
    res.vision_path = final_path;
    res.output_bytes += out_bytes;
    res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "convert_qwen35moe --vision: wrote %s (%zu tensors, %.2f MiB, verified) in %.2fs\n",
                 final_path.c_str(), tensors.size(), (double)out_bytes / (1024.0 * 1024.0), res.seconds);
}


VisionItem copy_conv1d_as_2d_bf16(const ShardSet &src, const std::string &name) {
    const TensorInfo &ti = src.info(name);
    FAF_CHECK(ti.dtype == Dtype::BF16 && ti.shape.size() == 3,
              "convert_qwen35moe --audio: expected 3D BF16 conv weight for '", name, "'");
    VisionItem item;
    item.tensor.name = name;
    item.tensor.encoding = FafEncoding::BF16;
    item.tensor.shape = {ti.shape[0], ti.shape[1] * ti.shape[2]};
    item.tensor.components = faf_components(item.tensor);
    item.data.resize(ti.byte_length);
    std::memcpy(item.data.data(), src.bytes(name), ti.byte_length);
    return item;
}

VisionItem fuse_whisper_qkv_bias_bf16(const ShardSet &src, const std::string &prefix) {
    const TensorInfo &tq = src.info(prefix + "q_proj.bias");
    const TensorInfo &tv = src.info(prefix + "v_proj.bias");
    FAF_CHECK(tq.dtype == Dtype::BF16 && tv.dtype == Dtype::BF16 && tq.shape == tv.shape && tq.shape.size() == 1,
              "convert_qwen35moe --audio: bad q/v bias under ", prefix);
    VisionItem item;
    item.tensor.name = prefix + "qkv.bias";
    item.tensor.encoding = FafEncoding::BF16;
    item.tensor.shape = {tq.shape[0] * 3};
    item.tensor.components = faf_components(item.tensor);
    item.data.assign(tq.byte_length * 3, 0);
    std::memcpy(item.data.data(), src.bytes(tq.name), tq.byte_length);
    // middle k_proj.bias stays zero
    std::memcpy(item.data.data() + tq.byte_length * 2, src.bytes(tv.name), tv.byte_length);
    return item;
}

void write_minicpm_audio_faf(const ConvertOptions &opt, int64_t out_hidden_size) {
    const std::string final_path = opt.out_dir + "/audio.faf";
    const std::string partial = final_path + ".partial";
    if (fs::exists(final_path)) return;
    const ShardSet src(opt.src_dir);
    if (!src.has("apm.conv1.weight")) return;

    const auto t0 = std::chrono::steady_clock::now();
    fs::create_directories(opt.out_dir);

    int64_t depth = 0;
    while (src.has("apm.layers." + std::to_string(depth) + ".fc1.weight")) ++depth;
    FAF_CHECK(depth > 0, "convert_qwen35moe --audio: no apm.layers found");

    const TensorInfo &c1 = src.info("apm.conv1.weight");
    const TensorInfo &pos = src.info("apm.embed_positions.weight");
    const TensorInfo &fc1 = src.info("apm.layers.0.fc1.weight");
    const int64_t d_model = c1.shape[0];
    const int64_t mel_bins = c1.shape[1];
    const int64_t ffn_dim = fc1.shape[0];
    const int64_t max_pos = pos.shape[0];

    std::vector<VisionItem> items;
    items.reserve((size_t)(depth * 12 + 16));

    items.push_back(copy_conv1d_as_2d_bf16(src, "apm.conv1.weight"));
    items.push_back(copy_bf16(src, "apm.conv1.bias"));
    items.push_back(copy_conv1d_as_2d_bf16(src, "apm.conv2.weight"));
    items.push_back(copy_bf16(src, "apm.conv2.bias"));
    items.push_back(copy_bf16(src, "apm.embed_positions.weight"));

    for (int64_t i = 0; i < depth; ++i) {
        const std::string p = "apm.layers." + std::to_string(i) + ".";
        items.push_back(copy_bf16(src, p + "self_attn_layer_norm.weight"));
        items.push_back(copy_bf16(src, p + "self_attn_layer_norm.bias"));
        items.push_back(fuse_qkv_bf16(src, p + "self_attn.", "weight", true));
        items.push_back(fuse_whisper_qkv_bias_bf16(src, p + "self_attn."));
        items.push_back(copy_bf16(src, p + "self_attn.out_proj.weight"));
        items.push_back(copy_bf16(src, p + "self_attn.out_proj.bias"));
        items.push_back(copy_bf16(src, p + "final_layer_norm.weight"));
        items.push_back(copy_bf16(src, p + "final_layer_norm.bias"));
        items.push_back(copy_bf16(src, p + "fc1.weight"));
        items.push_back(copy_bf16(src, p + "fc1.bias"));
        items.push_back(copy_bf16(src, p + "fc2.weight"));
        items.push_back(copy_bf16(src, p + "fc2.bias"));
    }

    items.push_back(copy_bf16(src, "apm.layer_norm.weight"));
    items.push_back(copy_bf16(src, "apm.layer_norm.bias"));
    items.push_back(copy_bf16(src, "audio_projection_layer.linear1.weight"));
    items.push_back(copy_bf16(src, "audio_projection_layer.linear1.bias"));
    items.push_back(copy_bf16(src, "audio_projection_layer.linear2.weight"));
    items.push_back(copy_bf16(src, "audio_projection_layer.linear2.bias"));

    std::vector<FafTensor> tensors;
    tensors.reserve(items.size());
    uint64_t out_bytes = 0;
    for (const auto &it : items) {
        tensors.push_back(it.tensor);
        out_bytes += it.data.size();
    }

    std::map<std::string, std::string> meta = {
        {"arch", "qwen35moe"},
        {"kind", "audio"},
        {"audio_family", "minicpm_whisper"},
        {"layout", "bf16"},
        {"source_dir", opt.src_dir},
        {"source_fingerprint", checkpoint_fingerprint(opt.src_dir)},
        {"converter_git", opt.git},
        {"created", utc_now_iso()},
        {"depth", std::to_string(depth)},
        {"d_model", std::to_string(d_model)},
        {"num_heads", "16"},
        {"ffn_dim", std::to_string(ffn_dim)},
        {"mel_bins", std::to_string(mel_bins)},
        {"max_positions", std::to_string(max_pos)},
        {"audio_pool_step", "5"},
        {"out_hidden_size", std::to_string(out_hidden_size)},
        {"layer_norm_eps", "1e-5"},
        {"complete", "yes"},
    };

    FafWriter writer(partial, meta, tensors);
    for (size_t i = 0; i < items.size(); ++i) {
        writer.write(i, FafRole::Data, items[i].data.data(), items[i].data.size());
    }
    writer.finish();

    const int threads = opt.threads > 0 ? opt.threads : (int)std::max(1u, std::thread::hardware_concurrency());
    {
        const FafFile check(partial);
        FAF_CHECK(check.tensors().size() == tensors.size(), "convert_qwen35moe --audio: tensor count mismatch");
        check.verify_hashes(threads);
    }
    fs::rename(partial, final_path);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "convert_qwen35moe --audio: wrote %s (%zu tensors, %.2f MiB, verified) in %.2fs\n",
                 final_path.c_str(), tensors.size(), (double)out_bytes / (1024.0 * 1024.0), secs);
}

}  // namespace

ConvertResult convert_qwen35moe(const ConvertOptions &opt, const Qwen35MoeTextConfig &text,
                                const MiniCpmVisionConfig &vision) {
    if (opt.tower_only) {
        FAF_CHECK(opt.vision, "convert_qwen35moe --tower-only requires --vision");
        ConvertResult res;
        if (!fs::exists(opt.out_dir + "/vision.faf")) write_minicpm_vision_faf(opt, vision, res);
        write_minicpm_audio_faf(opt, vision.out_hidden_size);
        return res;
    }

    ConvertOptions text_opt = opt;
    text_opt.vision = false;  // MiniCPM vision tower is written by write_minicpm_vision_faf below

    detail::ConvertArchSpec spec;
    spec.arch = Arch::Qwen35Moe;
    spec.arch_name = "qwen35moe";
    spec.banner = "faf converter \u00b7 Qwen3.5-MoE (qwen35moe) -> faf v";
    spec.ht4_allows_experts = false;
    spec.use_prebuilt_in_plan = true;
    spec.extra_meta = {
        {"top_k", std::to_string(text.top_k)},
        {"trained_positions", std::to_string(text.trained_positions)},
        {"rope_theta", std::to_string(text.rope_theta)},
        {"partial_rotary_factor", std::to_string(text.partial_rotary_factor)},
        {"rms_norm_eps", std::to_string(text.rms_norm_eps)},
        {"gdn_gate_act", text.gdn_gate_act},
    };
    ConvertResult res = detail::convert_qwen4_impl(text_opt, spec);
    if (opt.vision && !opt.plan_only) {
        write_minicpm_vision_faf(opt, vision, res);
        write_minicpm_audio_faf(opt, vision.out_hidden_size);
    }
    return res;
}

}  // namespace faf
