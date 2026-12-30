#include "runtime/minicpm_vision.hpp"

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "kernels/residual.hpp"
#include "kernels/vision.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace faf {

void MiniCpmVisionScratch::ensure(const MiniCpmVisionDims &d, int64_t grid_h, int64_t grid_w, kernels::Act act) {
    const int64_t n = grid_h * grid_w;
    if (n <= max_patches) return;
    const size_t es = (act == kernels::Act::F32) ? 4 : 2;
    const int64_t n4 = (n + 3) / 4;
    const int64_t n16 = (n + 15) / 16;

    pv_raw = DeviceBuffer<uint8_t>((size_t)(3 * d.patch_size * n * d.patch_size) * 2, "minicpm_vis.pv_raw");
    unfolded = DeviceBuffer<uint8_t>((size_t)(n * d.pad_k) * 2, "minicpm_vis.unfolded");
    x = DeviceBuffer<uint8_t>((size_t)(n * d.hidden) * es, "minicpm_vis.x");
    x2 = DeviceBuffer<uint8_t>((size_t)(n * d.hidden) * es, "minicpm_vis.x2");
    ln = DeviceBuffer<uint8_t>((size_t)std::max(n * d.hidden, n4 * 4 * d.hidden) * es, "minicpm_vis.ln");
    qkv = DeviceBuffer<uint8_t>((size_t)(n * 3 * d.hidden) * es, "minicpm_vis.qkv");
    proj = DeviceBuffer<uint8_t>((size_t)(n * d.hidden) * es, "minicpm_vis.proj");
    const int64_t mlp_elems = std::max(n * d.inter, std::max(n4 * d.vit_merger_inter, n16 * 4 * d.hidden));
    mlp = DeviceBuffer<uint8_t>((size_t)mlp_elems * es, "minicpm_vis.mlp");
    patch_res = DeviceBuffer<uint8_t>((size_t)(n4 * d.hidden) * es, "minicpm_vis.patch_res");
    out = DeviceBuffer<uint8_t>((size_t)(n16 * d.out_hidden) * es, "minicpm_vis.out");
    pos_ids = DeviceBuffer<int32_t>((size_t)n, "minicpm_vis.pos_ids");
    pos_ones = DeviceBuffer<float>((size_t)n, "minicpm_vis.pos_ones");

    std::vector<float> ones((size_t)n, 1.0f);
    FAF_HIP_CHECK(hipMemcpy(pos_ones.get(), ones.data(), (size_t)n * sizeof(float), hipMemcpyHostToDevice), "pos_ones H2D");
    max_patches = n;
}

std::vector<int32_t> MiniCpmVisionTower::compute_nearest_pos_ids(int64_t grid_h, int64_t grid_w, int64_t pos_side) {
    std::vector<float> boundaries;
    boundaries.reserve((size_t)pos_side);
    const float step = 1.0f / (float)pos_side;
    for (int64_t k = 1; k < pos_side; ++k) {
        boundaries.push_back((float)k * step);
    }
    auto bucketize_right = [&](float v) -> int32_t {
        int32_t lo = 0, hi = (int32_t)boundaries.size();
        while (lo < hi) {
            const int32_t mid = (lo + hi) / 2;
            if (boundaries[(size_t)mid] <= v) lo = mid + 1;
            else hi = mid;
        }
        return std::min(lo, (int32_t)(pos_side - 1));
    };
    std::vector<int32_t> ids((size_t)(grid_h * grid_w));
    for (int64_t r = 0; r < grid_h; ++r) {
        const int32_t bh = bucketize_right((float)r / (float)grid_h);
        for (int64_t c = 0; c < grid_w; ++c) {
            const int32_t bw = bucketize_right((float)c / (float)grid_w);
            ids[(size_t)(r * grid_w + c)] = bh * (int32_t)pos_side + bw;
        }
    }
    return ids;
}

float *MiniCpmVisionTower::upload_wide(const std::string &name, int64_t n) {
    const uint16_t *dev = w_->bf16(name, {n});
    std::vector<uint16_t> host_bits((size_t)n);
    FAF_HIP_CHECK(hipMemcpy(host_bits.data(), dev, (size_t)n * sizeof(uint16_t), hipMemcpyDeviceToHost), "norm D2H");
    std::vector<float> wide((size_t)n);
    for (int64_t i = 0; i < n; ++i) wide[(size_t)i] = bf16_bits_to_f32(host_bits[(size_t)i]);
    DeviceBuffer<float> buf((size_t)n, "minicpm_vis.norm");
    FAF_HIP_CHECK(hipMemcpy(buf.get(), wide.data(), (size_t)n * sizeof(float), hipMemcpyHostToDevice), "norm H2D");
    float *ptr = buf.get();
    widened_.push_back(std::move(buf));
    return ptr;
}

MiniCpmVisionTower::MiniCpmVisionTower(const std::string &path, kernels::Act act)
    : path_(path), w_(std::make_unique<FafDevice>(path)), act_(act) {
    FAF_CHECK(act_ == kernels::Act::BF16, "MiniCpmVisionTower: currently expects Act::BF16");
    const FafFile &f = w_->file();
    FAF_CHECK(f.meta("kind") == "vision", "MiniCpmVisionTower: '", path, "' is not a vision.faf");

    const auto get_i64 = [&](const char *k, int64_t def) {
        auto it = f.meta().find(k);
        return (it != f.meta().end()) ? std::stoll(it->second) : def;
    };
    dims_.depth = get_i64("depth", 27);
    dims_.hidden = get_i64("hidden_size", 1152);
    dims_.heads = get_i64("num_heads", 16);
    dims_.inter = get_i64("intermediate_size", 4304);
    dims_.patch_size = get_i64("patch_size", 14);
    dims_.insert_layer = get_i64("insert_layer_id", 6);
    dims_.out_hidden = get_i64("out_hidden_size", 2048);
    if (auto it = f.meta().find("layer_norm_eps"); it != f.meta().end()) {
        dims_.layer_norm_eps = std::stof(it->second);
    }

    const int64_t d = dims_.hidden;
    const FafTensor &pw = f.get("vpm.embeddings.patch_embedding.weight");
    FAF_CHECK(pw.shape.size() == 2 && pw.shape[0] == d, "MiniCpmVisionTower: bad patch_embedding.weight");
    dims_.pad_k = pw.shape[1];
    patch_w_ = w_->bf16(pw.name, {d, dims_.pad_k});
    patch_b_ = w_->bf16("vpm.embeddings.patch_embedding.bias", {d});

    const FafTensor &pt = f.get("vpm.embeddings.position_embedding.weight");
    FAF_CHECK(pt.shape.size() == 2 && pt.shape[1] == d, "MiniCpmVisionTower: bad position_embedding");
    dims_.pos_side = (int64_t)std::llround(std::sqrt((double)pt.shape[0]));
    FAF_CHECK(dims_.pos_side * dims_.pos_side == pt.shape[0], "MiniCpmVisionTower: non-square position table");
    pos_table_ = w_->bf16(pt.name, {pt.shape[0], d});

    blocks_.resize((size_t)dims_.depth);
    for (int64_t i = 0; i < dims_.depth; ++i) {
        const std::string p = "vpm.encoder.layers." + std::to_string(i) + ".";
        SiglipBlock &b = blocks_[(size_t)i];
        b.ln1_g = upload_wide(p + "layer_norm1.weight", d);
        b.ln1_b = upload_wide(p + "layer_norm1.bias", d);
        b.qkv_w = w_->bf16(p + "self_attn.qkv.weight", {3 * d, d});
        b.qkv_b = w_->bf16(p + "self_attn.qkv.bias", {3 * d});
        b.out_w = w_->bf16(p + "self_attn.out_proj.weight", {d, d});
        b.out_b = w_->bf16(p + "self_attn.out_proj.bias", {d});
        b.ln2_g = upload_wide(p + "layer_norm2.weight", d);
        b.ln2_b = upload_wide(p + "layer_norm2.bias", d);
        b.fc1_w = w_->bf16(p + "mlp.fc1.weight", {dims_.inter, d});
        b.fc1_b = w_->bf16(p + "mlp.fc1.bias", {dims_.inter});
        b.fc2_w = w_->bf16(p + "mlp.fc2.weight", {d, dims_.inter});
        b.fc2_b = w_->bf16(p + "mlp.fc2.bias", {d});
    }

    // vit_merger
    vm_ln1_g_ = upload_wide("vpm.vit_merger.layer_norm1.weight", d);
    vm_ln1_b_ = upload_wide("vpm.vit_merger.layer_norm1.bias", d);
    vm_qkv_w_ = w_->bf16("vpm.vit_merger.self_attn.qkv.weight", {3 * d, d});
    vm_qkv_b_ = w_->bf16("vpm.vit_merger.self_attn.qkv.bias", {3 * d});
    vm_out_w_ = w_->bf16("vpm.vit_merger.self_attn.out_proj.weight", {d, d});
    vm_out_b_ = w_->bf16("vpm.vit_merger.self_attn.out_proj.bias", {d});
    vm_pn_g_ = upload_wide("vpm.vit_merger.pre_norm.weight", 4 * d);
    vm_pn_b_ = upload_wide("vpm.vit_merger.pre_norm.bias", 4 * d);
    const FafTensor &vml1 = f.get("vpm.vit_merger.linear_1.weight");
    dims_.vit_merger_inter = vml1.shape[0];
    vm_l1_w_ = w_->bf16(vml1.name, {dims_.vit_merger_inter, 4 * d});
    vm_l1_b_ = w_->bf16("vpm.vit_merger.linear_1.bias", {dims_.vit_merger_inter});
    vm_l2_w_ = w_->bf16("vpm.vit_merger.linear_2.weight", {d, dims_.vit_merger_inter});
    vm_l2_b_ = w_->bf16("vpm.vit_merger.linear_2.bias", {d});

    // post_layernorm + resampler
    post_g_ = upload_wide("vpm.post_layernorm.weight", d);
    post_b_ = upload_wide("vpm.post_layernorm.bias", d);
    res_pn_g_ = upload_wide("resampler.mlp.0.pre_norm.weight", 4 * d);
    res_pn_b_ = upload_wide("resampler.mlp.0.pre_norm.bias", 4 * d);
    res_l1_w_ = w_->bf16("resampler.mlp.0.linear_1.weight", {4 * d, 4 * d});
    res_l1_b_ = w_->bf16("resampler.mlp.0.linear_1.bias", {4 * d});
    res_l2_w_ = w_->bf16("resampler.mlp.0.linear_2.weight", {dims_.out_hidden, 4 * d});
    res_l2_b_ = w_->bf16("resampler.mlp.0.linear_2.bias", {dims_.out_hidden});
}

void MiniCpmVisionTower::run_block(int64_t idx, void *x, int64_t n, MiniCpmVisionScratch &sc,
                                   hipStream_t stream) const {
    const SiglipBlock &b = blocks_[(size_t)idx];
    const int64_t d = dims_.hidden;
    kernels::vision_layernorm(x, b.ln1_g, b.ln1_b, sc.ln.get(), n, d, dims_.layer_norm_eps, act_, stream);
    kernels::vision_linear_bias(sc.ln.get(), b.qkv_w, b.qkv_b, sc.qkv.get(), n, 3 * d, d, act_, stream);
    kernels::vision_attn(sc.qkv.get(), sc.proj.get(), n, dims_.heads, dims_.head_dim(), act_, stream);
    kernels::vision_linear_bias(sc.proj.get(), b.out_w, b.out_b, sc.ln.get(), n, d, d, act_, stream);
    kernels::residual_add(x, sc.ln.get(), n * d, act_, stream);

    kernels::vision_layernorm(x, b.ln2_g, b.ln2_b, sc.ln.get(), n, d, dims_.layer_norm_eps, act_, stream);
    kernels::vision_linear_bias(sc.ln.get(), b.fc1_w, b.fc1_b, sc.mlp.get(), n, dims_.inter, d, act_, stream);
    kernels::vision_gelu(sc.mlp.get(), n * dims_.inter, kernels::VisionGelu::Tanh, act_, stream);
    kernels::vision_linear_bias(sc.mlp.get(), b.fc2_w, b.fc2_b, sc.ln.get(), n, d, dims_.inter, act_, stream);
    kernels::residual_add(x, sc.ln.get(), n * d, act_, stream);
}

void MiniCpmVisionTower::forward(const uint16_t *pixel_values_dev, int64_t grid_h, int64_t grid_w,
                                 MiniCpmVisionScratch &sc, hipStream_t stream,
                                 const MiniCpmVisionDebug *debug) const {
    FAF_CHECK(grid_h >= 4 && grid_w >= 4 && (grid_h % 4) == 0 && (grid_w % 4) == 0,
              "MiniCpmVisionTower: grid (", grid_h, ", ", grid_w, ") must be divisible by 4");
    sc.ensure(dims_, grid_h, grid_w, act_);

    const int64_t n = grid_h * grid_w;
    const int64_t d = dims_.hidden;
    const size_t es = 2;

    if (sc.cached_grid_h != grid_h || sc.cached_grid_w != grid_w) {
        const std::vector<int32_t> pos_ids = compute_nearest_pos_ids(grid_h, grid_w, dims_.pos_side);
        FAF_HIP_CHECK(hipMemcpy(sc.pos_ids.get(), pos_ids.data(), (size_t)n * sizeof(int32_t),
                                hipMemcpyHostToDevice), "pos_ids H2D");
        sc.cached_grid_h = grid_h;
        sc.cached_grid_w = grid_w;
    }
    kernels::minicpm_patch_unfold_pad(pixel_values_dev, reinterpret_cast<uint16_t *>(sc.unfolded.get()),
                                      n, dims_.patch_size, dims_.pad_k, stream);
    kernels::vision_linear_bias(sc.unfolded.get(), patch_w_, patch_b_, sc.x.get(),
                                n, d, dims_.pad_k, act_, stream);
    kernels::vision_pos_add(sc.x.get(), pos_table_, sc.pos_ids.get(), sc.pos_ones.get(),
                            sc.x.get(), n, d, 1, act_, stream);
    if (debug && debug->embed_out) {
        FAF_HIP_CHECK(hipMemcpyAsync(debug->embed_out, sc.x.get(), (size_t)(n * d) * es,
                                     hipMemcpyDeviceToDevice, stream), "debug D2D");
    }

    for (int64_t i = 0; i <= dims_.insert_layer; ++i) {
        run_block(i, sc.x.get(), n, sc, stream);
        if (i == 5 && debug && debug->layer5_out) {
            FAF_HIP_CHECK(hipMemcpyAsync(debug->layer5_out, sc.x.get(), (size_t)(n * d) * es,
                                         hipMemcpyDeviceToDevice, stream), "debug D2D");
        }
    }

    const int64_t num_win = n / 4;
    kernels::minicpm_window_2x2_regroup(sc.x.get(), sc.x2.get(), grid_h, grid_w, d, act_, stream);
    kernels::vision_layernorm(sc.x2.get(), vm_ln1_g_, vm_ln1_b_, sc.ln.get(), n, d, dims_.layer_norm_eps, act_, stream);
    kernels::vision_linear_bias(sc.ln.get(), vm_qkv_w_, vm_qkv_b_, sc.qkv.get(), n, 3 * d, d, act_, stream);
    kernels::minicpm_window4_attn(sc.qkv.get(), sc.proj.get(), num_win, dims_.heads, dims_.head_dim(), act_, stream);
    kernels::vision_linear_bias(sc.proj.get(), vm_out_w_, vm_out_b_, sc.ln.get(), n, d, d, act_, stream);
    kernels::residual_add(sc.x2.get(), sc.ln.get(), n * d, act_, stream);
    kernels::minicpm_mean4(sc.x2.get(), sc.patch_res.get(), num_win, d, act_, stream);

    kernels::vision_layernorm(sc.x2.get(), vm_pn_g_, vm_pn_b_, sc.ln.get(), num_win, 4 * d,
                              dims_.layer_norm_eps, act_, stream);
    kernels::vision_linear_bias(sc.ln.get(), vm_l1_w_, vm_l1_b_, sc.mlp.get(),
                                num_win, dims_.vit_merger_inter, 4 * d, act_, stream);
    kernels::vision_gelu(sc.mlp.get(), num_win * dims_.vit_merger_inter, kernels::VisionGelu::Tanh, act_, stream);
    kernels::vision_linear_bias(sc.mlp.get(), vm_l2_w_, vm_l2_b_, sc.x.get(),
                                num_win, d, dims_.vit_merger_inter, act_, stream);
    kernels::residual_add(sc.x.get(), sc.patch_res.get(), num_win * d, act_, stream);
    if (debug && debug->merger_out) {
        FAF_HIP_CHECK(hipMemcpyAsync(debug->merger_out, sc.x.get(), (size_t)(num_win * d) * es,
                                     hipMemcpyDeviceToDevice, stream), "debug D2D");
    }

    for (int64_t i = dims_.insert_layer + 1; i < dims_.depth; ++i) {
        run_block(i, sc.x.get(), num_win, sc, stream);
    }
    kernels::vision_layernorm(sc.x.get(), post_g_, post_b_, sc.x.get(), num_win, d, dims_.layer_norm_eps, act_, stream);
    if (debug && debug->post_ln_out) {
        FAF_HIP_CHECK(hipMemcpyAsync(debug->post_ln_out, sc.x.get(), (size_t)(num_win * d) * es,
                                     hipMemcpyDeviceToDevice, stream), "debug D2D");
    }

    const int64_t out_n = num_win / 4;
    kernels::minicpm_window_2x2_regroup(sc.x.get(), sc.x2.get(), grid_h / 2, grid_w / 2, d, act_, stream);
    kernels::vision_layernorm(sc.x2.get(), res_pn_g_, res_pn_b_, sc.ln.get(), out_n, 4 * d,
                              dims_.layer_norm_eps, act_, stream);
    kernels::vision_linear_bias(sc.ln.get(), res_l1_w_, res_l1_b_, sc.mlp.get(),
                                out_n, 4 * d, 4 * d, act_, stream);
    kernels::vision_gelu(sc.mlp.get(), out_n * 4 * d, kernels::VisionGelu::Erf, act_, stream);
    kernels::vision_linear_bias(sc.mlp.get(), res_l2_w_, res_l2_b_, sc.out.get(),
                                out_n, dims_.out_hidden, 4 * d, act_, stream);
}

}  // namespace faf
