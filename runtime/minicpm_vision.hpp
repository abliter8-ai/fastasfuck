#pragma once

// Native HIP SigLIP + vit_merger + 2x2 Resampler vision tower for MiniCPM-o 5.5 (vision.faf).
// Zero Python/PyTorch dependencies; all dense GEMMs and full-sequence attention run on BF16 WMMA
// via kernels/vision.hpp.

#include "common/hip_runtime.hpp"
#include "kernels/norm.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/faf_loader.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace faf {

struct MiniCpmVisionDims {
    int64_t depth = 27;
    int64_t hidden = 1152;
    int64_t heads = 16;
    int64_t inter = 4304;
    int64_t patch_size = 14;
    int64_t pad_k = 592;
    int64_t pos_side = 70;
    int64_t insert_layer = 6;
    int64_t vit_merger_inter = 17216;
    int64_t out_hidden = 2048;
    float layer_norm_eps = 1e-6f;
    int64_t head_dim() const { return hidden / heads; }
};

struct MiniCpmVisionDebug {
    void *embed_out = nullptr;   // [H*W, hidden]
    void *layer5_out = nullptr;  // [H*W, hidden]
    void *merger_out = nullptr;  // [(H/2)*(W/2), hidden]
    void *post_ln_out = nullptr; // [(H/2)*(W/2), hidden]
};

struct MiniCpmVisionScratch {
    DeviceBuffer<uint8_t> pv_raw;      // [3 * P * N * P] BF16
    DeviceBuffer<uint8_t> unfolded;    // [N, pad_k] BF16
    DeviceBuffer<uint8_t> x;           // [N, hidden]
    DeviceBuffer<uint8_t> x2;          // [N, hidden] (window regroup / secondary stream)
    DeviceBuffer<uint8_t> ln;          // [N, hidden] (also reused for [N/4, 4*hidden])
    DeviceBuffer<uint8_t> qkv;         // [N, 3 * hidden]
    DeviceBuffer<uint8_t> proj;        // [N, hidden]
    DeviceBuffer<uint8_t> mlp;         // max([N, inter], [N/4, vit_merger_inter])
    DeviceBuffer<uint8_t> patch_res;   // [N/4, hidden]
    DeviceBuffer<uint8_t> out;         // [N/16, out_hidden]
    DeviceBuffer<int32_t> pos_ids;     // [N]
    DeviceBuffer<float> pos_ones;      // [N]
    int64_t max_patches = 0;
    int64_t cached_grid_h = 0, cached_grid_w = 0;

    void ensure(const MiniCpmVisionDims &d, int64_t grid_h, int64_t grid_w, kernels::Act act);
};

class MiniCpmVisionTower {
public:
    explicit MiniCpmVisionTower(const std::string &path, kernels::Act act = kernels::Act::BF16);

    const MiniCpmVisionDims &dims() const { return dims_; }
    kernels::Act act() const { return act_; }
    const std::string &path() const { return path_; }

    // pixel_values_dev: BF16 [3, patch_size, grid_h * grid_w * patch_size] on device.
    // Writes [(grid_h/4)*(grid_w/4), out_hidden] into scratch.out.
    void forward(const uint16_t *pixel_values_dev, int64_t grid_h, int64_t grid_w,
                 MiniCpmVisionScratch &scratch, hipStream_t stream,
                 const MiniCpmVisionDebug *debug = nullptr) const;

    static std::vector<int32_t> compute_nearest_pos_ids(int64_t grid_h, int64_t grid_w, int64_t pos_side);

private:
    struct SiglipBlock {
        const float *ln1_g = nullptr, *ln1_b = nullptr;
        const uint16_t *qkv_w = nullptr, *qkv_b = nullptr;
        const uint16_t *out_w = nullptr, *out_b = nullptr;
        const float *ln2_g = nullptr, *ln2_b = nullptr;
        const uint16_t *fc1_w = nullptr, *fc1_b = nullptr;
        const uint16_t *fc2_w = nullptr, *fc2_b = nullptr;
    };

    float *upload_wide(const std::string &name, int64_t n);
    void run_block(int64_t idx, void *x, int64_t n, MiniCpmVisionScratch &sc, hipStream_t stream) const;

    std::string path_;
    std::unique_ptr<FafDevice> w_;
    kernels::Act act_;
    MiniCpmVisionDims dims_;

    const uint16_t *patch_w_ = nullptr, *patch_b_ = nullptr;
    const uint16_t *pos_table_ = nullptr;
    std::vector<SiglipBlock> blocks_;

    // vit_merger
    const float *vm_ln1_g_ = nullptr, *vm_ln1_b_ = nullptr;
    const uint16_t *vm_qkv_w_ = nullptr, *vm_qkv_b_ = nullptr;
    const uint16_t *vm_out_w_ = nullptr, *vm_out_b_ = nullptr;
    const float *vm_pn_g_ = nullptr, *vm_pn_b_ = nullptr;
    const uint16_t *vm_l1_w_ = nullptr, *vm_l1_b_ = nullptr;
    const uint16_t *vm_l2_w_ = nullptr, *vm_l2_b_ = nullptr;

    // post_layernorm + resampler
    const float *post_g_ = nullptr, *post_b_ = nullptr;
    const float *res_pn_g_ = nullptr, *res_pn_b_ = nullptr;
    const uint16_t *res_l1_w_ = nullptr, *res_l1_b_ = nullptr;
    const uint16_t *res_l2_w_ = nullptr, *res_l2_b_ = nullptr;

    std::vector<DeviceBuffer<float>> widened_;
};

}  // namespace faf
