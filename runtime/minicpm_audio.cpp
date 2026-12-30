#include "runtime/minicpm_audio.hpp"

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "kernels/residual.hpp"
#include "kernels/vision.hpp"

#include <algorithm>
#include <numeric>

namespace faf {

void MiniCpmAudioState::ensure(const MiniCpmAudioDims &d, int64_t t_mel, kernels::Act act) {
    const size_t es = (act == kernels::Act::F32) ? 4 : 2;
    if (k_cache.empty()) {
        k_cache.resize((size_t)d.depth);
        v_cache.resize((size_t)d.depth);
        for (int64_t i = 0; i < d.depth; ++i) {
            k_cache[(size_t)i] = DeviceBuffer<uint8_t>((size_t)(d.max_pos * d.d_model) * es, "minicpm_aud.k");
            v_cache[(size_t)i] = DeviceBuffer<uint8_t>((size_t)(d.max_pos * d.d_model) * es, "minicpm_aud.v");
        }
    }
    if (t_mel <= max_t_mel) return;
    const int64_t t_seq = (t_mel + 1) / 2;
    const int64_t t_out = std::max<int64_t>(1, t_seq / d.pool_step);

    mel_raw = DeviceBuffer<uint8_t>((size_t)(d.mel_bins * t_mel) * 2, "minicpm_aud.mel");
    col1 = DeviceBuffer<uint8_t>((size_t)(t_mel * d.mel_bins * 3) * 2, "minicpm_aud.col1");
    c1_out = DeviceBuffer<uint8_t>((size_t)(t_mel * d.d_model) * es, "minicpm_aud.c1");
    col2 = DeviceBuffer<uint8_t>((size_t)(t_seq * d.d_model * 3) * 2, "minicpm_aud.col2");
    x = DeviceBuffer<uint8_t>((size_t)(t_seq * d.d_model) * es, "minicpm_aud.x");
    ln = DeviceBuffer<uint8_t>((size_t)(t_seq * d.d_model) * es, "minicpm_aud.ln");
    qkv = DeviceBuffer<uint8_t>((size_t)(t_seq * 3 * d.d_model) * es, "minicpm_aud.qkv");
    proj = DeviceBuffer<uint8_t>((size_t)(t_seq * d.d_model) * es, "minicpm_aud.proj");
    ffn = DeviceBuffer<uint8_t>((size_t)(t_seq * d.ffn_dim) * es, "minicpm_aud.ffn");
    mm1 = DeviceBuffer<uint8_t>((size_t)(t_seq * d.out_hidden) * es, "minicpm_aud.mm1");
    mm2 = DeviceBuffer<uint8_t>((size_t)(t_seq * d.out_hidden) * es, "minicpm_aud.mm2");
    out = DeviceBuffer<uint8_t>((size_t)(t_out * d.out_hidden) * es, "minicpm_aud.out");
    pos_ids = DeviceBuffer<int32_t>((size_t)d.max_pos, "minicpm_aud.pos_ids");
    pos_ones = DeviceBuffer<float>((size_t)d.max_pos, "minicpm_aud.pos_ones");

    std::vector<int32_t> iota((size_t)d.max_pos);
    std::iota(iota.begin(), iota.end(), 0);
    std::vector<float> ones((size_t)d.max_pos, 1.0f);
    FAF_HIP_CHECK(hipMemcpy(pos_ids.get(), iota.data(), (size_t)d.max_pos * sizeof(int32_t), hipMemcpyHostToDevice), "aud pos_ids");
    FAF_HIP_CHECK(hipMemcpy(pos_ones.get(), ones.data(), (size_t)d.max_pos * sizeof(float), hipMemcpyHostToDevice), "aud pos_ones");
    max_t_mel = t_mel;
}

float *MiniCpmAudioTower::upload_wide(const std::string &name, int64_t n) {
    const uint16_t *dev = w_->bf16(name, {n});
    std::vector<uint16_t> host_bits((size_t)n);
    FAF_HIP_CHECK(hipMemcpy(host_bits.data(), dev, (size_t)n * sizeof(uint16_t), hipMemcpyDeviceToHost), "aud norm D2H");
    std::vector<float> wide((size_t)n);
    for (int64_t i = 0; i < n; ++i) wide[(size_t)i] = bf16_bits_to_f32(host_bits[(size_t)i]);
    DeviceBuffer<float> buf((size_t)n, "minicpm_aud.norm");
    FAF_HIP_CHECK(hipMemcpy(buf.get(), wide.data(), (size_t)n * sizeof(float), hipMemcpyHostToDevice), "aud norm H2D");
    float *ptr = buf.get();
    widened_.push_back(std::move(buf));
    return ptr;
}

MiniCpmAudioTower::MiniCpmAudioTower(const std::string &path, kernels::Act act)
    : path_(path), w_(std::make_unique<FafDevice>(path)), act_(act) {
    FAF_CHECK(act_ == kernels::Act::BF16, "MiniCpmAudioTower: expects Act::BF16");
    const FafFile &f = w_->file();
    FAF_CHECK(f.meta("kind") == "audio", "MiniCpmAudioTower: '", path, "' is not an audio.faf");

    const auto get_i64 = [&](const char *k, int64_t def) {
        auto it = f.meta().find(k);
        return (it != f.meta().end()) ? std::stoll(it->second) : def;
    };
    dims_.depth = get_i64("depth", 24);
    dims_.d_model = get_i64("d_model", 1024);
    dims_.heads = get_i64("num_heads", 16);
    dims_.ffn_dim = get_i64("ffn_dim", 4096);
    dims_.mel_bins = get_i64("mel_bins", 80);
    dims_.max_pos = get_i64("max_positions", 1500);
    dims_.pool_step = get_i64("audio_pool_step", 5);
    dims_.out_hidden = get_i64("out_hidden_size", 2048);
    if (auto it = f.meta().find("layer_norm_eps"); it != f.meta().end()) {
        dims_.layer_norm_eps = std::stof(it->second);
    }

    const int64_t d = dims_.d_model;
    conv1_w_ = w_->bf16("apm.conv1.weight", {d, dims_.mel_bins * 3});
    conv1_b_ = w_->bf16("apm.conv1.bias", {d});
    conv2_w_ = w_->bf16("apm.conv2.weight", {d, d * 3});
    conv2_b_ = w_->bf16("apm.conv2.bias", {d});
    pos_table_ = w_->bf16("apm.embed_positions.weight", {dims_.max_pos, d});

    blocks_.resize((size_t)dims_.depth);
    for (int64_t i = 0; i < dims_.depth; ++i) {
        const std::string p = "apm.layers." + std::to_string(i) + ".";
        WhisperBlock &b = blocks_[(size_t)i];
        b.ln1_g = upload_wide(p + "self_attn_layer_norm.weight", d);
        b.ln1_b = upload_wide(p + "self_attn_layer_norm.bias", d);
        b.qkv_w = w_->bf16(p + "self_attn.qkv.weight", {3 * d, d});
        b.qkv_b = w_->bf16(p + "self_attn.qkv.bias", {3 * d});
        b.out_w = w_->bf16(p + "self_attn.out_proj.weight", {d, d});
        b.out_b = w_->bf16(p + "self_attn.out_proj.bias", {d});
        b.ln2_g = upload_wide(p + "final_layer_norm.weight", d);
        b.ln2_b = upload_wide(p + "final_layer_norm.bias", d);
        b.fc1_w = w_->bf16(p + "fc1.weight", {dims_.ffn_dim, d});
        b.fc1_b = w_->bf16(p + "fc1.bias", {dims_.ffn_dim});
        b.fc2_w = w_->bf16(p + "fc2.weight", {d, dims_.ffn_dim});
        b.fc2_b = w_->bf16(p + "fc2.bias", {d});
    }

    final_ln_g_ = upload_wide("apm.layer_norm.weight", d);
    final_ln_b_ = upload_wide("apm.layer_norm.bias", d);
    mm1_w_ = w_->bf16("audio_projection_layer.linear1.weight", {dims_.out_hidden, d});
    mm1_b_ = w_->bf16("audio_projection_layer.linear1.bias", {dims_.out_hidden});
    mm2_w_ = w_->bf16("audio_projection_layer.linear2.weight", {dims_.out_hidden, dims_.out_hidden});
    mm2_b_ = w_->bf16("audio_projection_layer.linear2.bias", {dims_.out_hidden});
}

int64_t MiniCpmAudioTower::forward_chunk(const uint16_t *mel_dev, int64_t t_mel, MiniCpmAudioState &st,
                                         hipStream_t stream, const MiniCpmAudioDebug *debug,
                                         int64_t prefix_trim, int64_t suffix_trim) const {
    const int64_t t_seq_raw = (t_mel + 1) / 2;
    const int64_t t_seq = t_seq_raw - prefix_trim - suffix_trim;
    FAF_CHECK(t_seq >= 1 && prefix_trim >= 0 && suffix_trim >= 0, "MiniCpmAudioTower: bad trim");
    if (st.past_len + t_seq > dims_.max_pos) st.past_len = 0;
    st.ensure(dims_, t_mel, act_);

    const int64_t d = dims_.d_model;
    const size_t es = 2;

    // 1. Conv1 (k=3, s=1, p=1) + GELU(Erf)
    kernels::minicpm_conv1d_k3_unfold(mel_dev, reinterpret_cast<uint16_t *>(st.col1.get()),
                                      dims_.mel_bins, t_mel, 1, true, stream);
    kernels::vision_linear_bias(st.col1.get(), conv1_w_, conv1_b_, st.c1_out.get(),
                                t_mel, d, dims_.mel_bins * 3, act_, stream);
    kernels::vision_gelu(st.c1_out.get(), t_mel * d, kernels::VisionGelu::Erf, act_, stream);

    // 2. Conv2 (k=3, s=2, p=1) + GELU(Erf)
    kernels::minicpm_conv1d_k3_unfold(reinterpret_cast<const uint16_t *>(st.c1_out.get()),
                                      reinterpret_cast<uint16_t *>(st.col2.get()),
                                      d, t_mel, 2, false, stream);
    kernels::vision_linear_bias(st.col2.get(), conv2_w_, conv2_b_, st.x.get(),
                                t_seq_raw, d, d * 3, act_, stream);
    kernels::vision_gelu(st.x.get(), t_seq_raw * d, kernels::VisionGelu::Erf, act_, stream);
    uint8_t *x_ptr = st.x.get() + (size_t)(prefix_trim * d) * es;
    if (prefix_trim > 0) {
        FAF_HIP_CHECK(hipMemcpyAsync(st.proj.get(), x_ptr, (size_t)(t_seq * d) * es,
                                     hipMemcpyDeviceToDevice, stream), "aud trim copy1");
        FAF_HIP_CHECK(hipMemcpyAsync(st.x.get(), st.proj.get(), (size_t)(t_seq * d) * es,
                                     hipMemcpyDeviceToDevice, stream), "aud trim copy2");
    }
    if (debug && debug->conv2_out) {
        FAF_HIP_CHECK(hipMemcpyAsync(debug->conv2_out, st.x.get(), (size_t)(t_seq * d) * es,
                                     hipMemcpyDeviceToDevice, stream), "aud conv2 debug");
    }

    // 3. Add Whisper positional embeddings [past_len .. past_len + t_seq)
    kernels::vision_pos_add(st.x.get(), pos_table_, st.pos_ids.get() + st.past_len,
                            st.pos_ones.get(), st.x.get(), t_seq, d, 1, act_, stream);

    // 4. 24 Whisper encoder layers with streaming KV cache
    for (int64_t i = 0; i < dims_.depth; ++i) {
        const WhisperBlock &b = blocks_[(size_t)i];
        kernels::vision_layernorm(st.x.get(), b.ln1_g, b.ln1_b, st.ln.get(), t_seq, d, dims_.layer_norm_eps, act_, stream);
        kernels::vision_linear_bias(st.ln.get(), b.qkv_w, b.qkv_b, st.qkv.get(), t_seq, 3 * d, d, act_, stream);
        kernels::minicpm_whisper_kv_attn(st.qkv.get(), st.k_cache[(size_t)i].get(), st.v_cache[(size_t)i].get(),
                                         st.proj.get(), t_seq, st.past_len, dims_.heads, dims_.head_dim(), act_, stream);
        kernels::vision_linear_bias(st.proj.get(), b.out_w, b.out_b, st.ln.get(), t_seq, d, d, act_, stream);
        kernels::residual_add(st.x.get(), st.ln.get(), t_seq * d, act_, stream);

        kernels::vision_layernorm(st.x.get(), b.ln2_g, b.ln2_b, st.ln.get(), t_seq, d, dims_.layer_norm_eps, act_, stream);
        kernels::vision_linear_bias(st.ln.get(), b.fc1_w, b.fc1_b, st.ffn.get(), t_seq, dims_.ffn_dim, d, act_, stream);
        kernels::vision_gelu(st.ffn.get(), t_seq * dims_.ffn_dim, kernels::VisionGelu::Erf, act_, stream);
        kernels::vision_linear_bias(st.ffn.get(), b.fc2_w, b.fc2_b, st.ln.get(), t_seq, d, dims_.ffn_dim, act_, stream);
        kernels::residual_add(st.x.get(), st.ln.get(), t_seq * d, act_, stream);
    }
    st.past_len += t_seq;

    // 5. Final LayerNorm
    kernels::vision_layernorm(st.x.get(), final_ln_g_, final_ln_b_, st.x.get(), t_seq, d, dims_.layer_norm_eps, act_, stream);
    if (debug && debug->apm_out) {
        FAF_HIP_CHECK(hipMemcpyAsync(debug->apm_out, st.x.get(), (size_t)(t_seq * d) * es,
                                     hipMemcpyDeviceToDevice, stream), "aud apm debug");
    }

    // 6. MultiModalProjector: linear1 -> ReLU -> linear2
    kernels::vision_linear_bias(st.x.get(), mm1_w_, mm1_b_, st.mm1.get(), t_seq, dims_.out_hidden, d, act_, stream);
    kernels::minicpm_relu(st.mm1.get(), t_seq * dims_.out_hidden, act_, stream);
    kernels::vision_linear_bias(st.mm1.get(), mm2_w_, mm2_b_, st.mm2.get(), t_seq, dims_.out_hidden, dims_.out_hidden, act_, stream);

    // 7. Temporal AvgPool1d (stride = pool_step = 5)
    kernels::minicpm_avg_pool1d(st.mm2.get(), st.out.get(), t_seq, dims_.out_hidden, dims_.pool_step, act_, stream);
    return t_seq / dims_.pool_step;
}

}  // namespace faf
