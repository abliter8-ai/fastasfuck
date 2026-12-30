#include "runtime/minicpm_tts.hpp"

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "kernels/linear.hpp"
#include "kernels/norm.hpp"
#include "kernels/residual.hpp"
#include "kernels/swiglu.hpp"
#include "kernels/vision.hpp"

namespace faf {

void MiniCpmTtsState::ensure(const MiniCpmTtsDims &d, int64_t t_new, kernels::Act act) {
    const size_t es = (act == kernels::Act::F32) ? 4 : 2;
    if (k_cache.empty()) {
        k_cache.resize((size_t)d.depth);
        v_cache.resize((size_t)d.depth);
        for (int64_t i = 0; i < d.depth; ++i) {
            k_cache[(size_t)i] = DeviceBuffer<uint8_t>((size_t)(d.max_pos * d.hidden) * es, "minicpm_tts.k");
            v_cache[(size_t)i] = DeviceBuffer<uint8_t>((size_t)(d.max_pos * d.hidden) * es, "minicpm_tts.v");
        }
        logits = DeviceBuffer<uint8_t>((size_t)d.vocab_code * es, "minicpm_tts.logits");
    }
    if (t_new <= max_t) return;
    x = DeviceBuffer<uint8_t>((size_t)(t_new * d.hidden) * es, "minicpm_tts.x");
    norm = DeviceBuffer<uint8_t>((size_t)(t_new * d.hidden) * es, "minicpm_tts.norm");
    qkv = DeviceBuffer<uint8_t>((size_t)(t_new * 3 * d.hidden) * es, "minicpm_tts.qkv");
    attn_out = DeviceBuffer<uint8_t>((size_t)(t_new * d.hidden) * es, "minicpm_tts.attn");
    gate_up = DeviceBuffer<uint8_t>((size_t)(t_new * 2 * d.inter) * es, "minicpm_tts.gu");
    swi = DeviceBuffer<uint8_t>((size_t)(t_new * d.inter) * es, "minicpm_tts.swi");
    max_t = t_new;
}

float *MiniCpmTtsModel::upload_wide(const std::string &name, int64_t n) {
    const uint16_t *dev = w_->bf16(name, {n});
    std::vector<uint16_t> host_bits((size_t)n);
    FAF_HIP_CHECK(hipMemcpy(host_bits.data(), dev, (size_t)n * sizeof(uint16_t), hipMemcpyDeviceToHost), "tts norm D2H");
    std::vector<float> wide((size_t)n);
    for (int64_t i = 0; i < n; ++i) wide[(size_t)i] = bf16_bits_to_f32(host_bits[(size_t)i]);
    DeviceBuffer<float> buf((size_t)n, "minicpm_tts.norm");
    FAF_HIP_CHECK(hipMemcpy(buf.get(), wide.data(), (size_t)n * sizeof(float), hipMemcpyHostToDevice), "tts norm H2D");
    float *ptr = buf.get();
    widened_.push_back(std::move(buf));
    return ptr;
}

MiniCpmTtsModel::MiniCpmTtsModel(const std::string &path, kernels::Act act)
    : path_(path), w_(std::make_unique<FafDevice>(path)), act_(act) {
    FAF_CHECK(act_ == kernels::Act::BF16, "MiniCpmTtsModel: expects Act::BF16");
    const FafFile &f = w_->file();
    FAF_CHECK(f.meta("kind") == "tts", "MiniCpmTtsModel: '", path, "' is not a tts.faf");

    const auto get_i64 = [&](const char *k, int64_t def) {
        auto it = f.meta().find(k);
        return (it != f.meta().end()) ? std::stoll(it->second) : def;
    };
    dims_.depth = get_i64("depth", 20);
    dims_.hidden = get_i64("hidden_size", 768);
    dims_.inter = get_i64("intermediate_size", 3072);
    dims_.heads = get_i64("num_heads", 12);
    dims_.vocab_code = get_i64("vocab_code", 6562);
    dims_.max_pos = get_i64("max_positions", 4096);
    if (auto it = f.meta().find("rms_norm_eps"); it != f.meta().end()) dims_.rms_norm_eps = std::stof(it->second);
    if (auto it = f.meta().find("rope_theta"); it != f.meta().end()) dims_.rope_theta = std::stof(it->second);

    const int64_t d = dims_.hidden;
    emb_code_ = w_->bf16("tts.emb_code.0.weight", {dims_.vocab_code, d});
    head_code_ = w_->bf16("tts.head_code.0.weight", {dims_.vocab_code, d});

    blocks_.resize((size_t)dims_.depth);
    for (int64_t i = 0; i < dims_.depth; ++i) {
        const std::string p = "tts.model.layers." + std::to_string(i) + ".";
        LlamaBlock &b = blocks_[(size_t)i];
        b.ln1_g = upload_wide(p + "input_layernorm.weight", d);
        b.qkv_w = w_->bf16(p + "self_attn.qkv.weight", {3 * d, d});
        b.o_w = w_->bf16(p + "self_attn.o_proj.weight", {d, d});
        b.ln2_g = upload_wide(p + "post_attention_layernorm.weight", d);
        b.gu_w = w_->bf16(p + "mlp.gate_up.weight", {2 * dims_.inter, d});
        b.down_w = w_->bf16(p + "mlp.down_proj.weight", {d, dims_.inter});
    }
    final_norm_g_ = upload_wide("tts.model.norm.weight", d);
}

void MiniCpmTtsModel::forward_embeds(const uint16_t *embeds_dev, int64_t t_new, MiniCpmTtsState &st,
                                     hipStream_t stream) const {
    FAF_CHECK(t_new >= 1 && st.past_len + t_new <= dims_.max_pos, "MiniCpmTtsModel: seq overflow");
    st.ensure(dims_, t_new, act_);
    const int64_t d = dims_.hidden;
    const size_t es = 2;

    if (embeds_dev != reinterpret_cast<const uint16_t *>(st.x.get())) {
        FAF_HIP_CHECK(hipMemcpyAsync(st.x.get(), embeds_dev, (size_t)(t_new * d) * es,
                                     hipMemcpyDeviceToDevice, stream), "tts copy x");
    }

    for (int64_t i = 0; i < dims_.depth; ++i) {
        const LlamaBlock &b = blocks_[(size_t)i];
        kernels::rmsnorm_standard(st.x.get(), b.ln1_g, st.norm.get(), t_new, d, dims_.rms_norm_eps, act_, stream);
        kernels::linear_bf16w(st.norm.get(), b.qkv_w, st.qkv.get(), t_new, 3 * d, d, act_, act_, stream);
        kernels::minicpm_llama_rope_kv_attn(st.qkv.get(), st.k_cache[(size_t)i].get(), st.v_cache[(size_t)i].get(),
                                            st.attn_out.get(), t_new, st.past_len, dims_.heads, dims_.head_dim(),
                                            dims_.rope_theta, act_, stream);
        kernels::linear_bf16w(st.attn_out.get(), b.o_w, st.norm.get(), t_new, d, d, act_, act_, stream);
        kernels::residual_add(st.x.get(), st.norm.get(), t_new * d, act_, stream);

        kernels::rmsnorm_standard(st.x.get(), b.ln2_g, st.norm.get(), t_new, d, dims_.rms_norm_eps, act_, stream);
        kernels::linear_bf16w(st.norm.get(), b.gu_w, st.gate_up.get(), t_new, 2 * dims_.inter, d, act_, act_, stream);
        kernels::swiglu(st.gate_up.get(), st.swi.get(), t_new, dims_.inter, act_, stream);
        kernels::linear_bf16w(st.swi.get(), b.down_w, st.norm.get(), t_new, d, dims_.inter, act_, act_, stream);
        kernels::residual_add(st.x.get(), st.norm.get(), t_new * d, act_, stream);
    }
    st.past_len += t_new;

    kernels::rmsnorm_standard(st.x.get(), final_norm_g_, st.x.get(), t_new, d, dims_.rms_norm_eps, act_, stream);
    const uint8_t *last_row = st.x.get() + (size_t)((t_new - 1) * d) * es;
    kernels::linear_bf16w(last_row, head_code_, st.logits.get(), 1, dims_.vocab_code, d, act_, act_, stream);
}

void MiniCpmTtsModel::forward_code_token(int32_t token_id, MiniCpmTtsState &st, hipStream_t stream) const {
    FAF_CHECK(token_id >= 0 && token_id < dims_.vocab_code, "MiniCpmTtsModel: bad code token_id");
    forward_embeds(emb_code_ + (int64_t)token_id * dims_.hidden, 1, st, stream);
}

}  // namespace faf
