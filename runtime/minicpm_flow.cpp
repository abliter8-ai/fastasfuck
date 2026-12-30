#include "runtime/minicpm_flow.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "formats/safetensors.hpp"
#include "common/bf16.hpp"
#include "kernels/flow.hpp"
#include "kernels/vision.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace faf {

void MiniCpmFlowState::ensure(int64_t t_tok) {
    if (dit_cnn1.empty()) {
        enc_cnn1 = DeviceBuffer<float>(2 * 512, "flow.enc_cnn1");
        enc_cnn2 = DeviceBuffer<float>(4 * 512, "flow.enc_cnn2");
        for (int i = 0; i < 6; ++i) {
            enc1_k[i] = DeviceBuffer<float>((size_t)(kMaxKv * 512), "flow.e1k");
            enc1_v[i] = DeviceBuffer<float>((size_t)(kMaxKv * 512), "flow.e1v");
        }
        for (int i = 0; i < 4; ++i) {
            enc2_k[i] = DeviceBuffer<float>((size_t)(kMaxKv * 512), "flow.e2k");
            enc2_v[i] = DeviceBuffer<float>((size_t)(kMaxKv * 512), "flow.e2v");
        }
        const size_t n_slots = (size_t)(kSteps * kDiTDepth);
        dit_cnn1.resize(n_slots);
        dit_cnn2.resize(n_slots);
        dit_k.resize(n_slots);
        dit_v.resize(n_slots);
        for (size_t i = 0; i < n_slots; ++i) {
            dit_cnn1[i] = DeviceBuffer<float>(2 * 2 * 512, "flow.dc1");
            dit_cnn2[i] = DeviceBuffer<float>(2 * 2 * 512, "flow.dc2");
            dit_k[i] = DeviceBuffer<float>((size_t)(2 * kMaxKv * 512), "flow.dk");
            dit_v[i] = DeviceBuffer<float>((size_t)(2 * kMaxKv * 512), "flow.dv");
        }
        spk_raw = DeviceBuffer<float>(192, "flow.spk_raw");
        spk_proj = DeviceBuffer<float>(80, "flow.spk_proj");
        dit_t_freq = DeviceBuffer<float>(2 * 256, "flow.tfreq");
        dit_t_h = DeviceBuffer<float>(2 * 512, "flow.th");
        dit_t_emb = DeviceBuffer<float>(2 * 512, "flow.temb");
        dit_t_silu = DeviceBuffer<float>(2 * 512, "flow.tsilu");
        dit_ada = DeviceBuffer<float>(2 * 4608, "flow.ada");
    }
    if (t_tok <= max_t_tok) return;
    const int64_t t_pad = t_tok + 8;
    const int64_t t_up = t_pad * 2;
    tok_ids = DeviceBuffer<int32_t>((size_t)t_pad, "flow.tok");
    enc_a = DeviceBuffer<float>((size_t)(t_up * 512), "flow.ea");
    enc_b = DeviceBuffer<float>((size_t)(t_up * 512), "flow.eb");
    enc_c = DeviceBuffer<float>((size_t)(t_up * 512), "flow.ec");
    enc_q = DeviceBuffer<float>((size_t)(t_up * 512), "flow.eq");
    enc_k = DeviceBuffer<float>((size_t)(t_up * 512), "flow.ek");
    enc_v = DeviceBuffer<float>((size_t)(t_up * 512), "flow.ev");
    enc_p = DeviceBuffer<float>((size_t)((2 * kMaxKv) * 512), "flow.ep");
    enc_pos_emb = DeviceBuffer<float>((size_t)((2 * kMaxKv) * 512), "flow.epos");
    enc_ffn = DeviceBuffer<float>((size_t)(t_up * 2048), "flow.effn");
    mu = DeviceBuffer<float>((size_t)(t_up * 80), "flow.mu");

    x_mel = DeviceBuffer<float>((size_t)(t_up * 80), "flow.xmel");
    cond_mel = DeviceBuffer<float>((size_t)(t_up * 80), "flow.cmel");
    dit_cfg = DeviceBuffer<float>((size_t)(2 * t_up * 320), "flow.dcfg");
    dit_x = DeviceBuffer<float>((size_t)(2 * t_up * 512), "flow.dx");
    dit_tmp = DeviceBuffer<float>((size_t)(2 * t_up * 512), "flow.dtmp");
    dit_tmp2 = DeviceBuffer<float>((size_t)(2 * t_up * 512), "flow.dtmp2");
    dit_q = DeviceBuffer<float>((size_t)(2 * t_up * 512), "flow.dq");
    dit_k_buf = DeviceBuffer<float>((size_t)(2 * t_up * 512), "flow.dkb");
    dit_v_buf = DeviceBuffer<float>((size_t)(2 * t_up * 512), "flow.dvb");
    dit_mlp = DeviceBuffer<float>((size_t)(2 * t_up * 2048), "flow.dmlp");
    dit_dphi = DeviceBuffer<float>((size_t)(2 * t_up * 80), "flow.ddphi");
    mel_out_ct = DeviceBuffer<float>((size_t)(t_up * 80), "flow.melct");
    bf16_a = DeviceBuffer<uint16_t>((size_t)(2 * t_up * 2048), "flow.bf16a");
    bf16_b = DeviceBuffer<uint16_t>((size_t)(2 * t_up * 2048), "flow.bf16b");
    max_t_tok = t_tok;
}

const float *MiniCpmFlowModel::upload_f32(const SafetensorsFile &sf, const std::string &name) {
    const TensorInfo &ti = sf.get(name);
    FAF_CHECK(ti.dtype == Dtype::F32, "MiniCpmFlowModel: expected F32 for '", name, "'");
    DeviceBuffer<float> buf((size_t)ti.numel(), "flow.w");
    FAF_HIP_CHECK(hipMemcpy(buf.get(), sf.data(ti), ti.byte_length, hipMemcpyHostToDevice), "flow w H2D");
    const float *ptr = buf.get();
    storage_.push_back(std::move(buf));
    return ptr;
}

const uint16_t *MiniCpmFlowModel::upload_bf16(const SafetensorsFile &sf, const std::string &name) {
    const TensorInfo &ti = sf.get(name);
    FAF_CHECK(ti.dtype == Dtype::F32, "MiniCpmFlowModel: expected F32 for '", name, "'");
    const auto *src = static_cast<const float *>(sf.data(ti));
    const int64_t n = ti.numel();
    std::vector<uint16_t> tmp((size_t)n);
    for (int64_t i = 0; i < n; ++i) tmp[(size_t)i] = f32_to_bf16_bits(src[i]);
    DeviceBuffer<uint16_t> buf((size_t)n, "flow.w_bf16");
    FAF_HIP_CHECK(hipMemcpy(buf.get(), tmp.data(), (size_t)n * 2, hipMemcpyHostToDevice), "flow bf16 H2D");
    const uint16_t *ptr = buf.get();
    storage_bf16_.push_back(std::move(buf));
    return ptr;
}

MiniCpmFlowModel::LinW MiniCpmFlowModel::load_lin(const SafetensorsFile &sf, const std::string &prefix, bool has_bias) {
    return {
        upload_f32(sf, prefix + ".weight"),
        has_bias ? upload_f32(sf, prefix + ".bias") : nullptr,
        upload_bf16(sf, prefix + ".weight"),
        has_bias ? upload_bf16(sf, prefix + ".bias") : nullptr,
    };
}

void MiniCpmFlowModel::linear_wmma(const float *x, const LinW &lw, float *y, int64_t M, int64_t N, int64_t K,
                                   MiniCpmFlowState &st, hipStream_t stream) const {
    if (lw.b_bf16 && (K % 16) == 0 && M >= 16) {
        kernels::flow_f32_to_bf16(x, st.bf16_a.get(), M * K, stream);
        kernels::vision_linear_bias(st.bf16_a.get(), lw.w_bf16, lw.b_bf16, st.bf16_b.get(), M, N, K,
                                    kernels::Act::BF16, stream);
        kernels::flow_bf16_to_f32(st.bf16_b.get(), y, M * N, stream);
    } else {
        kernels::flow_linear_bias_f32(x, lw.w, lw.b, y, M, N, K, stream);
    }
}

void MiniCpmFlowModel::conv1d_wmma(const float *x, const float *cache_in, float *cache_out, const LinW &cw, float *y,
                                   int64_t B, int64_t T, int64_t c_in, int64_t c_out, int64_t k,
                                   int64_t pad_left, int64_t cache_out_len, MiniCpmFlowState &st, hipStream_t stream) const {
    const int64_t t_out = T + pad_left - k + 1;
    const int64_t K = c_in * k;
    if (cw.b_bf16 && (K % 16) == 0 && (B * t_out) >= 16) {
        kernels::flow_conv1d_im2col_bf16(x, cache_in, cache_out, st.bf16_a.get(), B, T, c_in, k, pad_left, cache_out_len, stream);
        kernels::vision_linear_bias(st.bf16_a.get(), cw.w_bf16, cw.b_bf16, st.bf16_b.get(), B * t_out, c_out, K,
                                    kernels::Act::BF16, stream);
        kernels::flow_bf16_to_f32(st.bf16_b.get(), y, B * t_out * c_out, stream);
    } else {
        kernels::flow_causal_conv1d_btc_f32(x, cache_in, cache_out, cw.w, cw.b, y, B, T, c_in, c_out, k, pad_left, cache_out_len, stream);
    }
}

MiniCpmFlowModel::LnW MiniCpmFlowModel::load_ln(const SafetensorsFile &sf, const std::string &prefix) {
    return {upload_f32(sf, prefix + ".weight"), upload_f32(sf, prefix + ".bias")};
}

MiniCpmFlowModel::ConformerLayerW MiniCpmFlowModel::load_conformer(const SafetensorsFile &sf, const std::string &p) {
    ConformerLayerW w;
    w.norm_mha = load_ln(sf, p + ".norm_mha");
    w.norm_ff = load_ln(sf, p + ".norm_ff");
    w.lq = load_lin(sf, p + ".self_attn.linear_q");
    w.lk = load_lin(sf, p + ".self_attn.linear_k");
    w.lv = load_lin(sf, p + ".self_attn.linear_v");
    w.lout = load_lin(sf, p + ".self_attn.linear_out");
    w.lpos = load_lin(sf, p + ".self_attn.linear_pos", false);
    w.pos_u = upload_f32(sf, p + ".self_attn.pos_bias_u");
    w.pos_v = upload_f32(sf, p + ".self_attn.pos_bias_v");
    w.ff1 = load_lin(sf, p + ".feed_forward.w_1");
    w.ff2 = load_lin(sf, p + ".feed_forward.w_2");
    return w;
}

MiniCpmFlowModel::DiTBlockW MiniCpmFlowModel::load_dit(const SafetensorsFile &sf, const std::string &p) {
    DiTBlockW b;
    b.ada = load_lin(sf, p + ".adaLN_modulation.1");
    b.to_q = load_lin(sf, p + ".attn.to_q");
    b.to_k = load_lin(sf, p + ".attn.to_k");
    b.to_v = load_lin(sf, p + ".attn.to_v");
    b.proj = load_lin(sf, p + ".attn.proj");
    b.q_norm = load_ln(sf, p + ".attn.q_norm");
    b.k_norm = load_ln(sf, p + ".attn.k_norm");
    b.conv1 = load_lin(sf, p + ".conv.block.1");
    b.conv_ln = load_ln(sf, p + ".conv.block.3");
    b.conv2 = load_lin(sf, p + ".conv.block.6");
    b.fc1 = load_lin(sf, p + ".mlp.fc1");
    b.fc2 = load_lin(sf, p + ".mlp.fc2");
    return b;
}

MiniCpmFlowModel::MiniCpmFlowModel(const std::string &path) {
    SafetensorsFile sf(path);
    input_emb_ = upload_f32(sf, "input_embedding.weight");
    spk_affine_ = load_lin(sf, "spk_embed_affine_layer");
    enc_proj_ = load_lin(sf, "encoder_proj");

    embed_lin_ = load_lin(sf, "encoder.embed.out.0");
    embed_ln_ = load_ln(sf, "encoder.embed.out.1");
    pre_conv1_ = load_lin(sf, "encoder.pre_lookahead_layer.conv1");
    pre_conv2_ = load_lin(sf, "encoder.pre_lookahead_layer.conv2");
    for (int i = 0; i < 6; ++i) enc1_[i] = load_conformer(sf, "encoder.encoders." + std::to_string(i));
    up_conv_ = load_lin(sf, "encoder.up_layer.conv");
    up_embed_lin_ = load_lin(sf, "encoder.up_embed.out.0");
    up_embed_ln_ = load_ln(sf, "encoder.up_embed.out.1");
    for (int i = 0; i < 4; ++i) enc2_[i] = load_conformer(sf, "encoder.up_encoders." + std::to_string(i));
    enc_after_norm_ = load_ln(sf, "encoder.after_norm");

    dit_in_proj_ = load_lin(sf, "decoder.estimator.in_proj");
    dit_t_mlp0_ = load_lin(sf, "decoder.estimator.t_embedder.mlp.0");
    dit_t_mlp2_ = load_lin(sf, "decoder.estimator.t_embedder.mlp.2");
    for (int i = 0; i < 16; ++i) dit_blocks_[i] = load_dit(sf, "decoder.estimator.blocks." + std::to_string(i));
    dit_final_ada_ = load_lin(sf, "decoder.estimator.final_layer.adaLN_modulation.1");
    dit_final_lin_ = load_lin(sf, "decoder.estimator.final_layer.linear");
}

void MiniCpmFlowModel::compute_espnet_pos_emb(int64_t size, float *dev_out, hipStream_t stream) const {
    kernels::flow_espnet_pos_emb_f32(size, dev_out, stream);
}

int64_t MiniCpmFlowModel::run_encoder(const int32_t *tok_host, int64_t t_tok, bool last_chunk,
                                      MiniCpmFlowState &st, hipStream_t stream) const {
    const int64_t kLookahead = 3;
    FAF_HIP_CHECK(hipMemcpyAsync(st.tok_ids.get(), tok_host, (size_t)t_tok * sizeof(int32_t),
                                 hipMemcpyHostToDevice, stream), "tok H2D");
    kernels::flow_embed_lookup_f32(st.tok_ids.get(), input_emb_, st.enc_a.get(), t_tok, 512, stream);

    // LinearNoSubsampling: linear -> LN(1e-5) -> * sqrt(512)
    kernels::flow_linear_bias_f32(st.enc_a.get(), embed_lin_.w, embed_lin_.b, st.enc_b.get(), t_tok, 512, 512, stream);
    kernels::flow_layernorm_mod_f32(st.enc_b.get(), embed_ln_.g, embed_ln_.b, nullptr, nullptr, st.enc_a.get(),
                                    1, t_tok, 512, 1e-5f, stream);
    kernels::flow_scale_f32(st.enc_a.get(), t_tok * 512, std::sqrt(512.0f), stream);

    // If last_chunk: zero-pad 3 frames at end of st.enc_a
    int64_t t_pre = t_tok;
    if (last_chunk) {
        FAF_HIP_CHECK(hipMemsetAsync(st.enc_a.get() + t_tok * 512, 0, (size_t)(kLookahead * 512) * sizeof(float), stream), "pad lookahead");
        t_pre += kLookahead;
    }

    // PreLookaheadLayer: conv1(k=4, valid -> t_out = t_pre - 3) -> leaky_relu(0.01) -> conv2(k=3, left cache=2) + residual
    const int64_t t1 = t_pre - kLookahead;
    kernels::flow_causal_conv1d_btc_f32(st.enc_a.get(), nullptr, nullptr, pre_conv1_.w, pre_conv1_.b, st.enc_b.get(),
                                        1, t_pre, 512, 512, 4, /*pad_left=*/0, 0, stream);
    kernels::flow_act_f32(st.enc_b.get(), t1 * 512, /*LeakyReLU 0.01*/ 3, stream);

    // conv2 with 2-frame left cache (non-overlapping output into st.enc_q!)
    const float *c1_in = st.enc_has_cache ? st.enc_cnn1.get() : nullptr;
    kernels::flow_causal_conv1d_btc_f32(st.enc_b.get(), c1_in, st.enc_c.get(), pre_conv2_.w, pre_conv2_.b, st.enc_q.get(),
                                        1, t1, 512, 512, 3, /*pad_left=*/2, /*cache_out_len=*/2, stream);
    FAF_HIP_CHECK(hipMemcpyAsync(st.enc_cnn1.get(), st.enc_c.get(), 2 * 512 * sizeof(float), hipMemcpyDeviceToDevice, stream), "c1 save");
    FAF_HIP_CHECK(hipMemcpyAsync(st.enc_b.get(), st.enc_q.get(), (size_t)(t1 * 512) * sizeof(float), hipMemcpyDeviceToDevice, stream), "c2 out");
    kernels::flow_gated_add_f32(st.enc_b.get(), st.enc_a.get(), nullptr, 1, t1, 512, stream);
    // st.enc_b now has [t1, 512]

    // 6 Conformer layers (stage 1)
    const int64_t total_kv1 = st.enc1_past + t1;
    compute_espnet_pos_emb(total_kv1, st.enc_pos_emb.get(), stream);
    const int64_t L1 = 2 * total_kv1 - 1;
    for (int i = 0; i < 6; ++i) {
        const ConformerLayerW &w = enc1_[i];
        kernels::flow_layernorm_mod_f32(st.enc_b.get(), w.norm_mha.g, w.norm_mha.b, nullptr, nullptr, st.enc_a.get(),
                                        1, t1, 512, 1e-12f, stream);
        linear_wmma(st.enc_a.get(), w.lq, st.enc_q.get(), t1, 512, 512, st, stream);
        linear_wmma(st.enc_a.get(), w.lk, st.enc_k.get(), t1, 512, 512, st, stream);
        linear_wmma(st.enc_a.get(), w.lv, st.enc_v.get(), t1, 512, 512, st, stream);
        kernels::flow_linear_bias_f32(st.enc_pos_emb.get(), w.lpos.w, nullptr, st.enc_p.get(), L1, 512, 512, stream);
        kernels::flow_relpos_attn_f32(st.enc_q.get(), st.enc_k.get(), st.enc_v.get(), st.enc_p.get(),
                                      w.pos_u, w.pos_v, st.enc1_k[i].get(), st.enc1_v[i].get(), st.enc_c.get(),
                                      t1, st.enc1_past, 8, 64, stream);
        linear_wmma(st.enc_c.get(), w.lout, st.enc_a.get(), t1, 512, 512, st, stream);
        kernels::flow_gated_add_f32(st.enc_b.get(), st.enc_a.get(), nullptr, 1, t1, 512, stream);

        kernels::flow_layernorm_mod_f32(st.enc_b.get(), w.norm_ff.g, w.norm_ff.b, nullptr, nullptr, st.enc_a.get(),
                                        1, t1, 512, 1e-12f, stream);
        linear_wmma(st.enc_a.get(), w.ff1, st.enc_ffn.get(), t1, 2048, 512, st, stream);
        kernels::flow_act_f32(st.enc_ffn.get(), t1 * 2048, /*SiLU*/ 0, stream);
        linear_wmma(st.enc_ffn.get(), w.ff2, st.enc_a.get(), t1, 512, 2048, st, stream);
        kernels::flow_gated_add_f32(st.enc_b.get(), st.enc_a.get(), nullptr, 1, t1, 512, stream);
    }
    st.enc1_past += t1;

    // Upsample1D (scale=2, conv k=5, left cache=4)
    const int64_t t2 = t1 * 2;
    kernels::flow_upsample_btc_f32(st.enc_b.get(), st.enc_a.get(), t1, 512, 2, stream);
    const float *c2_in = st.enc_has_cache ? st.enc_cnn2.get() : nullptr;
    kernels::flow_causal_conv1d_btc_f32(st.enc_a.get(), c2_in, st.enc_c.get(), up_conv_.w, up_conv_.b, st.enc_b.get(),
                                        1, t2, 512, 512, 5, /*pad_left=*/4, /*cache_out_len=*/4, stream);
    FAF_HIP_CHECK(hipMemcpyAsync(st.enc_cnn2.get(), st.enc_c.get(), 4 * 512 * sizeof(float), hipMemcpyDeviceToDevice, stream), "c2 save");

    // up_embed: linear -> LN(1e-5) -> * sqrt(512)
    kernels::flow_linear_bias_f32(st.enc_b.get(), up_embed_lin_.w, up_embed_lin_.b, st.enc_a.get(), t2, 512, 512, stream);
    kernels::flow_layernorm_mod_f32(st.enc_a.get(), up_embed_ln_.g, up_embed_ln_.b, nullptr, nullptr, st.enc_b.get(),
                                    1, t2, 512, 1e-5f, stream);
    kernels::flow_scale_f32(st.enc_b.get(), t2 * 512, std::sqrt(512.0f), stream);

    // 4 Conformer layers (stage 2)
    const int64_t total_kv2 = st.enc2_past + t2;
    compute_espnet_pos_emb(total_kv2, st.enc_pos_emb.get(), stream);
    const int64_t L2 = 2 * total_kv2 - 1;
    for (int i = 0; i < 4; ++i) {
        const ConformerLayerW &w = enc2_[i];
        kernels::flow_layernorm_mod_f32(st.enc_b.get(), w.norm_mha.g, w.norm_mha.b, nullptr, nullptr, st.enc_a.get(),
                                        1, t2, 512, 1e-12f, stream);
        linear_wmma(st.enc_a.get(), w.lq, st.enc_q.get(), t2, 512, 512, st, stream);
        linear_wmma(st.enc_a.get(), w.lk, st.enc_k.get(), t2, 512, 512, st, stream);
        linear_wmma(st.enc_a.get(), w.lv, st.enc_v.get(), t2, 512, 512, st, stream);
        kernels::flow_linear_bias_f32(st.enc_pos_emb.get(), w.lpos.w, nullptr, st.enc_p.get(), L2, 512, 512, stream);
        kernels::flow_relpos_attn_f32(st.enc_q.get(), st.enc_k.get(), st.enc_v.get(), st.enc_p.get(),
                                      w.pos_u, w.pos_v, st.enc2_k[i].get(), st.enc2_v[i].get(), st.enc_c.get(),
                                      t2, st.enc2_past, 8, 64, stream);
        linear_wmma(st.enc_c.get(), w.lout, st.enc_a.get(), t2, 512, 512, st, stream);
        kernels::flow_gated_add_f32(st.enc_b.get(), st.enc_a.get(), nullptr, 1, t2, 512, stream);

        kernels::flow_layernorm_mod_f32(st.enc_b.get(), w.norm_ff.g, w.norm_ff.b, nullptr, nullptr, st.enc_a.get(),
                                        1, t2, 512, 1e-12f, stream);
        linear_wmma(st.enc_a.get(), w.ff1, st.enc_ffn.get(), t2, 2048, 512, st, stream);
        kernels::flow_act_f32(st.enc_ffn.get(), t2 * 2048, /*SiLU*/ 0, stream);
        linear_wmma(st.enc_ffn.get(), w.ff2, st.enc_a.get(), t2, 512, 2048, st, stream);
        kernels::flow_gated_add_f32(st.enc_b.get(), st.enc_a.get(), nullptr, 1, t2, 512, stream);
    }
    st.enc2_past += t2;
    st.enc_has_cache = true;

    // after_norm -> encoder_proj (512 -> 80) into st.mu [t2, 80]
    kernels::flow_layernorm_mod_f32(st.enc_b.get(), enc_after_norm_.g, enc_after_norm_.b, nullptr, nullptr, st.enc_a.get(),
                                    1, t2, 512, 1e-5f, stream);
    kernels::flow_linear_bias_f32(st.enc_a.get(), enc_proj_.w, enc_proj_.b, st.mu.get(), t2, 80, 512, stream);
    return t2;
}

void MiniCpmFlowModel::run_dit_step(int64_t step_idx, float t_val, int64_t t_mel,
                                    MiniCpmFlowState &st, hipStream_t stream) const {
    // 1. Sinusoidal timestep embedding directly on GPU (zero sync!)
    kernels::flow_timestep_emb_f32(t_val, st.dit_t_freq.get(), stream);

    kernels::flow_linear_bias_f32(st.dit_t_freq.get(), dit_t_mlp0_.w, dit_t_mlp0_.b, st.dit_t_h.get(), 2, 512, 256, stream);
    kernels::flow_act_f32(st.dit_t_h.get(), 2 * 512, /*SiLU*/ 0, stream);
    kernels::flow_linear_bias_f32(st.dit_t_h.get(), dit_t_mlp2_.w, dit_t_mlp2_.b, st.dit_t_emb.get(), 2, 512, 512, stream);
    FAF_HIP_CHECK(hipMemcpyAsync(st.dit_t_silu.get(), st.dit_t_emb.get(), 2 * 512 * sizeof(float), hipMemcpyDeviceToDevice, stream), "tsilu cp");
    kernels::flow_act_f32(st.dit_t_silu.get(), 2 * 512, /*SiLU*/ 0, stream);

    // 2. in_proj: [2 * t_mel, 320] -> [2 * t_mel, 512]
    linear_wmma(st.dit_cfg.get(), dit_in_proj_, st.dit_x.get(), 2 * t_mel, 512, 320, st, stream);

    // 3. 16 DiT blocks
    // Helper: adaLN output is [2, 9*512], chunk(9, dim=-1) means for batch b, chunk k is at offset b*4608 + k*512!
    // Wait: our flow_layernorm_mod_f32 expects shift/scale at [2, 512] contiguous! Since B=2 have IDENTICAL t_val,
    // ada[0, :] == ada[1, :], so for both b=0 and b=1, shift/scale/gate are identical!
    // Wait: let's unpack the 9 chunks [9, 2, 512] or just copy b=0's chunk k to b=1? Even simpler: B=2 have identical t_val,
    // so let's copy chunk k into [2, 512] in 1 microsecond or notice:
    // Actually ada[0] and ada[1] are identical, so copying [k*512 .. (k+1)*512] to a 1024-float slot (both halves) is trivial,
    // OR even cleaner: pass shift = ada_unpacked + k*1024! Let's unpack directly on host/D2D? Wait: 9 * 512 * 4 = 18 KB!
    // D2D 9 tiny copies per block is 144 tiny copies — better: compute ada for B=1 ([1, 4608]) and copy chunk k twice!
    // Even better: for B=2 with identical t_val, shift/scale/gate are [1, 512] broadcast across B=2!
    // Let's check flow_layernorm_mod_f32: it indexes shift[b * d + k]. If we pass B=1, T=2*t_mel, then b==0 ALWAYS!
    // GENIUS!! When t_val is identical for b=0 and b=1, passing B=1, T=2*t_mel into flow_layernorm_mod_f32 and
    // flow_gated_add_f32 broadcasts b=0's [512] shift/scale/gate across ALL 2*t_mel rows with ZERO copies!!
    for (int64_t bi = 0; bi < 16; ++bi) {
        const DiTBlockW &blk = dit_blocks_[(size_t)bi];
        const size_t slot = (size_t)(step_idx * 16 + bi);

        // adaLN_modulation for b=0 -> [1, 4608] = 9 contiguous [512] slices!
        kernels::flow_linear_bias_f32(st.dit_t_silu.get(), blk.ada.w, blk.ada.b, st.dit_ada.get(), 1, 4608, 512, stream);
        const float *s_msa = st.dit_ada.get() + 0 * 512;
        const float *sc_msa = st.dit_ada.get() + 1 * 512;
        const float *g_msa = st.dit_ada.get() + 2 * 512;
        const float *s_mlp = st.dit_ada.get() + 3 * 512;
        const float *sc_mlp = st.dit_ada.get() + 4 * 512;
        const float *g_mlp = st.dit_ada.get() + 5 * 512;
        const float *s_cnv = st.dit_ada.get() + 6 * 512;
        const float *sc_cnv = st.dit_ada.get() + 7 * 512;
        const float *g_cnv = st.dit_ada.get() + 8 * 512;

        // (a) Attention
        kernels::flow_layernorm_mod_f32(st.dit_x.get(), nullptr, nullptr, s_msa, sc_msa, st.dit_tmp.get(),
                                        1, 2 * t_mel, 512, 1e-6f, stream);
        linear_wmma(st.dit_tmp.get(), blk.to_q, st.dit_q.get(), 2 * t_mel, 512, 512, st, stream);
        linear_wmma(st.dit_tmp.get(), blk.to_k, st.dit_k_buf.get(), 2 * t_mel, 512, 512, st, stream);
        linear_wmma(st.dit_tmp.get(), blk.to_v, st.dit_v_buf.get(), 2 * t_mel, 512, 512, st, stream);
        kernels::flow_dit_attn_f32(st.dit_q.get(), st.dit_k_buf.get(), st.dit_v_buf.get(),
                                   blk.q_norm.g, blk.q_norm.b, blk.k_norm.g, blk.k_norm.b,
                                   st.dit_k[slot].get(), st.dit_v[slot].get(), st.dit_tmp2.get(),
                                   2, t_mel, st.dit_past, 8, 64, stream);
        linear_wmma(st.dit_tmp2.get(), blk.proj, st.dit_tmp.get(), 2 * t_mel, 512, 512, st, stream);
        kernels::flow_gated_add_f32(st.dit_x.get(), st.dit_tmp.get(), g_msa, 1, 2 * t_mel, 512, stream);

        // (b) CausalConvBlock (conv1 k=3 -> LN(1e-5) -> Mish -> conv2 k=3)
        kernels::flow_layernorm_mod_f32(st.dit_x.get(), nullptr, nullptr, s_cnv, sc_cnv, st.dit_tmp.get(),
                                        1, 2 * t_mel, 512, 1e-6f, stream);
        const float *cc1_in = st.dit_has_cache ? st.dit_cnn1[slot].get() : nullptr;
        conv1d_wmma(st.dit_tmp.get(), cc1_in, st.dit_q.get(), blk.conv1, st.dit_tmp2.get(), 2, t_mel, 512, 512, 3, 2, 2, st, stream);
        FAF_HIP_CHECK(hipMemcpyAsync(st.dit_cnn1[slot].get(), st.dit_q.get(), 2 * 2 * 512 * sizeof(float), hipMemcpyDeviceToDevice, stream), "dc1");
        kernels::flow_layernorm_mod_f32(st.dit_tmp2.get(), blk.conv_ln.g, blk.conv_ln.b, nullptr, nullptr, st.dit_tmp.get(),
                                        1, 2 * t_mel, 512, 1e-5f, stream);
        kernels::flow_act_f32(st.dit_tmp.get(), 2 * t_mel * 512, /*Mish*/ 2, stream);
        const float *cc2_in = st.dit_has_cache ? st.dit_cnn2[slot].get() : nullptr;
        conv1d_wmma(st.dit_tmp.get(), cc2_in, st.dit_q.get(), blk.conv2, st.dit_tmp2.get(), 2, t_mel, 512, 512, 3, 2, 2, st, stream);
        FAF_HIP_CHECK(hipMemcpyAsync(st.dit_cnn2[slot].get(), st.dit_q.get(), 2 * 2 * 512 * sizeof(float), hipMemcpyDeviceToDevice, stream), "dc2");
        kernels::flow_gated_add_f32(st.dit_x.get(), st.dit_tmp2.get(), g_cnv, 1, 2 * t_mel, 512, stream);

        // (c) MLP (fc1 -> GELU(Tanh) -> fc2)
        kernels::flow_layernorm_mod_f32(st.dit_x.get(), nullptr, nullptr, s_mlp, sc_mlp, st.dit_tmp.get(),
                                        1, 2 * t_mel, 512, 1e-6f, stream);
        linear_wmma(st.dit_tmp.get(), blk.fc1, st.dit_mlp.get(), 2 * t_mel, 2048, 512, st, stream);
        kernels::flow_act_f32(st.dit_mlp.get(), 2 * t_mel * 2048, /*GELU Tanh*/ 1, stream);
        linear_wmma(st.dit_mlp.get(), blk.fc2, st.dit_tmp.get(), 2 * t_mel, 512, 2048, st, stream);
        kernels::flow_gated_add_f32(st.dit_x.get(), st.dit_tmp.get(), g_mlp, 1, 2 * t_mel, 512, stream);
    }

    // 4. FinalLayer: adaLN -> norm_final -> linear(512 -> 80)
    kernels::flow_linear_bias_f32(st.dit_t_silu.get(), dit_final_ada_.w, dit_final_ada_.b, st.dit_ada.get(), 1, 1024, 512, stream);
    kernels::flow_layernorm_mod_f32(st.dit_x.get(), nullptr, nullptr, st.dit_ada.get(), st.dit_ada.get() + 512,
                                    st.dit_tmp.get(), 1, 2 * t_mel, 512, 1e-6f, stream);
    linear_wmma(st.dit_tmp.get(), dit_final_lin_, st.dit_dphi.get(), 2 * t_mel, 80, 512, st, stream);
}

void MiniCpmFlowModel::run_cfm(int64_t t_mel, const float *cond_dev, const float *rand_noise_host, int64_t noise_len,
                               MiniCpmFlowState &st, hipStream_t stream) const {
    const int64_t offset = st.dit_past;
    FAF_CHECK(offset + t_mel <= noise_len, "MiniCpmFlowModel: rand_noise too short");
    // rand_noise_host is [80, noise_len] channel-first; transpose slice [offset..offset+t_mel) to [t_mel, 80]
    std::vector<float> z_tc((size_t)(t_mel * 80));
    for (int64_t t = 0; t < t_mel; ++t) {
        for (int64_t c = 0; c < 80; ++c) {
            z_tc[(size_t)(t * 80 + c)] = rand_noise_host[c * noise_len + (offset + t)];
        }
    }
    FAF_HIP_CHECK(hipMemcpyAsync(st.x_mel.get(), z_tc.data(), z_tc.size() * sizeof(float), hipMemcpyHostToDevice, stream), "z H2D");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "z sync");

    constexpr int kSteps = 10;
    constexpr float kCfg = 0.7f;
    float t_span[kSteps + 1];
    for (int s = 0; s <= kSteps; ++s) {
        const float u = (float)s / (float)kSteps;
        t_span[s] = 1.0f - std::cos(u * 0.5f * 3.14159265358979323846f);
    }

    for (int step = 0; step < kSteps; ++step) {
        const float t_val = t_span[step];
        const float dt = t_span[step + 1] - t_val;
        kernels::flow_pack_dit_cfg_f32(st.x_mel.get(), st.mu.get(), st.spk_proj.get(), cond_dev, st.dit_cfg.get(), t_mel, stream);
        run_dit_step(step, t_val, t_mel, st, stream);
        kernels::flow_euler_cfg_step_f32(st.x_mel.get(), st.dit_dphi.get(), t_mel, 80, dt, kCfg, stream);
    }
    st.dit_past += t_mel;
    st.dit_has_cache = true;
}

void MiniCpmFlowModel::setup_cache(const int32_t *prompt_tok_host, int64_t t_pt,
                                   const float *prompt_feat_host, int64_t t_pf,
                                   const float *spk_host, const float *rand_noise_host, int64_t noise_len,
                                   MiniCpmFlowState &st, hipStream_t stream) const {
    st.reset();
    st.ensure(t_pt);

    // L2-normalize spk [192] on host and project 192 -> 80
    std::vector<float> spk(192);
    double sq = 0.0;
    for (int i = 0; i < 192; ++i) sq += (double)spk_host[i] * (double)spk_host[i];
    const float inv = (sq > 0.0) ? (float)(1.0 / std::sqrt(sq)) : 0.0f;
    for (int i = 0; i < 192; ++i) spk[i] = spk_host[i] * inv;
    FAF_HIP_CHECK(hipMemcpyAsync(st.spk_raw.get(), spk.data(), 192 * sizeof(float), hipMemcpyHostToDevice, stream), "spk H2D");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "spk sync");
    kernels::flow_linear_bias_f32(st.spk_raw.get(), spk_affine_.w, spk_affine_.b, st.spk_proj.get(), 1, 80, 192, stream);

    const int64_t t_mel = run_encoder(prompt_tok_host, t_pt, /*last_chunk=*/false, st, stream);
    FAF_CHECK(t_mel == t_pf, "MiniCpmFlowModel::setup_cache: t_mel=", t_mel, " != t_pf=", t_pf);
    FAF_HIP_CHECK(hipMemcpyAsync(st.cond_mel.get(), prompt_feat_host, (size_t)(t_pf * 80) * sizeof(float),
                                 hipMemcpyHostToDevice, stream), "pf H2D");
    run_cfm(t_mel, st.cond_mel.get(), rand_noise_host, noise_len, st, stream);
}

int64_t MiniCpmFlowModel::inference_chunk(const int32_t *tok_host, int64_t t_tok,
                                          const float *spk_host, const float *rand_noise_host, int64_t noise_len,
                                          bool last_chunk, MiniCpmFlowState &st, hipStream_t stream) const {
    st.ensure(t_tok);
    // Project spk [192] -> [80]
    std::vector<float> spk(192);
    double sq = 0.0;
    for (int i = 0; i < 192; ++i) sq += (double)spk_host[i] * (double)spk_host[i];
    const float inv = (sq > 0.0) ? (float)(1.0 / std::sqrt(sq)) : 0.0f;
    for (int i = 0; i < 192; ++i) spk[i] = spk_host[i] * inv;
    FAF_HIP_CHECK(hipMemcpyAsync(st.spk_raw.get(), spk.data(), 192 * sizeof(float), hipMemcpyHostToDevice, stream), "spk H2D");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "spk sync");
    kernels::flow_linear_bias_f32(st.spk_raw.get(), spk_affine_.w, spk_affine_.b, st.spk_proj.get(), 1, 80, 192, stream);

    const int64_t t_mel = run_encoder(tok_host, t_tok, last_chunk, st, stream);
    run_cfm(t_mel, /*cond_dev=*/nullptr, rand_noise_host, noise_len, st, stream);

    // Transpose st.x_mel [t_mel, 80] -> st.mel_out_ct [80, t_mel] for HiFT
    std::vector<float> h_tc((size_t)(t_mel * 80)), h_ct((size_t)(t_mel * 80));
    FAF_HIP_CHECK(hipMemcpyAsync(h_tc.data(), st.x_mel.get(), h_tc.size() * sizeof(float), hipMemcpyDeviceToHost, stream), "mel D2H");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "mel sync");
    for (int64_t t = 0; t < t_mel; ++t) {
        for (int64_t c = 0; c < 80; ++c) {
            h_ct[(size_t)(c * t_mel + t)] = h_tc[(size_t)(t * 80 + c)];
        }
    }
    FAF_HIP_CHECK(hipMemcpyAsync(st.mel_out_ct.get(), h_ct.data(), h_ct.size() * sizeof(float), hipMemcpyHostToDevice, stream), "melct H2D");
    return t_mel;
}


void MiniCpmFlowSnapshot::save(uint64_t hash, const MiniCpmFlowState &st, hipStream_t stream) {
    key_hash = hash;
    enc1_past = st.enc1_past;
    enc2_past = st.enc2_past;
    dit_past = st.dit_past;
    enc_has_cache = st.enc_has_cache;
    dit_has_cache = st.dit_has_cache;

    auto d2d = [&](DeviceBuffer<float> &dst, const float *src, size_t n) {
        if (n == 0) return;
        if (dst.size() < n) dst = DeviceBuffer<float>(n, "flow_snap");
        FAF_HIP_CHECK(hipMemcpyAsync(dst.get(), src, n * sizeof(float), hipMemcpyDeviceToDevice, stream), "snap save");
    };
    d2d(spk_proj, st.spk_proj.get(), 80);
    d2d(enc_cnn1, st.enc_cnn1.get(), 2 * 512);
    d2d(enc_cnn2, st.enc_cnn2.get(), 4 * 512);
    for (int i = 0; i < 6; ++i) {
        d2d(enc1_k[i], st.enc1_k[i].get(), (size_t)enc1_past * 512);
        d2d(enc1_v[i], st.enc1_v[i].get(), (size_t)enc1_past * 512);
    }
    for (int i = 0; i < 4; ++i) {
        d2d(enc2_k[i], st.enc2_k[i].get(), (size_t)enc2_past * 512);
        d2d(enc2_v[i], st.enc2_v[i].get(), (size_t)enc2_past * 512);
    }
    const size_t n_dit = (size_t)(MiniCpmFlowState::kSteps * MiniCpmFlowState::kDiTDepth);
    dit_cnn1.resize(n_dit);
    dit_cnn2.resize(n_dit);
    dit_k.resize(n_dit);
    dit_v.resize(n_dit);
    const size_t row_elems = (size_t)dit_past * 512;
    const size_t stride_elems = (size_t)MiniCpmFlowState::kMaxKv * 512;
    for (size_t i = 0; i < n_dit; ++i) {
        d2d(dit_cnn1[i], st.dit_cnn1[i].get(), 2 * 2 * 512);
        d2d(dit_cnn2[i], st.dit_cnn2[i].get(), 2 * 2 * 512);
        if (row_elems > 0) {
            if (dit_k[i].size() < 2 * row_elems) dit_k[i] = DeviceBuffer<float>(2 * row_elems, "flow_snap_dit");
            if (dit_v[i].size() < 2 * row_elems) dit_v[i] = DeviceBuffer<float>(2 * row_elems, "flow_snap_dit");
            FAF_HIP_CHECK(hipMemcpyAsync(dit_k[i].get(), st.dit_k[i].get(), row_elems * sizeof(float), hipMemcpyDeviceToDevice, stream), "snap save dk0");
            FAF_HIP_CHECK(hipMemcpyAsync(dit_k[i].get() + row_elems, st.dit_k[i].get() + stride_elems, row_elems * sizeof(float), hipMemcpyDeviceToDevice, stream), "snap save dk1");
            FAF_HIP_CHECK(hipMemcpyAsync(dit_v[i].get(), st.dit_v[i].get(), row_elems * sizeof(float), hipMemcpyDeviceToDevice, stream), "snap save dv0");
            FAF_HIP_CHECK(hipMemcpyAsync(dit_v[i].get() + row_elems, st.dit_v[i].get() + stride_elems, row_elems * sizeof(float), hipMemcpyDeviceToDevice, stream), "snap save dv1");
        }
    }
}

void MiniCpmFlowSnapshot::restore(MiniCpmFlowState &st, hipStream_t stream) const {
    st.reset();
    st.ensure(64);
    st.enc1_past = enc1_past;
    st.enc2_past = enc2_past;
    st.dit_past = dit_past;
    st.enc_has_cache = enc_has_cache;
    st.dit_has_cache = dit_has_cache;

    auto d2d = [&](float *dst, const DeviceBuffer<float> &src, size_t n) {
        if (n == 0) return;
        FAF_HIP_CHECK(hipMemcpyAsync(dst, src.get(), n * sizeof(float), hipMemcpyDeviceToDevice, stream), "snap restore");
    };
    d2d(st.spk_proj.get(), spk_proj, 80);
    d2d(st.enc_cnn1.get(), enc_cnn1, 2 * 512);
    d2d(st.enc_cnn2.get(), enc_cnn2, 4 * 512);
    for (int i = 0; i < 6; ++i) {
        d2d(st.enc1_k[i].get(), enc1_k[i], (size_t)enc1_past * 512);
        d2d(st.enc1_v[i].get(), enc1_v[i], (size_t)enc1_past * 512);
    }
    for (int i = 0; i < 4; ++i) {
        d2d(st.enc2_k[i].get(), enc2_k[i], (size_t)enc2_past * 512);
        d2d(st.enc2_v[i].get(), enc2_v[i], (size_t)enc2_past * 512);
    }
    const size_t n_dit = dit_cnn1.size();
    const size_t row_elems = (size_t)dit_past * 512;
    const size_t stride_elems = (size_t)MiniCpmFlowState::kMaxKv * 512;
    for (size_t i = 0; i < n_dit; ++i) {
        d2d(st.dit_cnn1[i].get(), dit_cnn1[i], 2 * 2 * 512);
        d2d(st.dit_cnn2[i].get(), dit_cnn2[i], 2 * 2 * 512);
        if (row_elems > 0) {
            FAF_HIP_CHECK(hipMemcpyAsync(st.dit_k[i].get(), dit_k[i].get(), row_elems * sizeof(float), hipMemcpyDeviceToDevice, stream), "snap res dk0");
            FAF_HIP_CHECK(hipMemcpyAsync(st.dit_k[i].get() + stride_elems, dit_k[i].get() + row_elems, row_elems * sizeof(float), hipMemcpyDeviceToDevice, stream), "snap res dk1");
            FAF_HIP_CHECK(hipMemcpyAsync(st.dit_v[i].get(), dit_v[i].get(), row_elems * sizeof(float), hipMemcpyDeviceToDevice, stream), "snap res dv0");
            FAF_HIP_CHECK(hipMemcpyAsync(st.dit_v[i].get() + stride_elems, dit_v[i].get() + row_elems, row_elems * sizeof(float), hipMemcpyDeviceToDevice, stream), "snap res dv1");
        }
    }
}

}  // namespace faf
