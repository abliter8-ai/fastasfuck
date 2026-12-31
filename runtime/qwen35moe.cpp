#include "runtime/qwen35moe.hpp"

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/log.hpp"
#include "kernels/ablit.hpp"
#include "kernels/embedding.hpp"
#include "kernels/kv8.hpp"
#include "kernels/linear.hpp"
#include "kernels/linear_wmma.hpp"
#include "kernels/logits_bias.hpp"
#include "kernels/moe_grouped.hpp"
#include "kernels/moe_router.hpp"
#include "kernels/residual.hpp"
#include "kernels/rope.hpp"
#include "kernels/swiglu.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace faf {
using kernels::Act;
namespace {

constexpr int64_t kHD = 128;
constexpr const char *kLm = "model.language_model.";
constexpr uint32_t kSnapMagic = 0x53353351u;  // "Q35S"

size_t act_bytes(kernels::Act act) { return act == kernels::Act::BF16 ? 2u : 4u; }

int64_t meta_i64(const FafFile &f, const std::string &key, int64_t def) {
    const auto &m = f.meta();
    auto it = m.find(key);
    return it == m.end() ? def : std::stoll(it->second);
}

float meta_f32(const FafFile &f, const std::string &key, float def) {
    const auto &m = f.meta();
    auto it = m.find(key);
    return it == m.end() ? def : std::stof(it->second);
}

std::string meta_str(const FafFile &f, const std::string &key, const std::string &def) {
    const auto &m = f.meta();
    auto it = m.find(key);
    return it == m.end() ? def : it->second;
}

bool layer_is_attn(const FafFile &f, int64_t i) {
    const std::string p = std::string(kLm) + "layers." + std::to_string(i) + ".";
    return f.find(p + "self_attn.qkv") != nullptr;
}

}  // namespace

// ---------------------------------------------------------------- Qwen35MoeModel

Qwen35MoeModel::Qwen35MoeModel(const std::string &weights, const std::string & /*ngram*/, Act act,
                               bool allow_truncated, int64_t /*ngram_cache_rows*/, float yarn_factor,
                               const std::string &vision, bool /*ngram_in_ram*/)
    : act_(act) {
    FAF_CHECK(act == Act::F32 || act == Act::BF16, "Qwen35MoeModel: unsupported activation dtype ", (int)act);
    FAF_CHECK(vision.empty(), "Qwen35MoeModel: vision tower not wired in Phase 1 (set vision = off)");
    FAF_CHECK(std::isfinite(yarn_factor) && yarn_factor >= 1.0f && yarn_factor <= 8.0f,
              "Qwen35MoeModel: yarn_factor = ", yarn_factor, " out of [1, 8]");

    w_ = std::make_unique<FafDevice>(weights);
    const FafFile &f = w_->file();
    FAF_CHECK(f.meta("arch") == "qwen35moe" && f.meta("globals") == "yes" &&
                  (allow_truncated || f.meta("complete") == "yes"),
              "Qwen35MoeModel: '", weights, "' is arch '", f.meta("arch"), "', globals '", f.meta("globals"),
              "', complete '", f.meta("complete"), "' - expected a complete qwen35moe conversion");

    Qwen35MoeDims &D = dims_;
    D.layers = 0;
    while (f.find(std::string(kLm) + "layers." + std::to_string(D.layers) + ".input_layernorm.weight") != nullptr)
        ++D.layers;
    FAF_CHECK(D.layers >= 1, "Qwen35MoeModel: no decoder layers found in '", weights, "'");

    const FafTensor *t_emb = f.find(std::string(kLm) + "embed_tokens.weight");
    const FafTensor *t_head = f.find("lm_head.weight");
    FAF_CHECK(t_emb && t_head, "Qwen35MoeModel: missing embed_tokens or lm_head");
    D.vocab = t_emb->shape.at(0);
    D.d = t_emb->shape.at(1);
    D.top_k = meta_i64(f, "top_k", 8);
    D.trained_positions = meta_i64(f, "trained_positions", 262144);
    D.eps = meta_f32(f, "rms_norm_eps", 1e-6f);
    D.rope_theta = meta_f32(f, "rope_theta", 1e7f);
    D.yarn_factor = yarn_factor;

    const std::string ga = meta_str(f, "gdn_gate_act", "silu");
    if (ga == "silu") gate_act_ = kernels::GateAct::SiLU;
    else if (ga == "sigmoid") gate_act_ = kernels::GateAct::Sigmoid;
    else FAF_FAIL("Qwen35MoeModel: unknown gdn_gate_act '", ga, "'");

    shared_separate_ = f.find(std::string(kLm) + "layers.0.mlp.shared_expert.gate_up") != nullptr;
    if (f.meta().count("shared_expert"))
        FAF_CHECK(f.meta("shared_expert") == (shared_separate_ ? "separate" : "stacked"),
                  "Qwen35MoeModel: shared_expert metadata mismatch");

    // Infer MoE / GDN / Attn dimensions from actual tensors
    const FafTensor *t_router0 = f.find(std::string(kLm) + "layers.0.mlp.router");
    const FafTensor *t_gu0 = f.find(std::string(kLm) + "layers.0.mlp.experts_gate_up");
    FAF_CHECK(t_router0 && t_gu0, "Qwen35MoeModel: missing layer 0 router or experts_gate_up");
    D.experts = t_router0->shape.at(0) - 1;
    const int64_t Estack = D.experts + (shared_separate_ ? 0 : 1);
    FAF_CHECK(t_gu0->shape.at(0) % (2 * Estack) == 0, "Qwen35MoeModel: experts_gate_up rows mismatch");
    D.inter = t_gu0->shape.at(0) / (2 * Estack);

    D.is_attention.resize((size_t)D.layers, false);
    for (int64_t i = 0; i < D.layers; ++i) {
        D.is_attention[(size_t)i] = layer_is_attn(f, i);
        const std::string P = std::string(kLm) + "layers." + std::to_string(i) + ".";
        if (D.is_attention[(size_t)i]) {
            const FafTensor *tqkv = f.find(P + "self_attn.qkv");
            const FafTensor *tqn = f.find(P + "self_attn.q_norm.weight");
            const FafTensor *to = f.find(P + "self_attn.o_proj.weight");
            D.hd = tqn->shape.at(0);
            D.hq = to->shape.at(1) / D.hd;
            D.astride = tqkv->shape.at(0);
            const int64_t kv_rows = D.astride - 2 * D.hq * D.hd;
            FAF_CHECK(kv_rows > 0 && kv_rows % (2 * D.hd) == 0, "Qwen35MoeModel: bad qkv shape");
            D.hkv = kv_rows / (2 * D.hd);
        } else {
            const FafTensor *tip = f.find(P + "linear_attn.in_proj");
            const FafTensor *tA = f.find(P + "linear_attn.A_log");
            const FafTensor *tc = f.find(P + "linear_attn.conv1d.weight");
            D.gv = tA->shape.at(0);
            D.gz = D.gv * kHD;
            D.conv_c = tc->shape.at(0);
            D.gk = (D.conv_c - D.gz) / (2 * kHD);
            D.gstride = tip->shape.at(0);
            FAF_CHECK(D.gstride == D.conv_c + D.gz + 2 * D.gv, "Qwen35MoeModel: bad GDN in_proj stride");
        }
    }
    const float prf = meta_f32(f, "partial_rotary_factor", 0.25f);
    D.rot = (int64_t)std::llround((double)D.hd * (double)prf);
    FAF_CHECK(D.rot > 0 && D.rot <= D.hd && (D.rot % 2) == 0, "Qwen35MoeModel: bad rot=", D.rot);

    if (yarn_factor > 1.0f) {
        const auto yarn = kernels::rope_yarn(D.rope_theta, D.rot, yarn_factor, D.trained_positions);
        inv_freq_ = DeviceBuffer<float>::from_host(yarn.inv_freq, "q35 inv_freq (YaRN)");
        D.rope_scale = yarn.cos_sin_scale;
    } else {
        inv_freq_ = DeviceBuffer<float>::from_host(kernels::rope_inv_freq(D.rope_theta, D.rot), "q35 inv_freq");
        D.rope_scale = 1.0f;
    }

    if (t_emb->encoding == FafEncoding::Q8RowMajor) {
        embed_q8_ = w_->q8(std::string(kLm) + "embed_tokens.weight", {D.vocab, D.d});
    } else {
        embed_ = w_->bf16(std::string(kLm) + "embed_tokens.weight", {D.vocab, D.d});
    }
    final_norm_ = w_->f32(std::string(kLm) + "norm.weight", {D.d});
    lm_head_ = w_->qw("lm_head.weight", {D.vocab, D.d});

    layers_.reserve((size_t)D.layers);
    for (int64_t i = 0; i < D.layers; ++i) {
        Layer l;
        const std::string P = std::string(kLm) + "layers." + std::to_string(i) + ".";
        l.is_attention = D.is_attention[(size_t)i];
        l.input_layernorm = w_->f32(P + "input_layernorm.weight", {D.d});
        l.post_attention_layernorm = w_->f32(P + "post_attention_layernorm.weight", {D.d});
        if (l.is_attention) {
            l.qkv = w_->qw(P + "self_attn.qkv", {D.astride, D.d});
            l.o_proj = w_->qw(P + "self_attn.o_proj.weight", {D.d, D.hq * D.hd});
            l.q_norm = w_->f32(P + "self_attn.q_norm.weight", {D.hd});
            l.k_norm = w_->f32(P + "self_attn.k_norm.weight", {D.hd});
        } else {
            l.in_proj = w_->qw(P + "linear_attn.in_proj", {D.gstride, D.d});
            l.out_proj = w_->qw(P + "linear_attn.out_proj.weight", {D.d, D.gz});
            l.A_log = w_->f32(P + "linear_attn.A_log", {D.gv});
            l.dt_bias = w_->f32(P + "linear_attn.dt_bias", {D.gv});
            l.conv_w = w_->f32(P + "linear_attn.conv1d.weight", {D.conv_c, 1, kernels::kGdnConvWidth});
            l.gdn_norm = w_->f32(P + "linear_attn.norm.weight", {kHD});
        }
        l.router = w_->bf16(P + "mlp.router", {D.experts + 1, D.d});
        l.gate_up = w_->qw(P + "mlp.experts_gate_up", {Estack * 2 * D.inter, D.d});
        l.down = w_->qw(P + "mlp.experts_down", {Estack * D.d, D.inter});
        if (shared_separate_) {
            l.shared_gate_up = w_->qw(P + "mlp.shared_expert.gate_up", {2 * D.inter, D.d});
            l.shared_down = w_->qw(P + "mlp.shared_expert.down_proj.weight", {D.d, D.inter});
        }
        layers_.push_back(l);
    }
}

const Qwen35MoeModel::Layer &Qwen35MoeModel::layer(int64_t i) const {
    FAF_CHECK(i >= 0 && i < (int64_t)layers_.size(), "Qwen35MoeModel::layer: ", i, " out of range");
    return layers_[(size_t)i];
}

void Qwen35MoeModel::make_lm_head_rabitq(const kernels::RabitqHeadConfig &cfg, int threads) {
    FAF_CHECK(!has_lm_head_rabitq(), "Qwen35MoeModel::make_lm_head_rabitq: already built");
    FAF_CHECK(lm_head_.bits == 8, "Qwen35MoeModel::make_lm_head_rabitq: Q8 LM head required, got bits=", lm_head_.bits);
    lm_head_rabitq_ = kernels::build_rabitq_head(lm_head_.q8, cfg, threads);
}

const NgramRowSource &Qwen35MoeModel::ngram_rows() const {
    FAF_FAIL("Qwen35MoeModel: no PLE n-gram rows");
}

const VisionTower &Qwen35MoeModel::vision() const {
    FAF_FAIL("Qwen35MoeModel: no vision tower loaded");
}

// ---------------------------------------------------------------- Qwen35MoeSession

Qwen35MoeSession::Qwen35MoeSession(const Qwen35MoeModel &model, int64_t capacity, int64_t max_tokens,
                                   PrefillMath prefill_math, bool /*mtp*/, KvFormat kv, int64_t n_slots,
                                   int64_t pool_capacity)
    : m_(model),
      capacity_(capacity),
      max_tokens_(max_tokens),
      prefill_math_(prefill_math),
      kv_format_(kv) {
    const Qwen35MoeDims &D = m_.dims();
    FAF_CHECK(capacity >= 1 && capacity <= D.max_positions(), "Qwen35MoeSession: bad capacity ", capacity);
    FAF_CHECK(max_tokens >= 1 && n_slots >= 1, "Qwen35MoeSession: bad max_tokens/n_slots");
    FAF_HIP_CHECK(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking), "Qwen35MoeSession stream");

    const bool q8 = (kv_format_ == KvFormat::Q8);
    const int64_t W = D.hkv * D.hd;
    const size_t e = act_bytes(m_.act());
    int n_attn = 0;
    attn_idx_.assign((size_t)D.layers, -1);
    for (int64_t i = 0; i < D.layers; ++i)
        if (D.is_attention[(size_t)i]) attn_idx_[(size_t)i] = n_attn++;

    KvPoolSpec spec;
    spec.n_attn_layers = n_attn;
    spec.act = m_.act();
    spec.kv_q8 = q8;
    spec.W = W;
    spec.has_qsa = false;
    spec.has_mtp = false;
    const int64_t pc = pool_capacity > 0 ? pool_capacity : capacity * n_slots;
    kv_pool_ = std::make_unique<KvPagePool>(spec, pc, /*precommit=*/true);

    const int64_t max_pages = (capacity + kKvPageSize - 1) / kKvPageSize;
    seqs_.reserve((size_t)n_slots);
    for (int64_t s = 0; s < n_slots; ++s) {
        auto sq = std::make_unique<Qwen35MoeSeqState>();
        sq->capacity = capacity;
        sq->d_block_table = DeviceBuffer<int32_t>((size_t)max_pages, "q35 block_table");
        sq->conv_state.resize((size_t)D.layers);
        sq->conv_spare.resize((size_t)D.layers);
        sq->rec_state.resize((size_t)D.layers);
        sq->rec_spare.resize((size_t)D.layers);
        sq->kv8_tail[0].resize((size_t)D.layers);
        sq->kv8_tail[1].resize((size_t)D.layers);
        for (int64_t i = 0; i < D.layers; ++i) {
            if (D.is_attention[(size_t)i]) {
                if (q8) {
                    const size_t tb = kernels::kv8_tail_bytes(W, m_.act());
                    sq->kv8_tail[0][(size_t)i] = DeviceBuffer<uint8_t>(tb, "q35 kv8 tail 0");
                    sq->kv8_tail[1][(size_t)i] = DeviceBuffer<uint8_t>(tb, "q35 kv8 tail 1");
                }
            } else {
                const size_t cb = (size_t)((kernels::kGdnConvWidth - 1) * D.conv_c) * e;
                const size_t rb = (size_t)(D.gv * kHD * kHD);
                sq->conv_state[(size_t)i] = DeviceBuffer<uint8_t>(cb, "q35 conv_state");
                sq->conv_spare[(size_t)i] = DeviceBuffer<uint8_t>(cb, "q35 conv_spare");
                sq->rec_state[(size_t)i] = DeviceBuffer<float>(rb, "q35 rec_state");
                sq->rec_spare[(size_t)i] = DeviceBuffer<float>(rb, "q35 rec_spare");
            }
        }
        FAF_HIP_CHECK(hipStreamCreateWithFlags(&sq->copy_stream, hipStreamNonBlocking), "q35 copy stream");
        seqs_.push_back(std::move(sq));
    }

    const int64_t T = max_tokens;
    const int64_t A = D.top_k + (m_.shared_separate() ? 0 : 1);
    const int64_t max_proj = std::max(D.gstride, D.astride);
    ids_ = DeviceBuffer<int32_t>((size_t)T, "q35 ids");
    route_ids_ = DeviceBuffer<int32_t>((size_t)(T * A), "q35 route_ids");
    x_ = DeviceBuffer<uint8_t>((size_t)(T * D.d) * e, "q35 x");
    u_ = DeviceBuffer<uint8_t>((size_t)(T * D.d) * e, "q35 u");
    y_ = DeviceBuffer<uint8_t>((size_t)(T * D.d) * e, "q35 y");
    sh_y_ = DeviceBuffer<uint8_t>((size_t)(T * D.d) * e, "q35 sh_y");
    sh_hh_ = DeviceBuffer<uint8_t>((size_t)(T * D.inter) * e, "q35 sh_hh");
    proj_ = DeviceBuffer<uint8_t>((size_t)(T * max_proj) * e, "q35 proj");
    qkv_ = DeviceBuffer<uint8_t>((size_t)(T * D.conv_c) * e, "q35 qkv");
    core_ = DeviceBuffer<uint8_t>((size_t)(T * std::max(D.gz, D.hq * D.hd)) * e, "q35 core");
    gnorm_ = DeviceBuffer<uint8_t>((size_t)(T * D.gz) * e, "q35 gnorm");
    gu_ = DeviceBuffer<uint8_t>((size_t)(T * A * 2 * D.inter) * e, "q35 gu");
    hh_ = DeviceBuffer<uint8_t>((size_t)(T * A * D.inter) * e, "q35 hh");
    last_logits_src_ = DeviceBuffer<uint8_t>((size_t)(T * D.d) * e, "q35 last_logits_src");
    beta_ = DeviceBuffer<float>((size_t)(T * D.gv), "q35 beta");
    g_ = DeviceBuffer<float>((size_t)(T * D.gv), "q35 g");
    router_logits_ = DeviceBuffer<float>((size_t)(T * (D.experts + 1)), "q35 router_logits");
    route_coef_ = DeviceBuffer<float>((size_t)(T * A), "q35 route_coef");
    group_partial_ = DeviceBuffer<float>((size_t)(T * A * D.d), "q35 group_partial");

    const kernels::AttentionShape max_as{T, capacity - T > 0 ? capacity - T : 0, D.hq, D.hkv, D.hd, D.astride, 2 * D.hd};
    attn_ws_bytes_ = std::max(kernels::attention_workspace_bytes(max_as),
                              m_.act() == Act::BF16 ? kernels::attention_wmma_workspace_bytes(max_as) : (size_t)0);
    attn_ws_ = DeviceBuffer<float>((attn_ws_bytes_ + 3) / 4, "q35 attn_ws");

    moe_ws_bytes_ = kernels::moe_route_workspace_bytes(T, A, D.experts + (m_.shared_separate() ? 0 : 1));
    moe_ws_ = DeviceBuffer<uint8_t>(moe_ws_bytes_, "q35 moe_ws");

    if (q8) {
        kv_new_ = DeviceBuffer<uint8_t>((size_t)(T * 2 * W) * e, "q35 kv_new");
        kv8_stage_ = DeviceBuffer<uint8_t>((size_t)(capacity * 2 * W) * e, "q35 kv8_stage");
        kv8_err_ = DeviceBuffer<uint32_t>(3, "q35 kv8_err");
        FAF_HIP_CHECK(hipMemsetAsync(kv8_err_.get(), 0, 3 * sizeof(uint32_t), stream_), "q35 kv8_err zero");
    }

    const int64_t max_k = std::max({D.d, D.gz, D.hq * D.hd, D.inter});
    if (m_.act() == Act::BF16) {
        x_packed_ = DeviceBuffer<uint16_t>((size_t)(T * max_k), "q35 x_packed");
        expand_ws_bytes_ = (size_t)(128 * max_k) * 2;
        expand_ws_ = DeviceBuffer<uint16_t>(expand_ws_bytes_ / 2, "q35 expand_ws");
    }

    const int64_t max_logits_rows = std::min<int64_t>(T, 64);
    logits_ = DeviceBuffer<float>((size_t)(max_logits_rows * D.vocab), "q35 logits");
    cand_ws_bytes_ = kernels::logits_topk_workspace_bytes(max_logits_rows, D.vocab);
    cand_ws_ = DeviceBuffer<uint8_t>(cand_ws_bytes_, "q35 cand_ws");
    cand_dev_ = DeviceBuffer<uint8_t>(
        (size_t)max_logits_rows * (kernels::kLogitCands * sizeof(kernels::LogitCand) + sizeof(uint32_t)),
        "q35 cand_dev");

    emb_err_ = DeviceBuffer<kernels::EmbeddingError>(1, "q35 emb_err");
    router_err_ = DeviceBuffer<uint32_t>(3, "q35 router_err");
    expert_err_ = DeviceBuffer<uint32_t>(3, "q35 expert_err");
    FAF_HIP_CHECK(hipMemsetAsync(router_err_.get(), 0, 3 * sizeof(uint32_t), stream_), "q35 router_err zero");
    FAF_HIP_CHECK(hipMemsetAsync(expert_err_.get(), 0, 3 * sizeof(uint32_t), stream_), "q35 expert_err zero");
    FAF_HIP_CHECK(hipStreamSynchronize(stream_), "q35 init sync");
}

Qwen35MoeSession::~Qwen35MoeSession() {
    if (stream_) {
        (void)hipStreamSynchronize(stream_);
        (void)hipStreamDestroy(stream_);
    }
    for (auto &sq : seqs_) {
        if (sq && sq->copy_stream) {
            (void)hipStreamSynchronize(sq->copy_stream);
            (void)hipStreamDestroy(sq->copy_stream);
        }
    }
}

int64_t Qwen35MoeSession::pos(int seq) const {
    FAF_CHECK(seq >= 0 && seq < n_slots(), "Qwen35MoeSession::pos: bad seq ", seq);
    return seqs_[(size_t)seq]->pos;
}

void Qwen35MoeSession::reset() {
    broken_ = false;
    for (int i = 0; i < n_slots(); ++i) reset(i);
    clear_pending_cands();
}

void Qwen35MoeSession::reset(int seq) {
    FAF_CHECK(seq >= 0 && seq < n_slots(), "Qwen35MoeSession::reset: bad seq ", seq);
    auto &sq = *seqs_[(size_t)seq];
    kv_pool_->release_all(sq.block_table);
    sq.synced_pages = 0;
    sq.ensured_rows = 0;
    sq.pos = 0;
    sq.tail_cur = 0;
    sq.pending3.clear();
    sq.verify_pending = false;
    sq.verify_rows = 0;
    sq.verify_carry = 0;
    sq.verify_backup.clear();
    for (int64_t i = 0; i < m_.dims().layers; ++i) {
        if (m_.dims().is_attention[i]) {
            if (kv_format_ == KvFormat::Q8) {
                FAF_HIP_CHECK(hipMemsetAsync(sq.kv8_tail[0][i].get(), 0, sq.kv8_tail[0][i].size(), stream_), "tail0");
                FAF_HIP_CHECK(hipMemsetAsync(sq.kv8_tail[1][i].get(), 0, sq.kv8_tail[1][i].size(), stream_), "tail1");
            }
        } else {
            FAF_HIP_CHECK(hipMemsetAsync(sq.conv_state[i].get(), 0, sq.conv_state[i].size(), stream_), "conv zero");
            FAF_HIP_CHECK(hipMemsetAsync(sq.rec_state[i].get(), 0, sq.rec_state[i].size() * sizeof(float), stream_),
                          "rec zero");
        }
    }
    FAF_HIP_CHECK(hipStreamSynchronize(stream_), "q35 reset sync");
}

void Qwen35MoeSession::set_positions(int seq, std::vector<int64_t> pos3) {
    FAF_CHECK(seq >= 0 && seq < n_slots(), "Qwen35MoeSession::set_positions: bad seq");
    seqs_[(size_t)seq]->pending3 = std::move(pos3);
}

void Qwen35MoeSession::clear_pending_cands() {
    want_cands_ = false;
    want_shortlist_ = false;
    cand_n_valid_ = 0;
    mask_rows_ = 0;
    mask_words_ = 0;
    bias_n_ = 0;
}

void Qwen35MoeSession::want_candidates(int64_t n_valid, const uint32_t *mask_bits, int64_t mask_rows,
                                       int64_t mask_words, const kernels::LogitBiasEntry *bias, int64_t bias_n,
                                       bool shortlist, int32_t rq_k_thr, float rq_margin, int32_t rq_seed_clamp_k) {
    const int64_t V = m_.dims().vocab;
    FAF_CHECK(n_valid >= 1 && n_valid <= V, "Qwen35MoeSession::want_candidates: bad n_valid ", n_valid);
    want_cands_ = true;
    want_shortlist_ = shortlist;
    cand_n_valid_ = n_valid;
    mask_rows_ = 0;
    mask_words_ = 0;
    bias_n_ = 0;
    rq_k_thr_ = rq_k_thr;
    rq_margin_ = rq_margin;
    rq_seed_clamp_k_ = rq_seed_clamp_k;
    if (mask_bits && mask_rows > 0 && mask_words > 0) {
        const size_t words = (size_t)(mask_rows * mask_words);
        if (mask_dev_.size() < words) mask_dev_ = DeviceBuffer<uint32_t>(words, "q35 mask_dev");
        FAF_HIP_CHECK(hipMemcpyAsync(mask_dev_.get(), mask_bits, words * sizeof(uint32_t), hipMemcpyHostToDevice,
                                     stream_),
                      "q35 mask upload");
        mask_rows_ = mask_rows;
        mask_words_ = mask_words;
    }
    if (bias && bias_n > 0) {
        if (bias_dev_.size() < (size_t)bias_n)
            bias_dev_ = DeviceBuffer<kernels::LogitBiasEntry>((size_t)bias_n, "q35 bias_dev");
        FAF_HIP_CHECK(hipMemcpyAsync(bias_dev_.get(), bias, (size_t)bias_n * sizeof(kernels::LogitBiasEntry),
                                     hipMemcpyHostToDevice, stream_),
                      "q35 bias upload");
        bias_n_ = bias_n;
    }
}

void Qwen35MoeSession::ensure_seq_pages(Qwen35MoeSeqState &sq, int64_t end) {
    FAF_CHECK(end <= sq.capacity, "Qwen35MoeSession: position ", end, " exceeds capacity ", sq.capacity);
    if (!kv_pool_->ensure_pages(sq.block_table, end))
        throw runtime::KvPoolExhaustedError("Qwen35MoeSession: KV page pool exhausted");
    KvPagePool::sync_block_table(sq.block_table, sq.d_block_table, sq.synced_pages, stream_);
    sq.ensured_rows = std::max(sq.ensured_rows, end);
}

void Qwen35MoeSession::forward_seq_hidden(Qwen35MoeSeqState &sq, const std::vector<int32_t> &ids, int64_t n_logits,
                                          bool copy_logits_src, int64_t src_row_offset, bool emit_stage_probe,
                                          const uint16_t *ext_embeds_bf16, int64_t ext_T,
                                          std::vector<std::vector<float>> *out_layer_residuals) {
    const Qwen35MoeDims &D = m_.dims();
    const int64_t T = ext_embeds_bf16 ? ext_T : (int64_t)ids.size();
    FAF_CHECK(T >= 1 && T <= max_tokens_, "Qwen35MoeSession: bad T=", T, " max_tokens=", max_tokens_);
    FAF_CHECK(n_logits >= 0 && n_logits <= T, "Qwen35MoeSession: bad n_logits=", n_logits);
    const int64_t pos0 = sq.pos;
    ensure_seq_pages(sq, pos0 + T);

    const Act act = m_.act();
    const size_t e = act_bytes(act);
    const bool wmma = (prefill_math_ == PrefillMath::WmmaBf16 && act == Act::BF16);
    const bool q8 = (kv_format_ == KvFormat::Q8);
    const bool sep = m_.shared_separate();
    const int64_t A = D.top_k + (sep ? 0 : 1);
    const int64_t Estack = D.experts + (sep ? 0 : 1);
    const int64_t W = D.hkv * D.hd;
    const int64_t page_stride = (int64_t)kv_pool_->page_bytes();
    const bool fresh = (pos0 == 0);
    const ProbeType pt = (act == Act::BF16) ? ProbeType::BF16 : ProbeType::F32;

    auto show = [&](const std::string &name, const void *ptr, int64_t cols, ProbeType t) {
        if (emit_stage_probe && probe_) {
            FAF_HIP_CHECK(hipStreamSynchronize(stream_), "q35 probe sync");
            probe_(name, ptr, T, cols, t);
        }
    };
    auto lin = [&](const void *in, const QWeightView &w, void *out, int64_t M, Act out_act) {
        if (wmma && M >= kWmmaMinTokens) {
            if (x_packed_.get() && expand_ws_.get() && M >= 512)
                kernels::linear_qw_wmma_packed(in, x_packed_.get(), w, out, M, act, out_act, stream_,
                                               expand_ws_.get(), expand_ws_bytes_);
            else
                kernels::linear_qw_wmma(in, w, out, M, act, out_act, stream_);
        } else {
            kernels::linear_qw(in, w, out, M, act, out_act, stream_);
        }
    };

    if (ext_embeds_bf16 != nullptr) {
        FAF_CHECK(act == Act::BF16, "Qwen35MoeSession: external embeddings require BF16 activation path");
        FAF_HIP_CHECK(hipMemcpyAsync(x_.get(), ext_embeds_bf16, (size_t)(T * D.d) * 2, hipMemcpyHostToDevice, stream_),
                      "q35 ext_embeds h2d");
    } else {
        FAF_HIP_CHECK(hipMemcpyAsync(ids_.get(), ids.data(), (size_t)T * sizeof(int32_t), hipMemcpyHostToDevice, stream_),
                      "q35 ids h2d");
        kernels::reset_embedding_error(emb_err_.get(), stream_);
        if (m_.is_embed_q8())
            kernels::embedding_lookup(ids_.get(), T, m_.embed_q8(), x_.get(), act, emb_err_.get(), stream_);
        else
            kernels::embedding_lookup(ids_.get(), T, m_.embed(), D.vocab, D.d, x_.get(), act, emb_err_.get(), stream_);
    }
    show("llm.embed_out", x_.get(), D.d, pt);

    const float attn_scale = 1.0f / std::sqrt((float)D.hd);


    for (int64_t i = 0; i < D.layers; ++i) {
        const Qwen35MoeModel::Layer &l = m_.layer(i);
        kernels::rmsnorm_zc(x_.get(), l.input_layernorm, u_.get(), T, D.d, D.eps, act, stream_);

        if (!l.is_attention) {
            // Gated DeltaNet (30 layers)
            lin(u_.get(), l.in_proj, proj_.get(), T, act);
            const kernels::GdnFrontShape gs{T, D.gk, kHD, D.gv, kHD, D.gstride, D.conv_c + D.gz, D.conv_c + D.gz + D.gv};
            const kernels::DeltaRuleShape ds{T, D.gk, D.gv, D.conv_c};
            if (act == Act::BF16 && T <= 16 && (!wmma || T < kWmmaMinTokens)) {
                kernels::gdn_decode_fused(proj_.get(), gs, D.conv_c, l.conv_w, sq.conv_state[(size_t)i].get(),
                                          sq.conv_spare[(size_t)i].get(), fresh, l.A_log, l.dt_bias,
                                          sq.rec_state[(size_t)i].get(), sq.rec_spare[(size_t)i].get(), fresh,
                                          l.gdn_norm, D.eps, gnorm_.get(), act, stream_, m_.gate_act());
                std::swap(sq.conv_state[(size_t)i], sq.conv_spare[(size_t)i]);
                std::swap(sq.rec_state[(size_t)i], sq.rec_spare[(size_t)i]);
            } else {
                kernels::gdn_front(proj_.get(), gs, l.conv_w, sq.conv_state[(size_t)i].get(),
                                   sq.conv_state[(size_t)i].get(), fresh, l.A_log, l.dt_bias, qkv_.get(),
                                   beta_.get(), g_.get(), act, stream_);
                if (act == Act::BF16 && wmma && T >= kWmmaMinTokens) {
                    kernels::DeltaRuleNorm dn{proj_.get() + (size_t)D.conv_c * e, D.gstride, l.gdn_norm, D.eps,
                                              nullptr, 0, m_.gate_act()};
                    kernels::delta_rule(qkv_.get(), beta_.get(), g_.get(), ds, sq.rec_state[(size_t)i].get(),
                                        sq.rec_state[(size_t)i].get(), fresh, gnorm_.get(), act, stream_,
                                        kernels::DeltaRulePath::ChunkedWmma, precision_.gdn, dn);
                } else {
                    kernels::delta_rule(qkv_.get(), beta_.get(), g_.get(), ds, sq.rec_state[(size_t)i].get(),
                                        sq.rec_state[(size_t)i].get(), fresh, core_.get(), act, stream_,
                                        kernels::DeltaRulePath::Auto, precision_.gdn);
                    kernels::rmsnorm_gated(core_.get(), proj_.get() + (size_t)D.conv_c * e, l.gdn_norm, gnorm_.get(),
                                           T * D.gv, kHD, D.eps, m_.gate_act(), act, stream_, D.gv, D.gstride);
                }
            }
            lin(gnorm_.get(), l.out_proj, y_.get(), T, act);
        } else {
            // Dense GQA full attention (10 layers, NO QSA indexer)
            const int ai = attn_idx_[(size_t)i];
            lin(u_.get(), l.qkv, proj_.get(), T, act);
            const uint8_t *k_in = proj_.get() + (size_t)(D.hq * 2 * D.hd) * e;
            const uint8_t *v_in = k_in + (size_t)W * e;

            if (q8) {
                uint8_t *k_new = kv_new_.get();
                uint8_t *v_new = k_new + (size_t)W * e;
                kernels::NormRopeJob jobs[3];
                jobs[0] = {proj_.get(), D.astride, 2 * D.hd, proj_.get(), D.astride, 2 * D.hd, D.hq, D.hd, l.q_norm};
                jobs[1] = {k_in, D.astride, D.hd, k_new, 2 * W, D.hd, D.hkv, D.hd, l.k_norm};
                jobs[2] = {v_in, D.astride, D.hd, v_new, 2 * W, D.hd, D.hkv, D.hd, nullptr};
                kernels::qk_norm_rope_jobs(jobs, 3, T, D.eps, D.rot, pos0, m_.inv_freq(), act, stream_,
                                           m_.rope_scale());
                const int tc = sq.tail_cur;
                const int tn = 1 - tc;
                const uint8_t *tail_in = (pos0 % kernels::kKv8Group) ? sq.kv8_tail[tc][(size_t)i].get() : nullptr;
                kernels::kv8_commit(k_new, v_new, 2 * W, T, pos0, tail_in, sq.kv8_tail[tn][(size_t)i].get(),
                                    kv_pool_->attn_kv_base(ai), kKvPageSize, W, act, kv8_err_.get(), stream_,
                                    sq.d_block_table.get(), page_stride);
                const kernels::Kv8View kv{kv_pool_->attn_kv_base(ai),
                                          kKvPageSize,
                                          W,
                                          tail_in,
                                          k_new,
                                          v_new,
                                          2 * W,
                                          pos0,
                                          nullptr,
                                          nullptr,
                                          0,
                                          sq.d_block_table.get(),
                                          page_stride};
                const kernels::AttentionShape as{T, pos0, D.hq, D.hkv, D.hd, D.astride, 2 * D.hd};
                if (wmma && T >= kWmmaAttnMinTokens)
                    kernels::attention_wmma(proj_.get(), proj_.get() + (size_t)D.hd * e, kv, as, attn_scale,
                                            core_.get(), attn_ws_.get(), attn_ws_bytes_, act, stream_,
                                            precision_.attention);
                else
                    kernels::attention(proj_.get(), proj_.get() + (size_t)D.hd * e, kv, as, attn_scale, core_.get(),
                                       attn_ws_.get(), attn_ws_bytes_, act, stream_);
            } else {
                uint8_t *k_base = kv_pool_->attn_k_base(ai);
                uint8_t *v_base = kv_pool_->attn_v_base(ai);
                kernels::NormRopeJob jobs[3];
                jobs[0] = {proj_.get(), D.astride, 2 * D.hd, proj_.get(), D.astride, 2 * D.hd, D.hq, D.hd, l.q_norm};
                jobs[1] = {k_in, D.astride, D.hd, k_base, W, D.hd, D.hkv, D.hd, l.k_norm, sq.d_block_table.get(),
                           page_stride, pos0};
                jobs[2] = {v_in, D.astride, D.hd, v_base, W, D.hd, D.hkv, D.hd, nullptr, sq.d_block_table.get(),
                           page_stride, pos0};
                kernels::qk_norm_rope_jobs(jobs, 3, T, D.eps, D.rot, pos0, m_.inv_freq(), act, stream_,
                                           m_.rope_scale());
                const kernels::AttentionShape as{T, pos0, D.hq, D.hkv, D.hd, D.astride, 2 * D.hd};
                if (wmma && T >= kWmmaAttnMinTokens)
                    kernels::attention_wmma(proj_.get(), proj_.get() + (size_t)D.hd * e, k_base, v_base, kKvPageSize, as,
                                            attn_scale, core_.get(), attn_ws_.get(), attn_ws_bytes_, act, stream_,
                                            precision_.attention, sq.d_block_table.get(), page_stride);
                else
                    kernels::attention(proj_.get(), proj_.get() + (size_t)D.hd * e, k_base, v_base, kKvPageSize, as,
                                       attn_scale, core_.get(), attn_ws_.get(), attn_ws_bytes_, act, stream_,
                                       sq.d_block_table.get(), page_stride);
            }
            lin(core_.get(), l.o_proj, y_.get(), T, act);
        }

        project_ablit(y_.get(), T, i, ablit_active() ? ablit_->attn_w[(size_t)i] : 0.0f);
        kernels::residual_add(x_.get(), y_.get(), T * D.d, act, stream_);

        // MoE MLP
        kernels::rmsnorm_zc(x_.get(), l.post_attention_layernorm, u_.get(), T, D.d, D.eps, act, stream_);
        if (wmma && T >= kWmmaMinTokens)
            kernels::linear_bf16w_wmma(u_.get(), l.router, router_logits_.get(), T, D.experts + 1, D.d, act, Act::F32,
                                       stream_);
        else
            kernels::linear_bf16w(u_.get(), l.router, router_logits_.get(), T, D.experts + 1, D.d, act, Act::F32,
                                  stream_);
        kernels::moe_router(router_logits_.get(), D.experts + 1, T, D.experts, D.top_k,
                            sep ? nullptr : router_logits_.get() + D.experts, D.experts + 1, (int32_t)D.experts,
                            route_ids_.get(), route_coef_.get(), Act::F32, router_err_.get(), stream_);

        if (wmma && T >= kGroupedMinTokens) {
            kernels::moe_group_routes(route_ids_.get(), T, A, Estack, moe_ws_.get(), moe_ws_bytes_, expert_err_.get(),
                                      stream_);
            kernels::linear_qw_experts_gather_grouped(u_.get(), l.gate_up, Estack, moe_ws_.get(), moe_ws_bytes_, T, A,
                                                      gu_.get(), act, kernels::MoeMath::WmmaBf16, stream_);
            kernels::swiglu(gu_.get(), hh_.get(), T * A, D.inter, act, stream_);
            kernels::linear_qw_experts_combine_grouped(hh_.get(), l.down, Estack, route_ids_.get(), route_coef_.get(),
                                                       moe_ws_.get(), moe_ws_bytes_, group_partial_.get(), T, A,
                                                       y_.get(), act, kernels::MoeMath::WmmaBf16, stream_);
        } else {
            kernels::linear_qw_experts_gather_swiglu(u_.get(), l.gate_up, Estack, route_ids_.get(), T, A, hh_.get(),
                                                     act, expert_err_.get(), stream_);
            kernels::linear_qw_experts_combine(hh_.get(), l.down, Estack, route_ids_.get(), route_coef_.get(), T, A,
                                               y_.get(), act, expert_err_.get(), stream_);
        }
        if (sep) {
            lin(u_.get(), l.shared_gate_up, gu_.get(), T, act);
            kernels::swiglu(gu_.get(), sh_hh_.get(), T, D.inter, act, stream_);
            lin(sh_hh_.get(), l.shared_down, sh_y_.get(), T, act);
            kernels::moe_shared_add(y_.get(), sh_y_.get(), router_logits_.get() + D.experts, D.experts + 1, T, D.d,
                                    (uint32_t)D.experts, act, router_err_.get(), stream_);
        }
        project_ablit(y_.get(), T, i, ablit_active() ? ablit_->mlp_w[(size_t)i] : 0.0f);
        kernels::residual_add(x_.get(), y_.get(), T * D.d, act, stream_);

        if (out_layer_residuals) {
            if (out_layer_residuals->size() != (size_t)D.layers) {
                out_layer_residuals->assign((size_t)D.layers, std::vector<float>((size_t)D.d, 0.0f));
            }
            std::vector<uint16_t> host_row((size_t)D.d);
            const uint8_t *last_row = x_.get() + (size_t)((T - 1) * D.d) * e;
            FAF_HIP_CHECK(hipMemcpyAsync(host_row.data(), last_row, (size_t)D.d * sizeof(uint16_t),
                                         hipMemcpyDeviceToHost, stream_), "q35 residual capture");
            FAF_HIP_CHECK(hipStreamSynchronize(stream_), "q35 residual capture sync");
            auto &dst = (*out_layer_residuals)[(size_t)i];
            for (int64_t k = 0; k < D.d; ++k) {
                if (act == Act::BF16) {
                    uint32_t bits = static_cast<uint32_t>(host_row[(size_t)k]) << 16;
                    float f;
                    std::memcpy(&f, &bits, sizeof(f));
                    dst[(size_t)k] = f;
                } else {
                    uint16_t h = host_row[(size_t)k];
                    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
                    uint32_t exp = (h >> 10) & 0x1Fu;
                    uint32_t mant = h & 0x03FFu;
                    uint32_t bits = (exp == 0) ? sign : (exp == 31 ? (sign | 0x7F800000u | (mant << 13))
                                                                   : (sign | ((exp + 112u) << 23) | (mant << 13)));
                    float f;
                    std::memcpy(&f, &bits, sizeof(f));
                    dst[(size_t)k] = f;
                }
            }
        }

        if (i == 0) show("llm.layer0_out", x_.get(), D.d, pt);
        if (i == 3) show("llm.layer3_out", x_.get(), D.d, pt);
    }

    kernels::rmsnorm_zc(x_.get(), m_.final_norm(), u_.get(), T, D.d, D.eps, act, stream_);
    show("llm.final_norm_out", u_.get(), D.d, pt);
    if (copy_logits_src && n_logits > 0) {
        const uint8_t *src = u_.get() + (size_t)((T - n_logits) * D.d) * e;
        uint8_t *dst = last_logits_src_.get() + (size_t)(src_row_offset * D.d) * e;
        FAF_HIP_CHECK(hipMemcpyAsync(dst, src, (size_t)(n_logits * D.d) * e, hipMemcpyDeviceToDevice, stream_),
                      "q35 logits src copy");
    }
    if (q8) sq.tail_cur = 1 - sq.tail_cur;
    sq.pos = pos0 + T;
}

void Qwen35MoeSession::run_lm_head(const uint8_t *src, int64_t rows, bool compute_cands,
                                   std::vector<float> &out_logits) {
    const Qwen35MoeDims &D = m_.dims();
    const Act act = m_.act();
    FAF_CHECK(rows >= 1, "Qwen35MoeSession::run_lm_head: rows=0");
    if (compute_cands && want_cands_) {
        const int64_t max_rows = (int64_t)(logits_.size() / (size_t)D.vocab);
        FAF_CHECK(rows <= max_rows, "Qwen35MoeSession: candidate rows ", rows, " exceeds ", max_rows);
        auto *cd = reinterpret_cast<kernels::LogitCand *>(cand_dev_.get());
        auto *nan_ptr = reinterpret_cast<uint32_t *>(cd + rows * kernels::kLogitCands);
        const bool use_rq = want_shortlist_ && m_.has_lm_head_rabitq() && act == Act::BF16 && bias_n_ == 0 &&
                            mask_rows_ == 0;
        if (use_rq) {
            const kernels::RabitqHead &rq = m_.lm_head_rabitq();
            const size_t wsb = kernels::rabitq_workspace_bytes(
                rows, rq.N, rq.K, rq.x_bits, kernels::kRabitqDefaultSurv0Cap, kernels::kRabitqDefaultSurv1Cap,
                kernels::kRabitqDefaultSurv2Cap, rq.sub_R, rq.sub_lo);
            if (rabitq_ws_bytes_ < wsb) {
                rabitq_ws_ = DeviceBuffer<uint8_t>(wsb, "q35 rabitq_ws");
                rabitq_ws_bytes_ = wsb;
            }
            if ((int64_t)rabitq_umiss_dev_.size() < rows)
                rabitq_umiss_dev_ = DeviceBuffer<float>((size_t)rows, "q35 rabitq_umiss");
            kernels::rabitq_head_forward(src, rq, m_.lm_head().q8, rows, std::min(cand_n_valid_, rq.N), rq_k_thr_,
                                         rq_margin_, nullptr, nullptr, nullptr, nullptr, nullptr, cd, nan_ptr, nullptr,
                                         rabitq_ws_.get(), rabitq_ws_bytes_, stream_, rabitq_umiss_dev_.get(), nullptr,
                                         kernels::kRabitqDefaultSurv0Cap, kernels::kRabitqDefaultSurv1Cap,
                                         kernels::kRabitqDefaultSurv2Cap, rq_seed_clamp_k_);
            cand_host_.sl_u_miss.resize((size_t)rows);
            FAF_HIP_CHECK(hipMemcpyAsync(cand_host_.sl_u_miss.data(), rabitq_umiss_dev_.get(),
                                         (size_t)rows * sizeof(float), hipMemcpyDeviceToHost, stream_),
                          "q35 umiss d2h");
        } else {
            kernels::linear_qw(src, m_.lm_head(), logits_.get(), rows, act, Act::F32, stream_);
            if (bias_n_ > 0)
                kernels::logits_bias(logits_.get(), rows, D.vocab, bias_dev_.get(), bias_n_, stream_);
            const size_t cws = kernels::logits_topk_workspace_bytes(rows, cand_n_valid_);
            if (cand_ws_bytes_ < cws) {
                cand_ws_ = DeviceBuffer<uint8_t>(cws, "q35 cand_ws");
                cand_ws_bytes_ = cws;
            }
            kernels::logits_topk(logits_.get(), rows, D.vocab, cand_n_valid_, cd, nan_ptr, cand_ws_.get(),
                                 cand_ws_bytes_, stream_, mask_rows_ > 0 ? mask_dev_.get() : nullptr,
                                 mask_rows_ > 0 ? mask_words_ : 0);
            cand_host_.sl_u_miss.clear();
        }
        cand_host_.rows = rows;
        cand_host_.cand.resize((size_t)(rows * kernels::kLogitCands));
        cand_host_.nan.resize((size_t)rows);
        cand_host_.sl_cap = 0;
        FAF_HIP_CHECK(hipMemcpyAsync(cand_host_.cand.data(), cd,
                                     (size_t)(rows * kernels::kLogitCands) * sizeof(kernels::LogitCand),
                                     hipMemcpyDeviceToHost, stream_),
                      "q35 cand d2h");
        FAF_HIP_CHECK(hipMemcpyAsync(cand_host_.nan.data(), nan_ptr, (size_t)rows * sizeof(uint32_t),
                                     hipMemcpyDeviceToHost, stream_),
                      "q35 nan d2h");
        out_logits.clear();
        return;
    }

    out_logits.resize((size_t)(rows * D.vocab));
    const int64_t chunk = std::max<int64_t>(1, (int64_t)(logits_.size() / (size_t)D.vocab));
    const size_t e = act_bytes(act);
    for (int64_t off = 0; off < rows; off += chunk) {
        const int64_t n = std::min(chunk, rows - off);
        kernels::linear_qw(src + (size_t)(off * D.d) * e, m_.lm_head(), logits_.get(), n, act, Act::F32, stream_);
        FAF_HIP_CHECK(hipMemcpyAsync(out_logits.data() + (size_t)(off * D.vocab), logits_.get(),
                                     (size_t)(n * D.vocab) * sizeof(float), hipMemcpyDeviceToHost, stream_),
                      "q35 logits d2h");
    }
}

std::vector<std::vector<float>> Qwen35MoeSession::forward_last_residuals(const std::vector<int32_t> &ids) {
    std::vector<std::vector<float>> res;
    forward_seq_hidden(*seqs_[0], ids, 0, false, 0, /*emit_stage_probe=*/false, nullptr, 0, &res);
    return res;
}

std::vector<float> Qwen35MoeSession::forward(const std::vector<int32_t> &ids, int64_t n_logits) {
    try {
        std::vector<float> out;
        forward_seq_hidden(*seqs_[0], ids, n_logits, n_logits > 0, 0, /*emit_stage_probe=*/true);
        last_logits_rows_ = n_logits;
        if (n_logits > 0) {
            const uint8_t *src = last_logits_src_.get();
            run_lm_head(src, n_logits, want_cands_, out);
            if (probe_ && !out.empty()) {
                probe_("llm.logits_last", nullptr, 1, m_.dims().vocab, ProbeType::F32);
            }
        }
        clear_pending_cands();
        kernels::EmbeddingError emb_e{};
        uint32_t re[3]{}, ee[3]{}, ke[3]{};
        FAF_HIP_CHECK(hipMemcpyAsync(&emb_e, emb_err_.get(), sizeof(emb_e), hipMemcpyDeviceToHost, stream_), "emb_e");
        FAF_HIP_CHECK(hipMemcpyAsync(re, router_err_.get(), sizeof(re), hipMemcpyDeviceToHost, stream_), "re");
        FAF_HIP_CHECK(hipMemcpyAsync(ee, expert_err_.get(), sizeof(ee), hipMemcpyDeviceToHost, stream_), "ee");
        if (kv_format_ == KvFormat::Q8)
            FAF_HIP_CHECK(hipMemcpyAsync(ke, kv8_err_.get(), sizeof(ke), hipMemcpyDeviceToHost, stream_), "ke");
        FAF_HIP_CHECK(hipStreamSynchronize(stream_), "q35 forward sync");
        kernels::report_embedding_error(emb_e, m_.dims().vocab);
        kernels::report_router_error(re, "qwen35moe router");
        kernels::report_expert_error(ee, "qwen35moe experts");
        if (kv_format_ == KvFormat::Q8) kernels::report_kv8_error(ke, "qwen35moe kv8");
        return out;
    } catch (...) {
        broken_ = true;
        clear_pending_cands();
        throw;
    }
}

std::vector<float> Qwen35MoeSession::forward_verify(const std::vector<int32_t> &ids, int64_t n_logits) {
    auto &sq = *seqs_[0];
    FAF_CHECK(!sq.verify_pending, "Qwen35MoeSession::forward_verify: already pending");
    save(0, sq.verify_backup);
    sq.verify_pending = true;
    sq.verify_rows = (int64_t)ids.size();
    return forward(ids, n_logits);
}

void Qwen35MoeSession::keep_verify() { keep_verify(0, seqs_[0]->verify_rows, 0); }
void Qwen35MoeSession::drop_verify() { drop_verify(0); }

void Qwen35MoeSession::keep_verify(int seq, int64_t rows, int32_t carry) {
    auto &sq = *seqs_[(size_t)seq];
    FAF_CHECK(sq.verify_pending, "Qwen35MoeSession::keep_verify: none pending");
    if (rows == sq.verify_rows) {
        sq.verify_pending = false;
        sq.verify_rows = 0;
        sq.verify_carry = carry;
        sq.verify_backup.clear();
        return;
    }
    FAF_FAIL("Qwen35MoeSession::keep_verify: partial prefix replay not yet wired (MTP off)");
}

void Qwen35MoeSession::drop_verify(int seq) {
    auto &sq = *seqs_[(size_t)seq];
    FAF_CHECK(sq.verify_pending, "Qwen35MoeSession::drop_verify: none pending");
    restore(seq, sq.verify_backup);
    sq.verify_pending = false;
    sq.verify_rows = 0;
    sq.verify_carry = 0;
    sq.verify_backup.clear();
}

void Qwen35MoeSession::keep_verify_batch(const std::vector<KeepRun> &runs) {
    for (const auto &r : runs) {
        if (r.drop) drop_verify(r.seq);
        else keep_verify(r.seq, r.rows, r.carry);
    }
}

int64_t Qwen35MoeSession::verify_rows(int seq) const { return seqs_[(size_t)seq]->verify_rows; }

std::vector<float> Qwen35MoeSession::forward_batch(std::vector<BatchRun> &runs, const ImageInput * /*image*/) {
    try {
        int64_t total_T = 0;
        int64_t total_logits = 0;
        for (const auto &r : runs) {
            FAF_CHECK(r.seq >= 0 && r.seq < n_slots(), "Qwen35MoeSession::forward_batch: bad seq ", r.seq);
            total_T += (int64_t)r.ids.size();
        }
        if (runs.size() == 1 || total_T > max_tokens_) {
            for (const auto &r : runs) {
                forward_seq_hidden(*seqs_[(size_t)r.seq], r.ids, r.n_logits, r.n_logits > 0, total_logits, false);
                total_logits += r.n_logits;
            }
        } else {
            // True batched M=total_T forward: all stateless dense/MoE weights read ONCE across all runs!
            const Qwen35MoeDims &D = m_.dims();
            const Act act = m_.act();
            const size_t e = act_bytes(act);
            const bool wmma = (prefill_math_ == PrefillMath::WmmaBf16 && act == Act::BF16);
            const bool q8 = (kv_format_ == KvFormat::Q8);
            const bool sep = m_.shared_separate();
            const int64_t A = D.top_k + (sep ? 0 : 1);
            const int64_t Estack = D.experts + (sep ? 0 : 1);
            const int64_t W = D.hkv * D.hd;
            const int64_t page_stride = (int64_t)kv_pool_->page_bytes();
            const float attn_scale = 1.0f / std::sqrt((float)D.hd);

            std::vector<int32_t> flat_ids;
            flat_ids.reserve((size_t)total_T);
            std::vector<int64_t> offsets(runs.size()), pos0s(runs.size());
            int64_t cur_off = 0;
            for (size_t k = 0; k < runs.size(); ++k) {
                auto &sq = *seqs_[(size_t)runs[k].seq];
                offsets[k] = cur_off;
                pos0s[k] = sq.pos;
                ensure_seq_pages(sq, sq.pos + (int64_t)runs[k].ids.size());
                flat_ids.insert(flat_ids.end(), runs[k].ids.begin(), runs[k].ids.end());
                cur_off += (int64_t)runs[k].ids.size();
            }

            auto lin = [&](const void *in, const QWeightView &w, void *out, int64_t M, Act out_act) {
                if (wmma && M >= kWmmaMinTokens) {
                    if (x_packed_.get() && expand_ws_.get() && M >= 512)
                        kernels::linear_qw_wmma_packed(in, x_packed_.get(), w, out, M, act, out_act, stream_,
                                                       expand_ws_.get(), expand_ws_bytes_);
                    else
                        kernels::linear_qw_wmma(in, w, out, M, act, out_act, stream_);
                } else {
                    kernels::linear_qw(in, w, out, M, act, out_act, stream_);
                }
            };

            FAF_HIP_CHECK(hipMemcpyAsync(ids_.get(), flat_ids.data(), (size_t)total_T * sizeof(int32_t),
                                         hipMemcpyHostToDevice, stream_),
                          "q35 batch ids h2d");
            kernels::reset_embedding_error(emb_err_.get(), stream_);
            if (m_.is_embed_q8())
                kernels::embedding_lookup(ids_.get(), total_T, m_.embed_q8(), x_.get(), act, emb_err_.get(), stream_);
            else
                kernels::embedding_lookup(ids_.get(), total_T, m_.embed(), D.vocab, D.d, x_.get(), act, emb_err_.get(),
                                          stream_);

            for (int64_t i = 0; i < D.layers; ++i) {
                const Qwen35MoeModel::Layer &l = m_.layer(i);
                kernels::rmsnorm_zc(x_.get(), l.input_layernorm, u_.get(), total_T, D.d, D.eps, act, stream_);

                if (!l.is_attention) {
                    lin(u_.get(), l.in_proj, proj_.get(), total_T, act);
                    for (size_t k = 0; k < runs.size(); ++k) {
                        auto &sq = *seqs_[(size_t)runs[k].seq];
                        const int64_t Tk = (int64_t)runs[k].ids.size();
                        const int64_t off = offsets[k];
                        const bool fresh = (pos0s[k] == 0);
                        const uint8_t *p_in = proj_.get() + (size_t)(off * D.gstride) * e;
                        uint8_t *g_out = gnorm_.get() + (size_t)(off * D.gv * kHD) * e;
                        const kernels::GdnFrontShape gs{Tk, D.gk, kHD, D.gv, kHD, D.gstride, D.conv_c + D.gz,
                                                        D.conv_c + D.gz + D.gv};
                        const kernels::DeltaRuleShape ds{Tk, D.gk, D.gv, D.conv_c};
                        if (act == Act::BF16 && Tk <= 16 && (!wmma || Tk < kWmmaMinTokens)) {
                            kernels::gdn_decode_fused(p_in, gs, D.conv_c, l.conv_w, sq.conv_state[(size_t)i].get(),
                                                      sq.conv_spare[(size_t)i].get(), fresh, l.A_log, l.dt_bias,
                                                      sq.rec_state[(size_t)i].get(), sq.rec_spare[(size_t)i].get(),
                                                      fresh, l.gdn_norm, D.eps, g_out, act, stream_, m_.gate_act());
                            std::swap(sq.conv_state[(size_t)i], sq.conv_spare[(size_t)i]);
                            std::swap(sq.rec_state[(size_t)i], sq.rec_spare[(size_t)i]);
                        } else {
                            kernels::gdn_front(p_in, gs, l.conv_w, sq.conv_state[(size_t)i].get(),
                                               sq.conv_state[(size_t)i].get(), fresh, l.A_log, l.dt_bias, qkv_.get(),
                                               beta_.get(), g_.get(), act, stream_);
                            if (act == Act::BF16 && wmma && Tk >= kWmmaMinTokens) {
                                kernels::DeltaRuleNorm dn{p_in + (size_t)D.conv_c * e, D.gstride, l.gdn_norm, D.eps,
                                                          nullptr, 0, m_.gate_act()};
                                kernels::delta_rule(qkv_.get(), beta_.get(), g_.get(), ds,
                                                    sq.rec_state[(size_t)i].get(), sq.rec_state[(size_t)i].get(), fresh,
                                                    g_out, act, stream_, kernels::DeltaRulePath::ChunkedWmma,
                                                    precision_.gdn, dn);
                            } else {
                                kernels::delta_rule(qkv_.get(), beta_.get(), g_.get(), ds,
                                                    sq.rec_state[(size_t)i].get(), sq.rec_state[(size_t)i].get(), fresh,
                                                    core_.get(), act, stream_, kernels::DeltaRulePath::Auto,
                                                    precision_.gdn);
                                kernels::rmsnorm_gated(core_.get(), p_in + (size_t)D.conv_c * e, l.gdn_norm, g_out,
                                                       Tk * D.gv, kHD, D.eps, m_.gate_act(), act, stream_, D.gv,
                                                       D.gstride);
                            }
                        }
                    }
                    lin(gnorm_.get(), l.out_proj, y_.get(), total_T, act);
                } else {
                    const int ai = attn_idx_[(size_t)i];
                    lin(u_.get(), l.qkv, proj_.get(), total_T, act);
                    for (size_t k = 0; k < runs.size(); ++k) {
                        auto &sq = *seqs_[(size_t)runs[k].seq];
                        const int64_t Tk = (int64_t)runs[k].ids.size();
                        const int64_t off = offsets[k];
                        const int64_t pos0 = pos0s[k];
                        uint8_t *p_row = proj_.get() + (size_t)(off * D.astride) * e;
                        const uint8_t *k_in = p_row + (size_t)(D.hq * 2 * D.hd) * e;
                        const uint8_t *v_in = k_in + (size_t)W * e;
                        uint8_t *c_out = core_.get() + (size_t)(off * D.hq * D.hd) * e;
                        if (q8) {
                            uint8_t *k_new = kv_new_.get();
                            uint8_t *v_new = k_new + (size_t)W * e;
                            kernels::NormRopeJob jobs[3];
                            jobs[0] = {p_row, D.astride, 2 * D.hd, p_row, D.astride, 2 * D.hd, D.hq, D.hd, l.q_norm};
                            jobs[1] = {k_in, D.astride, D.hd, k_new, 2 * W, D.hd, D.hkv, D.hd, l.k_norm};
                            jobs[2] = {v_in, D.astride, D.hd, v_new, 2 * W, D.hd, D.hkv, D.hd, nullptr};
                            kernels::qk_norm_rope_jobs(jobs, 3, Tk, D.eps, D.rot, pos0, m_.inv_freq(), act, stream_,
                                                       m_.rope_scale());
                            const int tc = sq.tail_cur;
                            const int tn = 1 - tc;
                            const uint8_t *tail_in =
                                (pos0 % kernels::kKv8Group) ? sq.kv8_tail[tc][(size_t)i].get() : nullptr;
                            kernels::kv8_commit(k_new, v_new, 2 * W, Tk, pos0, tail_in, sq.kv8_tail[tn][(size_t)i].get(),
                                                kv_pool_->attn_kv_base(ai), kKvPageSize, W, act, kv8_err_.get(),
                                                stream_, sq.d_block_table.get(), page_stride);
                            const kernels::Kv8View kv{kv_pool_->attn_kv_base(ai),
                                                      kKvPageSize,
                                                      W,
                                                      tail_in,
                                                      k_new,
                                                      v_new,
                                                      2 * W,
                                                      pos0,
                                                      nullptr,
                                                      nullptr,
                                                      0,
                                                      sq.d_block_table.get(),
                                                      page_stride};
                            const kernels::AttentionShape as{Tk, pos0, D.hq, D.hkv, D.hd, D.astride, 2 * D.hd};
                            if (wmma && Tk >= kWmmaAttnMinTokens)
                                kernels::attention_wmma(p_row, p_row + (size_t)D.hd * e, kv, as, attn_scale, c_out,
                                                            attn_ws_.get(), attn_ws_bytes_, act, stream_,
                                                            precision_.attention);
                            else
                                kernels::attention(p_row, p_row + (size_t)D.hd * e, kv, as, attn_scale, c_out,
                                                       attn_ws_.get(), attn_ws_bytes_, act, stream_);
                        } else {
                            uint8_t *k_base = kv_pool_->attn_k_base(ai);
                            uint8_t *v_base = kv_pool_->attn_v_base(ai);
                            kernels::NormRopeJob jobs[3];
                            jobs[0] = {p_row, D.astride, 2 * D.hd, p_row, D.astride, 2 * D.hd, D.hq, D.hd, l.q_norm};
                            jobs[1] = {k_in, D.astride, D.hd, k_base, W, D.hd, D.hkv, D.hd, l.k_norm,
                                       sq.d_block_table.get(), page_stride, pos0};
                            jobs[2] = {v_in, D.astride, D.hd, v_base, W, D.hd, D.hkv, D.hd, nullptr,
                                       sq.d_block_table.get(), page_stride, pos0};
                            kernels::qk_norm_rope_jobs(jobs, 3, Tk, D.eps, D.rot, pos0, m_.inv_freq(), act, stream_,
                                                       m_.rope_scale());
                            const kernels::AttentionShape as{Tk, pos0, D.hq, D.hkv, D.hd, D.astride, 2 * D.hd};
                            if (wmma && Tk >= kWmmaAttnMinTokens)
                                kernels::attention_wmma(p_row, p_row + (size_t)D.hd * e, k_base, v_base, kKvPageSize,
                                                        as, attn_scale, c_out, attn_ws_.get(), attn_ws_bytes_, act,
                                                        stream_, precision_.attention, sq.d_block_table.get(),
                                                        page_stride);
                            else
                                kernels::attention(p_row, p_row + (size_t)D.hd * e, k_base, v_base, kKvPageSize, as,
                                                   attn_scale, c_out, attn_ws_.get(), attn_ws_bytes_, act, stream_,
                                                   sq.d_block_table.get(), page_stride);
                        }
                    }
                    lin(core_.get(), l.o_proj, y_.get(), total_T, act);
                }

                project_ablit(y_.get(), total_T, i, ablit_active() ? ablit_->attn_w[(size_t)i] : 0.0f);
                kernels::residual_add(x_.get(), y_.get(), total_T * D.d, act, stream_);
                kernels::rmsnorm_zc(x_.get(), l.post_attention_layernorm, u_.get(), total_T, D.d, D.eps, act, stream_);
                if (wmma && total_T >= kWmmaMinTokens)
                    kernels::linear_bf16w_wmma(u_.get(), l.router, router_logits_.get(), total_T, D.experts + 1, D.d,
                                               act, Act::F32, stream_);
                else
                    kernels::linear_bf16w(u_.get(), l.router, router_logits_.get(), total_T, D.experts + 1, D.d, act,
                                          Act::F32, stream_);
                kernels::moe_router(router_logits_.get(), D.experts + 1, total_T, D.experts, D.top_k,
                                    sep ? nullptr : router_logits_.get() + D.experts, D.experts + 1,
                                    (int32_t)D.experts, route_ids_.get(), route_coef_.get(), Act::F32,
                                    router_err_.get(), stream_);
                if (wmma && total_T >= kGroupedMinTokens) {
                    kernels::moe_group_routes(route_ids_.get(), total_T, A, Estack, moe_ws_.get(), moe_ws_bytes_,
                                              expert_err_.get(), stream_);
                    kernels::linear_qw_experts_gather_grouped(u_.get(), l.gate_up, Estack, moe_ws_.get(), moe_ws_bytes_,
                                                              total_T, A, gu_.get(), act, kernels::MoeMath::WmmaBf16,
                                                              stream_);
                    kernels::swiglu(gu_.get(), hh_.get(), total_T * A, D.inter, act, stream_);
                    kernels::linear_qw_experts_combine_grouped(hh_.get(), l.down, Estack, route_ids_.get(),
                                                               route_coef_.get(), moe_ws_.get(), moe_ws_bytes_,
                                                               group_partial_.get(), total_T, A, y_.get(), act,
                                                               kernels::MoeMath::WmmaBf16, stream_);
                } else {
                    kernels::linear_qw_experts_gather_swiglu(u_.get(), l.gate_up, Estack, route_ids_.get(), total_T, A,
                                                             hh_.get(), act, expert_err_.get(), stream_);
                    kernels::linear_qw_experts_combine(hh_.get(), l.down, Estack, route_ids_.get(), route_coef_.get(),
                                                       total_T, A, y_.get(), act, expert_err_.get(), stream_);
                }
                if (sep) {
                    lin(u_.get(), l.shared_gate_up, gu_.get(), total_T, act);
                    kernels::swiglu(gu_.get(), sh_hh_.get(), total_T, D.inter, act, stream_);
                    lin(sh_hh_.get(), l.shared_down, sh_y_.get(), total_T, act);
                    kernels::moe_shared_add(y_.get(), sh_y_.get(), router_logits_.get() + D.experts, D.experts + 1,
                                            total_T, D.d, (uint32_t)D.experts, act, router_err_.get(), stream_);
                }
                project_ablit(y_.get(), total_T, i, ablit_active() ? ablit_->mlp_w[(size_t)i] : 0.0f);
                kernels::residual_add(x_.get(), y_.get(), total_T * D.d, act, stream_);
            }

            kernels::rmsnorm_zc(x_.get(), m_.final_norm(), u_.get(), total_T, D.d, D.eps, act, stream_);
            for (size_t k = 0; k < runs.size(); ++k) {
                auto &sq = *seqs_[(size_t)runs[k].seq];
                const int64_t Tk = (int64_t)runs[k].ids.size();
                if (runs[k].n_logits > 0) {
                    const uint8_t *src = u_.get() + (size_t)((offsets[k] + Tk - runs[k].n_logits) * D.d) * e;
                    uint8_t *dst = last_logits_src_.get() + (size_t)(total_logits * D.d) * e;
                    FAF_HIP_CHECK(hipMemcpyAsync(dst, src, (size_t)(runs[k].n_logits * D.d) * e,
                                                 hipMemcpyDeviceToDevice, stream_),
                                  "q35 batch logits src copy");
                    total_logits += runs[k].n_logits;
                }
                sq.pos += Tk;
                if (q8) sq.tail_cur = 1 - sq.tail_cur;
            }
        }
        last_logits_rows_ = total_logits;
        std::vector<float> out;
        if (total_logits > 0) run_lm_head(last_logits_src_.get(), total_logits, want_cands_, out);
        clear_pending_cands();
        kernels::EmbeddingError emb_e{};
        uint32_t re[3]{}, ee[3]{}, ke[3]{};
        FAF_HIP_CHECK(hipMemcpyAsync(&emb_e, emb_err_.get(), sizeof(emb_e), hipMemcpyDeviceToHost, stream_), "emb_e");
        FAF_HIP_CHECK(hipMemcpyAsync(re, router_err_.get(), sizeof(re), hipMemcpyDeviceToHost, stream_), "re");
        FAF_HIP_CHECK(hipMemcpyAsync(ee, expert_err_.get(), sizeof(ee), hipMemcpyDeviceToHost, stream_), "ee");
        if (kv_format_ == KvFormat::Q8)
            FAF_HIP_CHECK(hipMemcpyAsync(ke, kv8_err_.get(), sizeof(ke), hipMemcpyDeviceToHost, stream_), "ke");
        FAF_HIP_CHECK(hipStreamSynchronize(stream_), "q35 batch sync");
        kernels::report_embedding_error(emb_e, m_.dims().vocab);
        kernels::report_router_error(re, "qwen35moe router");
        kernels::report_expert_error(ee, "qwen35moe experts");
        if (kv_format_ == KvFormat::Q8) kernels::report_kv8_error(ke, "qwen35moe kv8");
        return out;
    } catch (...) {
        broken_ = true;
        clear_pending_cands();
        throw;
    }
}

std::vector<float> Qwen35MoeSession::forward_batch_verify(std::vector<BatchRun> &runs) {
    for (const auto &r : runs) {
        auto &sq = *seqs_[(size_t)r.seq];
        save(r.seq, sq.verify_backup);
        sq.verify_pending = true;
        sq.verify_rows = (int64_t)r.ids.size();
    }
    return forward_batch(runs, nullptr);
}

std::vector<float> Qwen35MoeSession::forward_mtp(int32_t, int64_t) {
    FAF_FAIL("Qwen35MoeSession: MTP not supported");
}
Qwen35MoeSession::MtpTop2 Qwen35MoeSession::forward_mtp_top2(int32_t, int64_t, float) {
    FAF_FAIL("Qwen35MoeSession: MTP not supported");
}
std::vector<Qwen35MoeSession::MtpTop2> Qwen35MoeSession::forward_mtp_top2_batch(const std::vector<MtpDraftRun> &) {
    FAF_FAIL("Qwen35MoeSession: MTP not supported");
}
std::vector<Qwen35MoeSession::MtpCands> Qwen35MoeSession::forward_mtp_cands_batch(const std::vector<MtpDraftRun> &) {
    FAF_FAIL("Qwen35MoeSession: MTP not supported");
}

std::vector<float> Qwen35MoeSession::last_full_logits() { return last_full_logits_slice(0, last_logits_rows_); }

std::vector<float> Qwen35MoeSession::last_full_logits_slice(int64_t at, int64_t rows) {
    FAF_CHECK(at >= 0 && rows >= 1 && at + rows <= last_logits_rows_, "Qwen35MoeSession::last_full_logits_slice");
    std::vector<float> out;
    const size_t e = act_bytes(m_.act());
    run_lm_head(last_logits_src_.get() + (size_t)(at * m_.dims().d) * e, rows, false, out);
    FAF_HIP_CHECK(hipStreamSynchronize(stream_), "q35 full_logits sync");
    return out;
}

std::vector<float> Qwen35MoeSession::last_full_logits_indices(const std::vector<int64_t> &indices) {
    std::vector<float> out;
    out.reserve((size_t)indices.size() * (size_t)m_.dims().vocab);
    for (int64_t idx : indices) {
        auto row = last_full_logits_slice(idx, 1);
        out.insert(out.end(), row.begin(), row.end());
    }
    return out;
}

std::vector<uint16_t> Qwen35MoeSession::capture_calibration_hidden_states(const std::vector<int32_t> &ids, int) {
    FAF_CHECK(m_.act() == Act::BF16, "capture_calibration_hidden_states: BF16 required");
    const int64_t d = m_.dims().d;
    const int64_t n = (int64_t)ids.size();
    std::vector<uint16_t> out((size_t)(n * d));
    for (int64_t off = 0; off < n; off += max_tokens_) {
        const int64_t take = std::min(max_tokens_, n - off);
        std::vector<int32_t> slice(ids.begin() + (ptrdiff_t)off, ids.begin() + (ptrdiff_t)(off + take));
        forward_seq_hidden(*seqs_[0], slice, take, true, 0, false);
        FAF_HIP_CHECK(hipMemcpyAsync(out.data() + (size_t)(off * d), last_logits_src_.get(),
                                     (size_t)(take * d) * 2, hipMemcpyDeviceToHost, stream_),
                      "q35 cal hidden d2h");
        FAF_HIP_CHECK(hipStreamSynchronize(stream_), "q35 cal sync");
    }
    reset(0);
    return out;
}

void Qwen35MoeSession::forward_embeds_hidden(int seq, const uint16_t *embeds_bf16, int64_t T,
                                             uint16_t *out_hidden_bf16, bool last_only) {
    FAF_CHECK(seq >= 0 && seq < n_slots(), "Qwen35MoeSession::forward_embeds_hidden: bad seq ", seq);
    FAF_CHECK(embeds_bf16 != nullptr && out_hidden_bf16 != nullptr && T >= 1, "bad args");
    const int64_t d = m_.dims().d;
    std::vector<int32_t> empty_ids;
    for (int64_t off = 0; off < T; off += max_tokens_) {
        const int64_t take = std::min(max_tokens_, T - off);
        const bool is_last_chunk = (off + take >= T);
        const int64_t n_log = last_only ? (is_last_chunk ? 1 : 0) : take;
        forward_seq_hidden(*seqs_[(size_t)seq], empty_ids, n_log, n_log > 0, 0, false,
                           embeds_bf16 + (size_t)(off * d), take);
        if (n_log > 0) {
            uint16_t *dst = last_only ? out_hidden_bf16 : (out_hidden_bf16 + (size_t)(off * d));
            FAF_HIP_CHECK(hipMemcpyAsync(dst, last_logits_src_.get(), (size_t)(n_log * d) * 2,
                                         hipMemcpyDeviceToHost, stream_),
                          "q35 ext_hidden d2h");
        }
    }
    FAF_HIP_CHECK(hipStreamSynchronize(stream_), "q35 ext_hidden sync");
}

// ---------------------------------------------------------------- Snapshots & serialization

Qwen35MoeSnapshot Qwen35MoeSession::make_snapshot(int64_t capacity) const {
    Qwen35MoeSnapshot s;
    s.capacity_ = capacity;
    s.pos_ = 0;
    const size_t L = (size_t)m_.dims().layers;
    s.kv_k_.resize(L);
    s.kv_v_.resize(L);
    s.kv8_data_.resize(L);
    s.kv8_tail_.resize(L);
    s.conv_.resize(L);
    s.rec_.resize(L);
    return s;
}

void Qwen35MoeSession::save(int seq, Qwen35MoeSnapshot &s) const {
    const auto &sq = *seqs_[(size_t)seq];
    const Qwen35MoeDims &D = m_.dims();
    const size_t e = act_bytes(m_.act());
    const int64_t W = D.hkv * D.hd;
    const bool q8 = (kv_format_ == KvFormat::Q8);
    const size_t L = (size_t)D.layers;
    if (s.kv8_data_.size() < L) {
        s.kv_k_.resize(L);
        s.kv_v_.resize(L);
        s.kv8_data_.resize(L);
        s.kv8_tail_.resize(L);
        s.conv_.resize(L);
        s.rec_.resize(L);
    }
    s.pos_ = sq.pos;
    FAF_HIP_CHECK(hipStreamSynchronize(stream_), "q35 save pre-sync");
    for (size_t l = 0; l < (size_t)D.layers; ++l) {
        if (D.is_attention[l]) {
            const int ai = attn_idx_[l];
            if (q8) {
                const int64_t n_grp = (sq.pos / kernels::kKv8Group) * kernels::kKv8Group;
                const size_t kb = n_grp > 0 ? kernels::kv8_bytes(n_grp, W) : 0;
                s.kv8_data_[l].resize(kb);
                uint8_t *cur = s.kv8_data_[l].data();
                if (sq.pos > 0) kv_pool_->copy_kv8(sq.block_table, ai, cur, sq.pos, 0, W, true, sq.copy_stream);
                const size_t tb = sq.kv8_tail[sq.tail_cur][l].size();
                s.kv8_tail_[l].resize(tb);
                FAF_HIP_CHECK(hipMemcpyAsync(s.kv8_tail_[l].data(), sq.kv8_tail[sq.tail_cur][l].get(), tb,
                                             hipMemcpyDeviceToHost, sq.copy_stream),
                              "q35 save tail");
            } else {
                const size_t row = (size_t)W * e;
                s.kv_k_[l].resize((size_t)sq.pos * row);
                s.kv_v_[l].resize((size_t)sq.pos * row);
                uint8_t *ck = s.kv_k_[l].data(), *cv = s.kv_v_[l].data();
                if (sq.pos > 0) {
                    kv_pool_->copy_plain_kv(sq.block_table, kv_pool_->attn_k_base(ai), ck, sq.pos, 0, row, true,
                                            sq.copy_stream, "q35 save K");
                    kv_pool_->copy_plain_kv(sq.block_table, kv_pool_->attn_v_base(ai), cv, sq.pos, 0, row, true,
                                            sq.copy_stream, "q35 save V");
                }
            }
        } else {
            s.conv_[l].resize(sq.conv_state[l].size());
            s.rec_[l].resize(sq.rec_state[l].size());
            FAF_HIP_CHECK(hipMemcpyAsync(s.conv_[l].data(), sq.conv_state[l].get(), s.conv_[l].size(),
                                         hipMemcpyDeviceToHost, sq.copy_stream),
                          "q35 save conv");
            FAF_HIP_CHECK(hipMemcpyAsync(s.rec_[l].data(), sq.rec_state[l].get(), s.rec_[l].size() * sizeof(float),
                                         hipMemcpyDeviceToHost, sq.copy_stream),
                          "q35 save rec");
        }
    }
    FAF_HIP_CHECK(hipStreamSynchronize(sq.copy_stream), "q35 save sync");
}

bool Qwen35MoeSession::can_restore(int seq, const Qwen35MoeSnapshot &s) const {
    return seq >= 0 && seq < n_slots() && s.pos_ >= 0 && s.pos_ <= seqs_[(size_t)seq]->capacity;
}

void Qwen35MoeSession::restore(int seq, const Qwen35MoeSnapshot &s) {
    auto &sq = *seqs_[(size_t)seq];
    const Qwen35MoeDims &D = m_.dims();
    const size_t e = act_bytes(m_.act());
    const int64_t W = D.hkv * D.hd;
    const bool q8 = (kv_format_ == KvFormat::Q8);
    if (s.pos_ < sq.pos) kv_pool_->truncate_pages(sq.block_table, s.pos_);
    ensure_seq_pages(sq, s.pos_);
    for (size_t l = 0; l < (size_t)D.layers; ++l) {
        if (D.is_attention[l]) {
            const int ai = attn_idx_[l];
            if (q8) {
                uint8_t *cur = const_cast<uint8_t *>(s.kv8_data_[l].data());
                if (s.pos_ > 0) kv_pool_->copy_kv8(sq.block_table, ai, cur, s.pos_, 0, W, false, stream_);
                if (!s.kv8_tail_[l].empty())
                    FAF_HIP_CHECK(hipMemcpyAsync(sq.kv8_tail[sq.tail_cur][l].get(), s.kv8_tail_[l].data(),
                                                 s.kv8_tail_[l].size(), hipMemcpyHostToDevice, stream_),
                                  "q35 restore tail");
            } else {
                const size_t row = (size_t)W * e;
                uint8_t *ck = const_cast<uint8_t *>(s.kv_k_[l].data());
                uint8_t *cv = const_cast<uint8_t *>(s.kv_v_[l].data());
                if (s.pos_ > 0) {
                    kv_pool_->copy_plain_kv(sq.block_table, kv_pool_->attn_k_base(ai), ck, s.pos_, 0, row, false,
                                            stream_, "q35 restore K");
                    kv_pool_->copy_plain_kv(sq.block_table, kv_pool_->attn_v_base(ai), cv, s.pos_, 0, row, false,
                                            stream_, "q35 restore V");
                }
            }
        } else {
            FAF_HIP_CHECK(hipMemcpyAsync(sq.conv_state[l].get(), s.conv_[l].data(), s.conv_[l].size(),
                                         hipMemcpyHostToDevice, stream_),
                          "q35 restore conv");
            FAF_HIP_CHECK(hipMemcpyAsync(sq.rec_state[l].get(), s.rec_[l].data(), s.rec_[l].size() * sizeof(float),
                                         hipMemcpyHostToDevice, stream_),
                          "q35 restore rec");
        }
    }
    sq.pos = s.pos_;
    FAF_HIP_CHECK(hipStreamSynchronize(stream_), "q35 restore sync");
}

size_t Qwen35MoeSession::state_bytes(int64_t n, int64_t from) const {
    const Qwen35MoeDims &D = m_.dims();
    const size_t e = act_bytes(m_.act());
    const int64_t W = D.hkv * D.hd;
    const int64_t span = std::max<int64_t>(0, n - from);
    size_t total = 24;  // header: magic, version, pos, from, kv_q8
    for (int64_t l = 0; l < D.layers; ++l) {
        if (D.is_attention[(size_t)l]) {
            if (kv_format_ == KvFormat::Q8) {
                const int64_t n_grp = (n / kernels::kKv8Group - from / kernels::kKv8Group) * kernels::kKv8Group;
                total += (n_grp > 0 ? kernels::kv8_bytes(n_grp, W) : 0) + kernels::kv8_tail_bytes(W, m_.act());
            } else {
                total += (size_t)(2 * span * W) * e;
            }
        } else {
            total += (size_t)((kernels::kGdnConvWidth - 1) * D.conv_c) * e;
            total += (size_t)(D.gv * kHD * kHD) * sizeof(float);
        }
    }
    return total;
}

void Qwen35MoeSession::export_state(int seq, const Qwen35MoeSnapshot &s, void *dst, size_t dst_bytes,
                                    int64_t from) const {
    const int64_t n = s.pos_;
    FAF_CHECK(from >= 0 && from < n, "Qwen35MoeSession::export_state: invalid from=", from, " n=", n);
    const size_t need = state_bytes(n, from);
    FAF_CHECK(dst_bytes >= need, "Qwen35MoeSession::export_state: buffer too small");
    const auto &sq = *seqs_[(size_t)seq];
    uint8_t *p = static_cast<uint8_t *>(dst);
    const uint32_t hdr[2] = {kSnapMagic, kv_format_ == KvFormat::Q8 ? 1u : 0u};
    const int64_t pos_from[2] = {n, from};
    std::memcpy(p, hdr, 8); p += 8;
    std::memcpy(p, pos_from, 16); p += 16;
    const Qwen35MoeDims &D = m_.dims();
    const size_t e = act_bytes(m_.act());
    const int64_t W = D.hkv * D.hd;
    const size_t row = (size_t)W * e;
    for (size_t l = 0; l < (size_t)D.layers; ++l) {
        if (D.is_attention[l]) {
            const int ai = attn_idx_[l];
            if (kv_format_ == KvFormat::Q8) {
                kv_pool_->copy_kv8(sq.block_table, ai, p, n, from, W, true, sq.copy_stream);
                std::memcpy(p, s.kv8_tail_[l].data(), s.kv8_tail_[l].size());
                p += s.kv8_tail_[l].size();
            } else {
                kv_pool_->copy_plain_kv(sq.block_table, kv_pool_->attn_k_base(ai), p, n, from, row, true,
                                        sq.copy_stream, "q35 export K");
                kv_pool_->copy_plain_kv(sq.block_table, kv_pool_->attn_v_base(ai), p, n, from, row, true,
                                        sq.copy_stream, "q35 export V");
            }
        } else {
            std::memcpy(p, s.conv_[l].data(), s.conv_[l].size()); p += s.conv_[l].size();
            std::memcpy(p, s.rec_[l].data(), s.rec_[l].size() * sizeof(float)); p += s.rec_[l].size() * sizeof(float);
        }
    }
    FAF_HIP_CHECK(hipStreamSynchronize(sq.copy_stream), "q35 export sync");
}

void Qwen35MoeSession::import_state(int seq, const void *src, size_t src_bytes, int64_t n, int64_t from) {
    FAF_CHECK(from >= 0 && from < n && src_bytes >= state_bytes(n, from), "Qwen35MoeSession::import_state: bad size");
    auto &sq = *seqs_[(size_t)seq];
    const uint8_t *p = static_cast<const uint8_t *>(src);
    uint32_t hdr[2];
    int64_t pos_from[2];
    std::memcpy(hdr, p, 8); p += 8;
    std::memcpy(pos_from, p, 16); p += 16;
    FAF_CHECK(hdr[0] == kSnapMagic && pos_from[0] == n && pos_from[1] == from, "Qwen35MoeSession::import_state: bad header");
    if (from == 0 && n < sq.pos) kv_pool_->truncate_pages(sq.block_table, n);
    ensure_seq_pages(sq, n);
    const Qwen35MoeDims &D = m_.dims();
    const size_t e = act_bytes(m_.act());
    const int64_t W = D.hkv * D.hd;
    const size_t row = (size_t)W * e;
    for (size_t l = 0; l < (size_t)D.layers; ++l) {
        if (D.is_attention[l]) {
            const int ai = attn_idx_[l];
            if (kv_format_ == KvFormat::Q8) {
                uint8_t *cur = const_cast<uint8_t *>(p);
                kv_pool_->copy_kv8(sq.block_table, ai, cur, n, from, W, false, stream_);
                p = cur;
                const size_t tb = kernels::kv8_tail_bytes(W, m_.act());
                FAF_HIP_CHECK(hipMemcpyAsync(sq.kv8_tail[sq.tail_cur][l].get(), p, tb, hipMemcpyHostToDevice, stream_),
                              "q35 import tail");
                p += tb;
            } else {
                uint8_t *cur = const_cast<uint8_t *>(p);
                kv_pool_->copy_plain_kv(sq.block_table, kv_pool_->attn_k_base(ai), cur, n, from, row, false, stream_,
                                        "q35 import K");
                kv_pool_->copy_plain_kv(sq.block_table, kv_pool_->attn_v_base(ai), cur, n, from, row, false, stream_,
                                        "q35 import V");
                p = cur;
            }
        } else {
            const size_t cb = (size_t)((kernels::kGdnConvWidth - 1) * D.conv_c) * e;
            const size_t rb = (size_t)(D.gv * kHD * kHD) * sizeof(float);
            FAF_HIP_CHECK(hipMemcpyAsync(sq.conv_state[l].get(), p, cb, hipMemcpyHostToDevice, stream_), "q35 import conv");
            p += cb;
            FAF_HIP_CHECK(hipMemcpyAsync(sq.rec_state[l].get(), p, rb, hipMemcpyHostToDevice, stream_), "q35 import rec");
            p += rb;
        }
    }
    sq.pos = n;
    FAF_HIP_CHECK(hipStreamSynchronize(stream_), "q35 import sync");
}

void Qwen35MoeSession::project_ablit(void *y, int64_t rows, int64_t layer, float w) {
    if (!ablit_active() || w == 0.0f || rows <= 0) return;
    const Qwen35MoeDims &D = m_.dims();
    const float *r_ptr = ablit_->r.get() + (ablit_->per_layer ? layer * D.d : 0);
    kernels::ablit_project(y, r_ptr, w, rows, D.d, m_.act(), stream_, ablit_->positive_only);
}

void Qwen35MoeSession::set_ablit(const AblitSpec &spec) {
    const Qwen35MoeDims &D = m_.dims();
    FAF_CHECK(spec.rank == 1, "Qwen35MoeSession::set_ablit: only rank-1 direction is supported (got rank=", spec.rank, ")");
    FAF_CHECK(spec.hidden == D.d, "Qwen35MoeSession::set_ablit: spec hidden ", spec.hidden, " != model hidden ", D.d);
    const int64_t expected_r = (spec.per_layer ? D.layers : 1) * D.d;
    FAF_CHECK((int64_t)spec.r.size() == expected_r, "Qwen35MoeSession::set_ablit: direction length ", spec.r.size(),
              " != expected ", expected_r);
    FAF_CHECK((int64_t)spec.attn_w.size() == D.layers && (int64_t)spec.mlp_w.size() == D.layers,
              "Qwen35MoeSession::set_ablit: spec layer weights (", spec.attn_w.size(), "/", spec.mlp_w.size(),
              ") must equal model layers (", D.layers, ")");
    AblitState st;
    st.per_layer = spec.per_layer;
    st.positive_only = spec.positive_only;
    st.attn_w = spec.attn_w;
    st.mlp_w = spec.mlp_w;
    st.r = DeviceBuffer<float>((size_t)expected_r, "q35 ablit direction");
    FAF_HIP_CHECK(hipMemcpy(st.r.get(), spec.r.data(), (size_t)expected_r * sizeof(float), hipMemcpyHostToDevice),
                  "Qwen35MoeSession::set_ablit: upload direction");
    ablit_ = std::move(st);
    ablit_enabled_ = true;
}

void Qwen35MoeSession::clear_ablit() {
    ablit_.reset();
    ablit_enabled_ = false;
}

void Qwen35MoeSession::set_ablit_enabled(bool enabled) { ablit_enabled_ = enabled && ablit_.has_value(); }
}  // namespace faf
