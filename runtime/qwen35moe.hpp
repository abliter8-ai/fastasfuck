#pragma once

// Qwen3.5-MoE / MiniCPM-o-5_5 (1-stream qwen3_5_moe_text) text model on the GPU:
// plain 1-stream residual, N decoder layers (3:1 GDN linear attention + dense GQA full attention with
// sigmoid output gate, no QSA indexer, no hyper-connections, no PLE, no MTP), MoE MLP (top-8 of 256 +
// sigmoid-gated shared expert), final zero-centered RMSNorm, untied LM head (with Split-RaBitQ support).
//
// Qwen3_5MoeRMSNorm (input_layernorm, post_attention_layernorm, q_norm, k_norm, model.norm) uses
// zero-centered (1 + w) * rmsnorm(x); Qwen3_5MoeRMSNormGated (linear_attn.norm) uses one-centered
// w * rmsnorm(x) * silu(z) (GateAct::SiLU, configurable via metadata gdn_gate_act).

#include "kernels/attention_gqa.hpp"
#include "kernels/embedding.hpp"
#include "kernels/gdn.hpp"
#include "kernels/logits_bias.hpp"
#include "kernels/logits_lora.hpp"
#include "kernels/logits_topk.hpp"
#include "kernels/mtp_pick.hpp"
#include "kernels/norm.hpp"
#include "kernels/rabitq_head.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/faf_loader.hpp"
#include "runtime/kv_page_pool.hpp"
#include "runtime/lm_head_lora.hpp"
#include "runtime/lora_device.hpp"
#include "runtime/ngram_rows.hpp"
#include "runtime/qweight.hpp"
#include "runtime/qwen4exp.hpp"
#include "runtime/vision_tower.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace faf {

using runtime::KvPagePool;
using runtime::KvPoolSpec;
using runtime::kKvPageMask;
using runtime::kKvPageShift;
using runtime::kKvPageSize;

struct Qwen35MoeDims {
    int64_t d = 2048, vocab = 248168, layers = 0;
    std::vector<bool> is_attention;
    int64_t gk = 16, gv = 32, conv_c = 8192, gz = 4096, gstride = 12352;
    int64_t hq = 16, hkv = 2, hd = 256, rot = 64, astride = 9216;
    int64_t experts = 256, inter = 512, top_k = 8;
    float eps = 1e-6f, rope_theta = 1e7f;
    int64_t trained_positions = 262144;
    float yarn_factor = 1.0f, rope_scale = 1.0f;
    int64_t max_positions() const { return (int64_t)((double)trained_positions * (double)yarn_factor); }
    int64_t n_blocks = 0;
};

class Qwen35MoeModel {
public:
    using Act = kernels::Act;
    using Head2S = Qwen4ExpModel::Head2S;

    struct Layer {
        bool is_attention = false;
        const float *input_layernorm = nullptr;
        const float *post_attention_layernorm = nullptr;
        // GDN
        QWeightView in_proj, out_proj;
        const float *A_log = nullptr, *dt_bias = nullptr, *conv_w = nullptr, *gdn_norm = nullptr;
        // Full attention (dense GQA, no QSA indexer)
        QWeightView qkv, o_proj;
        const float *q_norm = nullptr, *k_norm = nullptr;
        // MoE
        QWeightView gate_up, down, shared_gate_up, shared_down;
        const uint16_t *router = nullptr;
    };

    // Matches run_with_arch<ModelT, ...> signature in tools/faf-server.cpp.
    Qwen35MoeModel(const std::string &weights, const std::string &ngram = "", Act act = Act::BF16,
                   bool allow_truncated = false, int64_t ngram_cache_rows = 0, float yarn_factor = 1.0f,
                   const std::string &vision = "", bool ngram_in_ram = false);

    const Qwen35MoeDims &dims() const { return dims_; }
    Act act() const { return act_; }
    bool shared_separate() const { return shared_separate_; }
    kernels::GateAct gate_act() const { return gate_act_; }
    const FafDevice &weights() const { return *w_; }
    bool is_embed_q8() const { return embed_q8_.q != nullptr; }
    const uint16_t *embed() const { return embed_; }
    const Q8DeviceView &embed_q8() const { return embed_q8_; }
    const float *final_norm() const { return final_norm_; }
    const QWeightView &lm_head() const { return lm_head_; }
    const float *inv_freq() const { return inv_freq_.get(); }
    float rope_scale() const { return dims_.rope_scale; }
    const Layer &layer(int64_t i) const;

    // Split-RaBitQ shortlist head
    void make_lm_head_rabitq(const kernels::RabitqHeadConfig &cfg, int threads = 16);
    bool has_lm_head_rabitq() const { return lm_head_rabitq_.N > 0; }
    const kernels::RabitqHead &lm_head_rabitq() const { return lm_head_rabitq_; }

    // Optional features not present on qwen35moe Phase 1 (kept compatible with QwenSessionBackend)
    bool has_mtp() const { return false; }
    bool has_draft_head_2s() const { return false; }
    const QWeightView &draft_head() const { return empty_qw_; }
    const Head2S &draft_head_2s() const { return empty_head2s_; }
    size_t draft_head_2s_bytes() const { return 0; }
    size_t draft_head_bytes() const { return 0; }
    size_t lora_bytes() const { return 0; }
    const std::vector<int32_t> &compact_to_vocab() const { return empty_map_; }
    void make_draft_head(const std::vector<int32_t> &) {}
    void make_draft_head_2s(const std::vector<uint16_t> &, int64_t, const std::vector<int32_t> &, int32_t, int32_t,
                            int) {}
    bool has_ngram_rows() const { return false; }
    const NgramRowSource &ngram_rows() const;
    bool has_vision() const { return false; }
    const VisionTower &vision() const;
    bool has_lora() const { return false; }
    bool has_hidden_lora() const { return false; }
    bool has_lm_head_lora() const { return false; }
    uint64_t lora_fingerprint() const { return 0; }
    const LoraDevice &lora() const { return empty_lora_; }
    const LmHeadLoraDevice &lm_head_lora() const { return empty_lm_lora_; }
    void set_lora(const LoraAdapter &) {}

private:
    std::unique_ptr<FafDevice> w_;
    Qwen35MoeDims dims_;
    Act act_ = Act::BF16;
    bool shared_separate_ = false;
    kernels::GateAct gate_act_ = kernels::GateAct::SiLU;
    const uint16_t *embed_ = nullptr;
    Q8DeviceView embed_q8_;
    const float *final_norm_ = nullptr;
    QWeightView lm_head_;
    QWeightView empty_qw_;
    Head2S empty_head2s_;
    std::vector<int32_t> empty_map_;
    kernels::RabitqHead lm_head_rabitq_;
    LoraDevice empty_lora_;
    LmHeadLoraDevice empty_lm_lora_;
    DeviceBuffer<float> inv_freq_;
    std::vector<Layer> layers_;
};

class Qwen35MoeSession;

class Qwen35MoeSnapshot {
public:
    Qwen35MoeSnapshot() = default;
    int64_t pos() const { return pos_; }
    int64_t capacity() const { return capacity_; }
    bool empty() const { return pos_ == 0; }
    void clear() { pos_ = 0; }

private:
    int64_t capacity_ = 0;
    int64_t pos_ = 0;
    std::vector<std::vector<uint8_t>> kv_k_;     // [layer] flat [pos, W] bytes (Act format)
    std::vector<std::vector<uint8_t>> kv_v_;     // [layer] flat [pos, W] bytes (Act format)
    std::vector<std::vector<uint8_t>> kv8_data_; // [layer] flat kv8 bytes (Q8 format)
    std::vector<std::vector<uint8_t>> kv8_tail_; // [layer]
    std::vector<std::vector<uint8_t>> conv_;     // [layer]
    std::vector<std::vector<float>> rec_;        // [layer]
    friend class Qwen35MoeSession;
};

struct Qwen35MoeSeqState {
    int64_t capacity = 0;
    int64_t pos = 0;
    std::vector<int32_t> block_table;
    DeviceBuffer<int32_t> d_block_table;
    size_t synced_pages = 0;
    int64_t ensured_rows = 0;
    int tail_cur = 0;
    std::vector<DeviceBuffer<uint8_t>> kv8_tail[2];
    std::vector<DeviceBuffer<uint8_t>> conv_state, conv_spare;
    std::vector<DeviceBuffer<float>> rec_state, rec_spare;
    std::vector<int64_t> pending3;
    hipStream_t copy_stream = nullptr;
    Qwen35MoeSnapshot verify_backup;
    bool verify_pending = false;
    int64_t verify_rows = 0;
    int32_t verify_carry = 0;
};

class Qwen35MoeSession {
public:
    static constexpr int64_t kWmmaMinTokens = 17;
    static constexpr int64_t kWmmaAttnMinTokens = 17;
    static constexpr int64_t kGroupedMinTokens = 17;
    static constexpr int64_t kMaxLogits = 64;

    using ProbeType = ::faf::ProbeType;
    using StageProbe = std::function<void(const std::string &name, const void *dev, int64_t T, int64_t cols,
                                          ProbeType type)>;

    struct Candidates {
        int64_t rows = 0;
        std::vector<kernels::LogitCand> cand;
        std::vector<uint32_t> nan;
        int64_t sl_cap = 0;
        std::vector<float> sl_v;
        std::vector<int32_t> sl_id;
        std::vector<int32_t> sl_cnt;
        std::vector<float> sl_u_miss;
        bool sl_has_guard = false;
    };
    struct MtpTop2 {
        int32_t best = 0;
        float best_v = 0.0f, second_v = 0.0f, p_top1 = 0.0f;
        uint32_t nan = 0;
    };
    struct MtpCands {
        int32_t best = 0;
        float best_v = 0.0f, second_v = 0.0f, p_top1 = 0.0f;
        uint32_t nan = 0;
        int32_t id[kernels::kLogitCands]{};
        float v[kernels::kLogitCands]{};
    };
    struct MtpDraftRun {
        int seq = 0;
        int32_t token_id = 0;
        int64_t step = 0;
        float inv_T = 1.0f;
        int64_t n_valid = 0;
    };
    struct PleStats {
        int64_t gathers = 0, waits = 0, prefetches = 0, prefetch_skipped = 0, prefetch_failed = 0;
        double gather_seconds = 0, wait_seconds = 0, wait_max_seconds = 0, prefetch_seconds = 0;
        int64_t rows_requested = 0, rows_unique = 0, rows_cached = 0, rows_read = 0, rows_prefetched = 0,
                rows_deduped = 0;
    };
    struct VisionStats {
        int64_t images = 0, patches = 0, merged_tokens = 0;
        double tower_seconds = 0, tower_max_seconds = 0;
    };
    struct BatchRun {
        int seq = 0;
        std::vector<int32_t> ids;
        int64_t n_logits = 0;
    };
    struct KeepRun {
        int seq = 0;
        int64_t rows = 0;
        int32_t carry = 0;
        bool drop = false;
    };

    Qwen35MoeSession(const Qwen35MoeModel &model, int64_t capacity, int64_t max_tokens,
                     PrefillMath prefill_math = PrefillMath::WmmaBf16, bool mtp = false, KvFormat kv = KvFormat::Act,
                     int64_t n_slots = 1, int64_t pool_capacity = 0);
    ~Qwen35MoeSession();
    Qwen35MoeSession(const Qwen35MoeSession &) = delete;
    Qwen35MoeSession &operator=(const Qwen35MoeSession &) = delete;

    PrefillMath prefill_math() const { return prefill_math_; }
    KvFormat kv_format() const { return kv_format_; }
    void set_precision(const PrecisionOptions &p) { precision_ = p; }
    const PrecisionOptions &precision() const { return precision_; }
    int64_t n_slots() const { return (int64_t)seqs_.size(); }
    int64_t capacity() const { return capacity_; }
    int64_t max_tokens() const { return max_tokens_; }
    int64_t pos() const { return pos(0); }
    int64_t pos(int seq) const;
    bool broken() const { return broken_; }
    bool has_mtp() const { return false; }
    int64_t mtp_vocab() const { return mtp_vocab_; }
    void set_mtp_vocab(int64_t v) { mtp_vocab_ = v; }
    void set_stage_probe(StageProbe p) { probe_ = std::move(p); }

    void reset();
    void reset(int seq);
    void set_lookahead(int, std::vector<int32_t>) {}
    void set_positions(std::vector<int64_t> pos3) { set_positions(0, std::move(pos3)); }
    void set_positions(int seq, std::vector<int64_t> pos3);

    void want_candidates(int64_t n_valid, const uint32_t *mask_bits = nullptr, int64_t mask_rows = 0,
                         int64_t mask_words = 0, const kernels::LogitBiasEntry *bias = nullptr, int64_t bias_n = 0,
                         bool shortlist = false, int32_t rq_k_thr = 1, float rq_margin = 0.0f,
                         int32_t rq_seed_clamp_k = 0);
    const Candidates &candidates() const { return cand_host_; }

    std::vector<float> forward(const std::vector<int32_t> &ids, int64_t n_logits);
    std::vector<float> forward_verify(const std::vector<int32_t> &ids, int64_t n_logits);
    void keep_verify();
    void drop_verify();
    void keep_verify(int seq, int64_t rows, int32_t carry = 0);
    void drop_verify(int seq);
    void keep_verify_batch(const std::vector<KeepRun> &runs);
    int64_t verify_rows(int seq) const;

    std::vector<float> forward_batch(std::vector<BatchRun> &runs, const ImageInput *image = nullptr);
    std::vector<float> forward_batch_verify(std::vector<BatchRun> &runs);

    // MTP stubs (has_mtp() == false)
    std::vector<float> forward_mtp(int32_t, int64_t);
    MtpTop2 forward_mtp_top2(int32_t, int64_t, float = 1.0f);
    std::vector<MtpTop2> forward_mtp_top2_batch(const std::vector<MtpDraftRun> &);
    std::vector<MtpCands> forward_mtp_cands_batch(const std::vector<MtpDraftRun> &);
    MtpTop2 forward_mtp_top2_seq(int, int32_t, int64_t, float = 1.0f) { FAF_FAIL("MTP not supported"); }
    MtpCands forward_mtp_cands(int32_t, int64_t, float = 1.0f, int64_t = 0) { FAF_FAIL("MTP not supported"); }
    MtpCands forward_mtp_cands_seq(int, int32_t, int64_t, float = 1.0f, int64_t = 0) { FAF_FAIL("MTP not supported"); }
    void keep_verify_prefix(int64_t rows) { keep_verify(0, rows, 0); }
    void prefetch_ple(const std::vector<int32_t> &, int64_t) {}
    void prefetch_ple(int, const std::vector<int32_t> &, int64_t) {}
    bool batchable(int) const { return true; }
    int64_t rope_delta(int) const { return 0; }
    int64_t kv_pool_free_pages() const { return kv_pool_ ? kv_pool_->free_pages() : 0; }
    int64_t kv_pool_total_pages() const { return kv_pool_ ? kv_pool_->total_pages() : 0; }
    bool kv_tail_page_shared(int) const { return false; }
    int64_t kv_private_pages(int seq) const { return (seq >= 0 && seq < n_slots()) ? (int64_t)seqs_[(size_t)seq]->block_table.size() : 0; }
    int64_t probe_shared_prefix(const std::vector<int32_t> &, int64_t) const { return 0; }
    bool publish_shared_prefix(int, const std::vector<int32_t> &, int64_t) { return false; }
    bool restore_shared_prefix(int, const std::vector<int32_t> &, int64_t) { return false; }

    std::vector<float> last_full_logits();
    std::vector<float> last_full_logits_slice(int64_t at, int64_t rows);
    std::vector<float> last_full_logits_indices(const std::vector<int64_t> &indices);
    std::vector<uint16_t> capture_calibration_hidden_states(const std::vector<int32_t> &ids, int mtp_steps = 0);
    std::vector<std::vector<float>> forward_last_residuals(const std::vector<int32_t> &ids);
    void forward_embeds_hidden(int seq, const uint16_t *embeds_bf16, int64_t T, uint16_t *out_hidden_bf16, bool last_only = false);

    // Snapshots & state serialization
    Qwen35MoeSnapshot make_snapshot(int64_t capacity) const;
    void save(Qwen35MoeSnapshot &s) const { save(0, s); }
    void save(int seq, Qwen35MoeSnapshot &s) const;
    bool can_restore(const Qwen35MoeSnapshot &s) const { return can_restore(0, s); }
    bool can_restore(int seq, const Qwen35MoeSnapshot &s) const;
    void restore(const Qwen35MoeSnapshot &s) { restore(0, s); }
    void restore(int seq, const Qwen35MoeSnapshot &s);

    size_t state_bytes(int64_t n, int64_t from = 0) const;
    void export_state(int seq, const Qwen35MoeSnapshot &s, void *dst, size_t dst_bytes, int64_t from = 0) const;
    void import_state(int seq, const void *src, size_t src_bytes, int64_t n, int64_t from = 0);

    void set_ablit(const AblitSpec &spec);
    void clear_ablit();
    void set_ablit_enabled(bool enabled);
    bool has_ablit() const { return ablit_.has_value(); }
    bool ablit_active() const { return ablit_enabled_ && ablit_.has_value(); }

    PleStats ple_stats() const { return {}; }
    PleStats ple_stats(int) const { return {}; }
    void reset_ple_wait_max(int) {}
    VisionStats vision_stats() const { return {}; }

private:
    struct AblitState {
        bool per_layer = false;
        bool positive_only = false;
        std::vector<float> attn_w;
        std::vector<float> mlp_w;
        DeviceBuffer<float> r;
    };
    std::optional<AblitState> ablit_;
    bool ablit_enabled_ = false;
    void project_ablit(void *y, int64_t rows, int64_t layer, float w);

    void forward_seq_hidden(Qwen35MoeSeqState &sq, const std::vector<int32_t> &ids, int64_t n_logits,
                            bool copy_logits_src, int64_t src_row_offset, bool emit_stage_probe,
                            const uint16_t *ext_embeds_bf16 = nullptr, int64_t ext_T = 0,
                            std::vector<std::vector<float>> *out_layer_residuals = nullptr);
    void run_lm_head(const uint8_t *src, int64_t rows, bool compute_cands, std::vector<float> &out_logits);
    void ensure_seq_pages(Qwen35MoeSeqState &sq, int64_t end);
    void clear_pending_cands();

    const Qwen35MoeModel &m_;
    int64_t capacity_ = 0, max_tokens_ = 0;
    PrefillMath prefill_math_ = PrefillMath::WmmaBf16;
    KvFormat kv_format_ = KvFormat::Act;
    PrecisionOptions precision_;
    int64_t mtp_vocab_ = 0;
    bool broken_ = false;
    hipStream_t stream_ = nullptr;
    std::unique_ptr<KvPagePool> kv_pool_;
    std::vector<int> attn_idx_;
    std::vector<std::unique_ptr<Qwen35MoeSeqState>> seqs_;
    StageProbe probe_;

    // Workspaces
    DeviceBuffer<int32_t> ids_, route_ids_;
    DeviceBuffer<uint8_t> x_, u_, y_, sh_y_, sh_hh_, proj_, qkv_, core_, gnorm_, gu_, hh_, last_logits_src_;
    DeviceBuffer<uint8_t> moe_ws_, kv_new_, kv8_stage_, cand_dev_, cand_ws_, rabitq_ws_;
    DeviceBuffer<uint32_t> mask_dev_;
    DeviceBuffer<kernels::LogitBiasEntry> bias_dev_;
    DeviceBuffer<uint16_t> x_packed_, expand_ws_;
    DeviceBuffer<float> beta_, g_, router_logits_, route_coef_, attn_ws_, logits_, group_partial_, rabitq_umiss_dev_;
    DeviceBuffer<kernels::EmbeddingError> emb_err_;
    DeviceBuffer<uint32_t> router_err_, expert_err_, kv8_err_;
    size_t attn_ws_bytes_ = 0, moe_ws_bytes_ = 0, cand_ws_bytes_ = 0, rabitq_ws_bytes_ = 0, expand_ws_bytes_ = 0;
    int64_t last_logits_rows_ = 0;

    // Pending candidate selection
    bool want_cands_ = false;
    bool want_shortlist_ = false;
    int64_t cand_n_valid_ = 0;
    int64_t mask_rows_ = 0, mask_words_ = 0;
    int64_t bias_n_ = 0;
    int32_t rq_k_thr_ = 1;
    float rq_margin_ = 0.0f;
    int32_t rq_seed_clamp_k_ = 0;
    Candidates cand_host_;
};

}  // namespace faf
