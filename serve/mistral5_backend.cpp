#include "serve/mistral5_backend.hpp"

#include "common/check.hpp"

#include <cmath>
#include <cstdio>

namespace strix {

Mistral5Backend::Mistral5Backend(const Mistral5Model &model, int64_t capacity, int64_t chunk, bool use_mtp,
                                 int64_t n_seqs, int64_t pool_capacity, bool kv_q8)
    : model_(model), n_seqs_(n_seqs), mtp_(use_mtp && model.has_mtp()) {
    session_ = std::make_unique<Mistral5Session>(model_, capacity, chunk, n_seqs_, mtp_, pool_capacity, kv_q8);
    snapshots_.resize(static_cast<size_t>(n_seqs_));
    snap_valid_.resize(static_cast<size_t>(n_seqs_));
    for (int64_t s = 0; s < n_seqs_; ++s) {
        snapshots_[static_cast<size_t>(s)].reserve(4);
        snap_valid_[static_cast<size_t>(s)].assign(4, false);
        for (int i = 0; i < 4; ++i) {
            snapshots_[static_cast<size_t>(s)].push_back(session_->make_snapshot(static_cast<int>(s)));
        }
    }
}

void Mistral5Backend::set_ablit(const AblitSpec &spec) {
    ablit_ = spec;
    session_->set_ablit(*ablit_);
}

void Mistral5Backend::clear_ablit() {
    ablit_.reset();
    session_->clear_ablit();
}

void Mistral5Backend::reset() {
    session_->reset_all();
    for (auto &sv : snap_valid_) std::fill(sv.begin(), sv.end(), false);
}

void Mistral5Backend::reset(int seq) {
    check_seq(seq, "reset");
    session_->reset(seq);
    auto &sv = snap_valid_[static_cast<size_t>(seq)];
    std::fill(sv.begin(), sv.end(), false);
}

void Mistral5Backend::prepare_candidates(int64_t n_valid, const LogitMasks *masks, int64_t n_logits) {
    const bool bits = masks != nullptr && masks->has_bits();
    std::vector<kernels::LogitBiasEntry> bias;
    if (masks != nullptr && masks->has_bias()) {
        const LogitBias &b = *masks->bias;
        bias.reserve(b.id.size());
        for (size_t i = 0; i < b.id.size(); ++i) {
            bias.push_back({0, static_cast<int32_t>(n_logits), b.id[i], b.v[i]});
        }
    }
    session_->want_candidates(n_valid, bits ? masks->bits.data() : nullptr, bits ? masks->rows : 0,
                              bits ? masks->words : 0, bias.empty() ? nullptr : bias.data(),
                              static_cast<int64_t>(bias.size()));
}

LogitRows Mistral5Backend::candidate_rows(int64_t rows) const {
    const auto &c = session_->candidates();
    constexpr int64_t K = kernels::kLogitCands;
    STRIX_CHECK(c.rows == rows && c.cand.size() == static_cast<size_t>(rows * K) && c.nan.size() == static_cast<size_t>(rows),
                "Mistral5Backend: candidate row mismatch");
    LogitRows l;
    l.rows = rows;
    l.row = logits_row();
    l.cands = K;
    l.cand_v.resize(c.cand.size());
    l.cand_id.resize(c.cand.size());
    l.nan.resize(static_cast<size_t>(rows));
    for (size_t i = 0; i < c.cand.size(); ++i) {
        l.cand_v[i] = c.cand[i].v;
        l.cand_id[i] = c.cand[i].id;
    }
    for (size_t r = 0; r < static_cast<size_t>(rows); ++r) l.nan[r] = c.nan[r] != 0;
    return l;
}

LogitRows Mistral5Backend::forward_rows(int seq, const std::vector<int32_t> &ids, int64_t n_logits, bool cands,
                                        int64_t n_valid, const LogitMasks *masks) {
    check_seq(seq, "forward_rows");
    if (masks != nullptr) masks->check(n_logits, logits_row(), "Mistral5Backend::forward_rows");
    if (!cands || n_logits == 0) {
        LogitRows l = LogitRows::from_full(session_->forward(ids, n_logits, seq), logits_row());
        if (masks != nullptr) apply_masks(l, *masks);
        return l;
    }
    prepare_candidates(n_valid, masks, n_logits);
    session_->forward(ids, n_logits, seq);
    return candidate_rows(n_logits);
}

LogitRows Mistral5Backend::forward_image_prefill(int seq, const std::vector<int32_t> &ids, const PrefillImage &image,
                                                 const std::vector<int64_t> &pos3, int64_t n_logits, bool cands,
                                                 int64_t n_valid, const LogitMasks *masks) {
    (void)pos3;
    check_seq(seq, "forward_image_prefill");
    STRIX_CHECK(model_.has_vision(), "Mistral5Backend::forward_image_prefill: loaded without vision.faf");
    if (masks != nullptr) masks->check(n_logits, logits_row(), "Mistral5Backend::forward_image_prefill");
    STRIX_CHECK(!image.prefill.pixel_values.empty(),
                "Mistral5Backend::forward_image_prefill: empty pixel_values at row ", image.row_start);
    ImageInput in;
    in.pixel_values = image.prefill.pixel_values;
    in.grid_t = image.prefill.grid_t;
    in.grid_h = image.prefill.grid_h;
    in.grid_w = image.prefill.grid_w;
    if (!cands || n_logits == 0) {
        LogitRows l = LogitRows::from_full(session_->forward_image(ids, in, n_logits, seq), logits_row());
        if (masks != nullptr) apply_masks(l, *masks);
        return l;
    }
    prepare_candidates(n_valid, masks, n_logits);
    session_->forward_image(ids, in, n_logits, seq);
    return candidate_rows(n_logits);
}

BackendStats Mistral5Backend::backend_stats() const {
    BackendStats s;
    const auto vs = session_->vision_stats();
    s.vision_images = vs.images;
    s.vision_patches = vs.patches;
    s.vision_merged_tokens = vs.merged;
    s.vision_tower_seconds = static_cast<double>(vs.total_ns) * 1e-9;
    s.vision_tower_max_seconds = static_cast<double>(vs.max_ns) * 1e-9;
    return s;
}

Top2 Mistral5Backend::forward_mtp_top2(int seq, int32_t token_id, int64_t step, float inv_T) {
    check_seq(seq, "forward_mtp_top2");
    const auto t = session_->forward_mtp_top2(seq, token_id, step, inv_T);
    return {t.best, t.best_v, t.second_v, t.nan, t.p_top1};
}

LmBackend::MtpDraftCands Mistral5Backend::forward_mtp_cands(int seq, int32_t token_id, int64_t step, float inv_T,
                                                              int64_t n_valid) {
    check_seq(seq, "forward_mtp_cands");
    const auto c = session_->forward_mtp_cands(seq, token_id, step, inv_T, n_valid);
    MtpDraftCands out;
    out.best = c.best;
    out.best_v = c.best_v;
    out.second_v = c.second_v;
    out.nan = c.nan;
    out.p_top1 = c.p_top1;
    for (int64_t i = 0; i < MtpDraftCands::kCands; ++i) {
        out.id[i] = c.id[i];
        out.v[i] = c.v[i];
    }
    return out;
}

std::vector<Top2> Mistral5Backend::forward_mtp_top2_batch(const std::vector<MtpDraftRun> &runs) {
    if (runs.size() == 1) {
        const auto &r = runs.front();
        return {forward_mtp_top2(r.seq, r.token_id, r.step, r.inv_T)};
    }
    std::vector<Mistral5Session::MtpDraftRun> batch;
    for (const auto &r : runs) batch.push_back({r.seq, r.token_id, r.step, r.inv_T, r.n_valid});
    std::vector<Top2> out;
    for (const auto &t : session_->forward_mtp_top2_batch(batch))
        out.push_back({t.best, t.best_v, t.second_v, t.nan, t.p_top1});
    return out;
}

std::vector<LmBackend::MtpDraftCands> Mistral5Backend::forward_mtp_cands_batch(const std::vector<MtpDraftRun> &runs) {
    if (runs.size() == 1) {
        const auto &r = runs.front();
        return {forward_mtp_cands(r.seq, r.token_id, r.step, r.inv_T, r.n_valid)};
    }
    std::vector<Mistral5Session::MtpDraftRun> batch;
    for (const auto &r : runs) batch.push_back({r.seq, r.token_id, r.step, r.inv_T, r.n_valid});
    std::vector<MtpDraftCands> out;
    for (const auto &t : session_->forward_mtp_cands_batch(batch)) {
        auto &c = out.emplace_back();
        c.best = t.best;
        c.best_v = t.best_v;
        c.second_v = t.second_v;
        c.nan = t.nan;
        c.p_top1 = t.p_top1;
        std::copy_n(t.id, MtpDraftCands::kCands, c.id);
        std::copy_n(t.v, MtpDraftCands::kCands, c.v);
    }
    return out;
}

std::vector<LogitRows> Mistral5Backend::verify_batch(const std::vector<VerifyRun> &runs, bool cands, int64_t n_valid) {
    STRIX_CHECK(!runs.empty() && runs.size() <= static_cast<size_t>(n_seqs_), "invalid Mistral 5 verify batch");
    std::vector<Mistral5Session::BatchRun> batch;
    std::vector<kernels::LogitBiasEntry> bias;
    LogitMasks masks;
    int64_t rows = 0;
    for (const auto &r : runs) {
        check_seq(r.seq, "verify_batch");
        const int64_t n = static_cast<int64_t>(r.ids.size());
        STRIX_CHECK(n > 0 && rows + n <= max_verify_rows(), "Mistral5Backend: invalid verify row count");
        if (r.masks) {
            r.masks->check(n, logits_row(), "Mistral5Backend::verify_batch");
            if (r.masks->has_bits()) masks.words = std::max(masks.words, r.masks->words);
            if (cands && r.masks->has_bias()) {
                const auto &b = *r.masks->bias;
                for (size_t i = 0; i < b.id.size(); ++i)
                    bias.push_back({static_cast<int32_t>(rows), static_cast<int32_t>(n), b.id[i], b.v[i]});
            }
        }
        batch.push_back({r.seq, r.ids});
        rows += n;
    }
    if (cands) {
        if (masks.words) {
            masks.rows = rows;
            masks.bits.assign(rows * masks.words, ~0u);
            int64_t at = 0;
            for (const auto &r : runs) {
                if (r.masks && r.masks->has_bits()) {
                    for (int64_t i = 0; i < r.masks->rows; ++i)
                        std::copy_n(r.masks->row(i), r.masks->words, masks.bits.begin() + (at + i) * masks.words);
                }
                at += static_cast<int64_t>(r.ids.size());
            }
        }
        session_->want_candidates(n_valid, masks.bits.data(), masks.rows, masks.words, bias.data(), bias.size());
    }

    auto logits = session_->forward_batch_verify(batch);
    if (runs.size() == 1) {
        LogitRows l = cands ? candidate_rows(rows) : LogitRows::from_full(std::move(logits), logits_row());
        if (!cands && runs.front().masks) apply_masks(l, *runs.front().masks);
        std::vector<LogitRows> out;
        out.push_back(std::move(l));
        return out;
    }
    const auto &all = session_->candidates();
    std::vector<LogitRows> out;
    out.reserve(runs.size());
    int64_t at = 0;
    for (const auto &r : runs) {
        auto &l = out.emplace_back();
        l.rows = static_cast<int64_t>(r.ids.size());
        l.row = logits_row();
        if (cands) {
            l.cands = kernels::kLogitCands;
            l.nan.assign(all.nan.begin() + at, all.nan.begin() + at + l.rows);
            for (int64_t i = at * l.cands; i < (at + l.rows) * l.cands; ++i) {
                l.cand_id.push_back(all.cand[i].id);
                l.cand_v.push_back(all.cand[i].v);
            }
        } else {
            l.full.assign(logits.begin() + at * l.row, logits.begin() + (at + l.rows) * l.row);
            if (r.masks) apply_masks(l, *r.masks);
        }
        at += l.rows;
    }
    return out;
}

void Mistral5Backend::keep_verify_batch(const std::vector<VerifyResolve> &runs) {
    std::vector<Mistral5Session::KeepRun> batch;
    batch.reserve(runs.size());
    for (const auto &r : runs) batch.push_back({r.seq, r.rows, r.drop});
    session_->keep_verify_batch(batch);
}

void Mistral5Backend::keep_verify(int seq, int64_t rows, int32_t carry) {
    check_seq(seq, "keep_verify");
    (void)carry;
    session_->keep_verify(seq, rows);
}

void Mistral5Backend::drop_verify(int seq) {
    check_seq(seq, "drop_verify");
    session_->drop_verify(seq);
}

void Mistral5Backend::save_snapshot(int seq, int slot) {
    check_seq(seq, "save_snapshot");
    STRIX_CHECK(slot >= 0 && slot < 4, "Mistral5Backend: invalid snapshot slot ", slot);
    session_->save_snapshot(snapshots_[static_cast<size_t>(seq)][static_cast<size_t>(slot)], seq);
    snap_valid_[static_cast<size_t>(seq)][static_cast<size_t>(slot)] = true;
}

int64_t Mistral5Backend::snapshot_pos(int seq, int slot) const {
    check_seq(seq, "snapshot_pos");
    if (slot < 0 || slot >= 4 || !snap_valid_[static_cast<size_t>(seq)][static_cast<size_t>(slot)]) return -1;
    return snapshots_[static_cast<size_t>(seq)][static_cast<size_t>(slot)].pos;
}

bool Mistral5Backend::can_restore_snapshot(int seq, int slot) const {
    check_seq(seq, "can_restore_snapshot");
    return slot >= 0 && slot < 4 && snap_valid_[static_cast<size_t>(seq)][static_cast<size_t>(slot)] &&
           session_->can_restore_snapshot(snapshots_[static_cast<size_t>(seq)][static_cast<size_t>(slot)], seq);
}

void Mistral5Backend::restore_snapshot(int seq, int slot) {
    check_seq(seq, "restore_snapshot");
    STRIX_CHECK(can_restore_snapshot(seq, slot), "Mistral5Backend: cannot restore slot ", slot);
    session_->restore_snapshot(snapshots_[static_cast<size_t>(seq)][static_cast<size_t>(slot)], seq);
}

void Mistral5Backend::export_snapshot(int seq, int slot, HostBuffer &out, int64_t from) {
    check_seq(seq, "export_snapshot");
    STRIX_CHECK(can_restore_snapshot(seq, slot), "Mistral5Backend::export_snapshot: slot ", slot, " of seq ", seq,
                " is not valid");
    const auto &s = snapshots_[static_cast<size_t>(seq)][static_cast<size_t>(slot)];
    out.resize(session_->state_bytes(s.pos, from));
    session_->export_state(seq, s, out.data(), out.size(), from);
}

uint64_t Mistral5Backend::snapshot_bytes(int seq, int slot, int64_t from) const {
    check_seq(seq, "snapshot_bytes");
    STRIX_CHECK(can_restore_snapshot(seq, slot), "Mistral5Backend::snapshot_bytes: slot ", slot, " of seq ", seq,
                " is not valid");
    const auto &s = snapshots_[static_cast<size_t>(seq)][static_cast<size_t>(slot)];
    return static_cast<uint64_t>(session_->state_bytes(s.pos, from));
}

void Mistral5Backend::import_state(int seq, const HostBuffer &state, int64_t n, int64_t from) {
    check_seq(seq, "import_state");
    session_->import_state(seq, state.data(), state.size(), n, from);
    auto &sv = snap_valid_[static_cast<size_t>(seq)];
    std::fill(sv.begin(), sv.end(), false);
}

std::string Mistral5Backend::state_fingerprint() const {
    const FafFile &f = model_.weights().file();
    std::string sig;
    for (const auto &t : f.tensors()) {
        sig += t.name;
        sig.push_back(static_cast<char>(t.encoding));
        for (const auto &c : t.components) {
            sig.push_back(static_cast<char>(c.role));
            sig.append(reinterpret_cast<const char *>(&c.bytes), sizeof(c.bytes));
            sig.append(reinterpret_cast<const char *>(&c.hash), sizeof(c.hash));
        }
    }
    const uint64_t wh = strix_hash64(sig.data(), sig.size());
    uint64_t uh = 0;
    if (ablit_) {
        uh = strix_hash64(ablit_->r.data(), ablit_->r.size() * sizeof(float));
        uh ^= strix_hash64(ablit_->attn_w.data(), ablit_->attn_w.size() * sizeof(float));
        uh ^= strix_hash64(ablit_->mlp_w.data(), ablit_->mlp_w.size() * sizeof(float));
    }
    const auto &meta = f.meta();
    const std::string pack = meta.count("pack") ? meta.at("pack") : "near-native";
    char buf[224];
    const int n = std::snprintf(buf, sizeof buf, "mistral5-state-v1 %s w-%016llx %s %s B%lld%s%s%s", pack.c_str(),
                                static_cast<unsigned long long>(wh), kernels::act_name(model_.act()),
                                session_->kv_q8() ? "kv-q8" : "kv-bf16",
                                static_cast<long long>(model_.dims().n_blocks), mtp_ ? " mtp" : "",
                                model_.has_vision() ? " vis" : "",
                                ablit_ ? " uncensor" : "");
    STRIX_CHECK(n > 0 && n < static_cast<int>(sizeof buf), "Mistral5Backend::state_fingerprint overflow");
    std::string out(buf);
    if (ablit_) {
        char ubuf[32];
        std::snprintf(ubuf, sizeof ubuf, "-%016llx", static_cast<unsigned long long>(uh));
        out += ubuf;
    }
    return out;
}

std::string Mistral5Backend::describe() const {
    const auto &meta = model_.weights().file().meta();
    const std::string pack = meta.count("pack") ? meta.at("pack") : "near-native";
    std::string s = "Mistral5Backend (" + pack + ", " + std::to_string(model_.dims().n_blocks) + " blocks, " +
                    std::to_string(n_seqs_) + " seqs, cap=" + std::to_string(capacity()) + ", kv=" +
                    (session_->kv_q8() ? "q8" : "bf16") + ", mtp=" + (mtp_ ? "on" : "off");
    if (mtp_ && model_.has_draft_head_2s()) s += ", 2s-pca";
    if (mtp_ && !draft_vocab_filter_.empty()) s += ", filter=" + draft_vocab_filter_;
    if (model_.has_lm_head_2s()) s += ", lm_head_2s";
    if (model_.has_vision()) s += ", vision";
    if (ablit_) s += ", uncensor";
    s += ")";
    return s;
}

float Mistral5Backend::mtp_draft_extra_ms(int64_t pos) const {
    const auto &dm = model_.dims();
    if (pos <= dm.dsa_topk) return 0.0f;
    const float elem_b = (model_.act() == kernels::Act::BF16) ? 2.0f : 4.0f;
    const float kidx_bytes = static_cast<float>(pos) * static_cast<float>(dm.idx_dim) * elem_b;
    constexpr float kIdxBwBytesPerMs = 180.0e6f;
    return 0.04f + (kidx_bytes + static_cast<float>(pos) * 4.5f) / kIdxBwBytesPerMs;
}

float Mistral5Backend::mtp_verify_extra_ms(int64_t pos, int64_t rows) const {
    const auto &dm = model_.dims();
    if (pos <= dm.dsa_topk || rows <= 0) return 0.0f;
    const float elem_b = (model_.act() == kernels::Act::BF16) ? 2.0f : 4.0f;
    const float kidx_bytes = static_cast<float>(pos) * static_cast<float>(dm.idx_dim) * elem_b;
    constexpr float kIdxBwBytesPerMs = 180.0e6f;
    const float n_layers = static_cast<float>(dm.n_dsa);
    const float n_passes = static_cast<float>((rows + 15) / 16);
    return n_layers * (n_passes * (kidx_bytes / kIdxBwBytesPerMs) +
                       static_cast<float>(rows) * (0.015f + (static_cast<float>(pos) * 1.1f) / kIdxBwBytesPerMs));
}

}  // namespace strix
