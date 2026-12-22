// Offline Engram Baker (`FAFENGRM` v1 + `FAFRTR01`) for monolithic `.faf v7` models.
// Modes:
//   --dry-run           Build FAFRTR01, tokenize all cards with Tekken v15, verify bounds & size.
//   --verify-mtp-slice  Run GPU sanity check with use_mtp=true, kv_q8=true (snapshot parity + 3 eval items + MTP spec).
//   --attach-only       Attach existing --out-engram blob onto --weights -> --out-faf.
//   (default)           Verify snapshot parity, stream all cards -> --out-engram, attach -> --out-faf.

#include "common/check.hpp"
#include "formats/engram.hpp"
#include "formats/faf.hpp"
#include "runtime/mistral5.hpp"
#include "serve/json.hpp"
#include "serve/tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace faf;

struct CliOpts {
    std::string weights = "/data/weights_speedy_ht4_r3d.faf";
    std::string tokenizer = "/work/tekken.json";
    std::string inputs_dir = "/work/bake_inputs";
    std::string out_engram = "/work/engram_4carts.fafengram";
    std::string out_faf = "/work/weights_speedy_ht4_engram4.faf";
    std::string eval_path = "/work/phase0_eval.json";
    std::string progress_log = "/work/bake_progress.log";
    bool dry_run = false;
    bool verify_mtp_slice = false;
    bool attach_only = false;
};

CliOpts parse_cli(int argc, char **argv) {
    CliOpts o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need_val = [&](const char *flag) -> std::string {
            FAF_CHECK(i + 1 < argc, "Missing argument after ", flag);
            return argv[++i];
        };
        if (a == "--weights") o.weights = need_val("--weights");
        else if (a == "--tokenizer") o.tokenizer = need_val("--tokenizer");
        else if (a == "--inputs-dir") o.inputs_dir = need_val("--inputs-dir");
        else if (a == "--out-engram") o.out_engram = need_val("--out-engram");
        else if (a == "--out-faf") o.out_faf = need_val("--out-faf");
        else if (a == "--eval") o.eval_path = need_val("--eval");
        else if (a == "--progress-log") o.progress_log = need_val("--progress-log");
        else if (a == "--dry-run") o.dry_run = true;
        else if (a == "--verify-mtp-slice") o.verify_mtp_slice = true;
        else if (a == "--attach-only") o.attach_only = true;
        else FAF_FAIL("Unknown option: ", a);
    }
    return o;
}

std::string read_str(const std::string &p) {
    std::ifstream ifs(p, std::ios::binary);
    FAF_CHECK(ifs.is_open(), "Cannot open ", p);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

std::vector<uint8_t> read_bytes(const std::string &p) {
    std::ifstream ifs(p, std::ios::binary | std::ios::ate);
    FAF_CHECK(ifs.is_open(), "Cannot open ", p);
    const size_t sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<uint8_t> buf(sz);
    if (sz > 0) ifs.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(sz));
    return buf;
}

std::vector<std::string> str_arr(const json::Value &arr) {
    std::vector<std::string> out;
    for (const auto &v : arr.as_array("arr")) out.push_back(v.as_string("elem"));
    return out;
}

std::vector<int32_t> encode_plain(const Tokenizer &tok, const std::string &text) {
    if (text.empty()) return {};
    return tok.encode(text, {{0, text.size()}});
}

void pad_to_mult32(std::vector<int32_t> &ids, int32_t pad_tok) {
    while (ids.size() % 32 != 0) ids.push_back(pad_tok);
}

std::vector<int32_t> build_card_body(const Tokenizer &tok, const std::string &text, int32_t pad_tok) {
    auto ids = encode_plain(tok, text + "\n\n");
    pad_to_mult32(ids, pad_tok);
    return ids;
}

uint64_t align4k(uint64_t v) {
    return (v + kEngramSliceAlign - 1) & ~(static_cast<uint64_t>(kEngramSliceAlign) - 1);
}

struct BakeCardRow {
    uint32_t global_id = 0;
    uint16_t cartridge_idx = 0;
    uint16_t local_id = 0;
    std::string slug;
    std::string id;
    std::string title;
    std::string text;
    std::vector<int32_t> tokens;
};

std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back(static_cast<char>(std::tolower(c)));
    return out;
}

std::string sanitize_utf8(std::string s) {
    while (!s.empty() && !json::valid_utf8(s)) s.pop_back();
    if (!json::valid_utf8(s)) return "[invalid utf8]";
    return s;
}

std::vector<float> prefill_chunks(Mistral5Session &sess, const std::vector<int32_t> &ids, bool need_last_logits) {
    FAF_CHECK(!ids.empty(), "prefill_chunks: empty token sequence");
    const int64_t chunk_sz = sess.max_tokens();
    std::vector<float> logits;
    for (size_t off = 0; off < ids.size(); off += static_cast<size_t>(chunk_sz)) {
        const size_t n = std::min(static_cast<size_t>(chunk_sz), ids.size() - off);
        const bool last = (off + n == ids.size());
        std::vector<int32_t> chunk(ids.begin() + static_cast<ptrdiff_t>(off),
                                   ids.begin() + static_cast<ptrdiff_t>(off + n));
        logits = sess.forward(chunk, (last && need_last_logits) ? 1 : 0, /*seq=*/0);
    }
    return logits;
}

int32_t argmax_token(const std::vector<float> &logits) {
    FAF_CHECK(!logits.empty(), "argmax_token: empty logits");
    for (float v : logits) FAF_CHECK(std::isfinite(v), "Non-finite logit detected during greedy verification");
    return static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

bool grade_response(const std::string &response, const std::vector<std::vector<std::string>> &req_groups,
                    int &hit_out) {
    const std::string lower = to_lower_ascii(response);
    hit_out = 0;
    for (const auto &grp : req_groups) {
        bool hit = false;
        for (const auto &pat : grp) {
            if (lower.find(to_lower_ascii(pat)) != std::string::npos) {
                hit = true;
                break;
            }
        }
        if (hit) ++hit_out;
    }
    return hit_out == static_cast<int>(req_groups.size());
}

void log_progress_line(const std::string &log_path, const std::string &line) {
    std::printf("%s\n", line.c_str());
    std::fflush(stdout);
    if (!log_path.empty()) {
        std::ofstream ofs(log_path, std::ios::app);
        if (ofs.is_open()) ofs << line << "\n";
    }
}

}  // namespace

int main(int argc, char **argv) {
    try {
        const CliOpts opts = parse_cli(argc, argv);

        if (opts.attach_only) {
            std::printf("[BAKE] --attach-only: attaching %s onto %s -> %s\n", opts.out_engram.c_str(),
                        opts.weights.c_str(), opts.out_faf.c_str());
            const uint64_t off = faf_attach_engram(opts.weights, opts.out_engram, opts.out_faf);
            std::printf("[BAKE] Attached successfully at offset %llu.\n", (unsigned long long)off);
            return 0;
        }

        std::printf("[BAKE] Loading tokenizer: %s\n", opts.tokenizer.c_str());
        Tokenizer tok(opts.tokenizer);
        FAF_CHECK(tok.is_tekken(), "Expected Tekken v15 tokenizer");

        const int32_t bos_id = tok.id_of("<s>");
        const int32_t eos_id = tok.id_of("</s>");
        const int32_t inst_open_id = tok.id_of("[INST]");
        const int32_t inst_close_id = tok.id_of("[/INST]");
        const int32_t sys_open_id = tok.id_of("[SYSTEM_PROMPT]");
        const int32_t sys_close_id = tok.id_of("[/SYSTEM_PROMPT]");
        const int32_t think_open_id = tok.id_of("[THINK]");
        const int32_t think_close_id = tok.id_of("[/THINK]");
        const auto nl_toks = encode_plain(tok, "\n");
        FAF_CHECK(nl_toks.size() == 1, "Expected single-token newline");
        const int32_t pad_tok = nl_toks[0];

        const std::string header_text = "Verified domain reference notes follow. Use them verbatim when answering.\n\n";
        std::vector<int32_t> header_ids = {bos_id, sys_open_id};
        {
            auto ht = encode_plain(tok, header_text);
            header_ids.insert(header_ids.end(), ht.begin(), ht.end());
        }
        pad_to_mult32(header_ids, pad_tok);
        const int64_t H_len = static_cast<int64_t>(header_ids.size());
        FAF_CHECK(H_len == 32, "Expected 32-token shared header H, got ", H_len);

        // Load router_meta.json and build FAFRTR01 router blob.
        std::printf("[BAKE] Building FAFRTR01 router from %s/router_meta.json...\n", opts.inputs_dir.c_str());
        const auto rm = json::Value::parse(read_str(opts.inputs_dir + "/router_meta.json"));
        EngramRouterBuildInput rbi;
        rbi.dict_words = str_arr(*rm.find("dict_words"));
        rbi.stop_words = str_arr(*rm.find("generic_stop_and_stdlib"));
        rbi.compound_words = str_arr(*rm.find("common_compound_words"));
        auto meta_carts = json::Value::array();
        for (const auto &cv : rm.find("cartridges")->as_array("cartridges")) {
            EngramRouterBuildInput::CartInput ci;
            ci.slug = cv.find("slug")->as_string("slug");
            ci.card_start = static_cast<uint32_t>(cv.find("card_start")->as_int("card_start"));
            ci.card_count = static_cast<uint32_t>(cv.find("card_count")->as_int("card_count"));
            ci.bits_per_token = static_cast<uint32_t>(cv.find("bits_per_token")->as_int("bits_per_token"));
            ci.control_threshold = static_cast<uint32_t>(cv.find("control_threshold")->as_int("control_threshold"));
            ci.max_window_tokens = static_cast<uint32_t>(cv.find("max_window_tokens")->as_int("max_window_tokens"));
            ci.has_specialist_flag = cv.find("has_specialist_flag")->as_bool("has_specialist_flag");
            ci.tau_activate = static_cast<float>(cv.find("tau_activate")->as_double("tau_activate"));
            ci.postings_raw = read_bytes(opts.inputs_dir + "/" + cv.find("postings_file")->as_string("postings_file"));
            ci.anchor_vocab = str_arr(*cv.find("anchor_vocab"));
            ci.titles_lower = str_arr(*cv.find("titles_lower"));
            auto mc = json::Value::object();
            mc.set("slug", json::Value::string(ci.slug));
            mc.set("card_start", json::Value::integer(ci.card_start));
            mc.set("card_count", json::Value::integer(ci.card_count));
            mc.set("tau_activate", json::Value::number(ci.tau_activate));
            meta_carts.push(std::move(mc));
            rbi.cartridges.push_back(std::move(ci));
        }
        const std::vector<uint8_t> router_blob = build_engram_router_blob(rbi);
        std::printf("[BAKE] FAFRTR01 router size: %zu bytes (%.2f MiB)\n", router_blob.size(),
                    router_blob.size() / (1024.0 * 1024.0));

        // Load and tokenize all cards from cards.jsonl.
        std::printf("[BAKE] Loading & tokenizing %s/cards.jsonl...\n", opts.inputs_dir.c_str());
        std::vector<BakeCardRow> cards;
        size_t min_card_toks = SIZE_MAX, max_card_toks = 0;
        uint64_t total_padded_toks = 0;
        auto meta_cards = json::Value::array();
        {
            std::ifstream ifs(opts.inputs_dir + "/cards.jsonl");
            FAF_CHECK(ifs.is_open(), "Cannot open cards.jsonl");
            std::string line;
            while (std::getline(ifs, line)) {
                if (line.empty()) continue;
                auto row = json::Value::parse(line);
                BakeCardRow bc;
                bc.global_id = static_cast<uint32_t>(row.find("global_id")->as_int("global_id"));
                FAF_CHECK(bc.global_id == cards.size(), "Non-sequential global_id in cards.jsonl");
                bc.cartridge_idx = static_cast<uint16_t>(row.find("cartridge_idx")->as_int("cartridge_idx"));
                bc.local_id = static_cast<uint16_t>(row.find("local_id")->as_int("local_id"));
                bc.slug = row.find("cartridge_slug")->as_string("cartridge_slug");
                bc.id = row.find("id")->as_string("id");
                bc.title = row.find("title")->as_string("title");
                bc.text = row.find("text")->as_string("text");
                bc.tokens = build_card_body(tok, bc.text, pad_tok);
                min_card_toks = std::min(min_card_toks, bc.tokens.size());
                max_card_toks = std::max(max_card_toks, bc.tokens.size());
                total_padded_toks += bc.tokens.size();
                auto mcard = json::Value::object();
                mcard.set("c", json::Value::integer(bc.cartridge_idx));
                mcard.set("id", json::Value::string(bc.id));
                mcard.set("title", json::Value::string(bc.title));
                meta_cards.push(std::move(mcard));
                cards.push_back(std::move(bc));
            }
        }
        FAF_CHECK(!cards.empty(), "cards.jsonl is empty");

        auto meta_root = json::Value::object();
        meta_root.set("schema", json::Value::string("faf.engram.meta.v1"));
        meta_root.set("header_tokens", json::Value::integer(H_len));
        meta_root.set("header_text", json::Value::string(header_text));
        meta_root.set("cartridges", std::move(meta_carts));
        meta_root.set("cards", std::move(meta_cards));
        const std::string meta_json = meta_root.dump();

        // Exact Mistral5 DSA + MTP KV8 slice size formula check (matches Phase-0 6656 + MTP 1280 = 7936 B/tok).
        constexpr uint64_t kBytesPerTokenWithMtp = 7936;
        uint64_t proj_slices_bytes = 0;
        for (const auto &bc : cards) {
            proj_slices_bytes += align4k(static_cast<uint64_t>(bc.tokens.size()) * kBytesPerTokenWithMtp);
        }
        const uint64_t meta_sec_bytes = align4k(8 + static_cast<uint64_t>(header_ids.size()) * 4 + meta_json.size());
        const uint64_t proj_total_bytes = align4k(sizeof(FafEngramHeader)) + meta_sec_bytes + align4k(router_blob.size()) +
                                          align4k(static_cast<uint64_t>(cards.size()) * sizeof(FafEngramCardEntry)) +
                                          proj_slices_bytes;

        std::printf("[DRY-RUN STATS] cards=%zu, min_card_tokens=%zu, max_card_tokens=%zu, total_padded_tokens=%llu\n",
                    cards.size(), min_card_toks, max_card_toks, (unsigned long long)total_padded_toks);
        std::printf("[DRY-RUN STATS] meta_sec=%.2f MiB, router=%.2f MiB, projected_FAFENGRM=%.3f GiB (%llu B)\n",
                    meta_sec_bytes / (1024.0 * 1024.0), router_blob.size() / (1024.0 * 1024.0),
                    proj_total_bytes / static_cast<double>(1ull << 30), (unsigned long long)proj_total_bytes);

        FAF_CHECK(max_card_toks <= 16000, "Card exceeds max_card_tokens=16000: ", max_card_toks);
        constexpr uint64_t kMaxEngramBytes = 35ull * (1ull << 30);
        FAF_CHECK(proj_total_bytes <= kMaxEngramBytes, "Projected FAFENGRM size exceeds 35 GiB limit");

        if (opts.dry_run) {
            std::printf("[BAKE] --dry-run PASSED!\n");
            return 0;
        }

        // Load Mistral5 GPU model & session (use_mtp=true, kv_q8=true).
        std::printf("[BAKE] Loading Mistral5Model: %s (use_mtp=true, kv_q8=true)\n", opts.weights.c_str());
        Mistral5Model model(opts.weights, kernels::Act::BF16, /*allow_truncated=*/false);
        FAF_CHECK(model.has_mtp(), "Expected weights with MTP head");
        Mistral5Session sess(model, /*capacity=*/16384, /*max_chunk=*/512, /*n_seqs=*/1,
                             /*use_mtp=*/true, /*pool_capacity=*/0, /*kv_q8=*/true);
        const size_t bpt = sess.dsa_kv_slice_bytes(32, /*include_mtp=*/true) / 32;
        FAF_CHECK(bpt == kBytesPerTokenWithMtp, "Unexpected slice bytes/token: ", bpt, " != ", kBytesPerTokenWithMtp);

        // Prefill shared header H, capture snapshot + exportable full state.
        sess.reset(0);
        prefill_chunks(sess, header_ids, false);
        FAF_CHECK(sess.pos(0) == H_len, "Unexpected header pos: ", sess.pos(0));
        Mistral5Snapshot H_snap = sess.make_snapshot(0);
        std::vector<uint8_t> header_state_buf(sess.state_bytes(H_len, 0));
        sess.export_state(0, H_snap, header_state_buf.data(), header_state_buf.size(), 0);

        // Verify byte-for-byte parity between reset+prefill(H) and restore_snapshot(H_snap).
        bool use_snapshot_reset = true;
        {
            for (size_t chk = 0; chk < std::min<size_t>(2, cards.size()); ++chk) {
                std::vector<uint8_t> s_fresh, s_snap;
                sess.reset(0);
                prefill_chunks(sess, header_ids, false);
                prefill_chunks(sess, cards[chk].tokens, false);
                sess.export_dsa_kv_slice(0, H_len, static_cast<int64_t>(cards[chk].tokens.size()), s_fresh, true);

                sess.import_state(0, header_state_buf.data(), header_state_buf.size(), H_len, 0);
                Mistral5Snapshot tmp_snap = sess.make_snapshot(0);
                sess.restore_snapshot(tmp_snap, 0);
                prefill_chunks(sess, cards[chk].tokens, false);
                sess.export_dsa_kv_slice(0, H_len, static_cast<int64_t>(cards[chk].tokens.size()), s_snap, true);

                if (s_fresh != s_snap) {
                    use_snapshot_reset = false;
                    std::printf("[BAKE] Snapshot vs fresh diff at card %zu; falling back to clean prefill/import\n", chk);
                    break;
                }
            }
            if (use_snapshot_reset) {
                std::printf("[BAKE] Verified byte-exact snapshot parity across 2 test cards (fast restore ON).\n");
            }
        }

        if (opts.verify_mtp_slice) {
            std::printf("[VERIFY-MTP-SLICE] Parsing eval suite: %s\n", opts.eval_path.c_str());
            const auto eval_root = json::Value::parse(read_str(opts.eval_path));
            const std::vector<std::string> wanted_ids = {"P0-ENG-01", "P0-AGT-01", "P0-MIX-01"};
            int passed = 0;
            for (const auto &iv : eval_root.find("items")->as_array("items")) {
                const std::string iid = iv.find("id")->as_string("id");
                if (std::find(wanted_ids.begin(), wanted_ids.end(), iid) == wanted_ids.end()) continue;
                const std::string question = iv.find("question")->as_string("question");
                std::vector<std::vector<std::string>> req_groups;
                for (const auto &gv : iv.find("required_groups")->as_array("required_groups")) {
                    req_groups.push_back(str_arr(gv));
                }

                // Bake each card for this eval item using H + card body with use_mtp=true, kv_q8=true.
                std::vector<std::vector<uint8_t>> slices;
                std::vector<int64_t> slice_rows;
                for (const auto &cv : iv.find("cards")->as_array("cards")) {
                    auto cb = build_card_body(tok, cv.find("text")->as_string("text"), pad_tok);
                    sess.import_state(0, header_state_buf.data(), header_state_buf.size(), H_len, 0);
                    prefill_chunks(sess, cb, false);
                    std::vector<uint8_t> sl;
                    sess.export_dsa_kv_slice(0, H_len, static_cast<int64_t>(cb.size()), sl, /*include_mtp=*/true);
                    slices.push_back(std::move(sl));
                    slice_rows.push_back(static_cast<int64_t>(cb.size()));
                }

                // Build suffix: [/SYSTEM_PROMPT][INST]question[/INST][THINK][/THINK]
                std::vector<int32_t> sfx = {sys_close_id, inst_open_id};
                auto qt = encode_plain(tok, question);
                sfx.insert(sfx.end(), qt.begin(), qt.end());
                sfx.push_back(inst_close_id);
                sfx.push_back(think_open_id);
                sfx.push_back(think_close_id);

                // Run full greedy decode (600 toks) via import_state + append_dsa_kv_slice(slice_has_mtp=true).
                sess.import_state(0, header_state_buf.data(), header_state_buf.size(), H_len, 0);
                for (size_t ci = 0; ci < slices.size(); ++ci) {
                    sess.append_dsa_kv_slice(0, slices[ci].data(), slices[ci].size(), slice_rows[ci], true);
                }
                auto logits = prefill_chunks(sess, sfx, true);
                std::vector<int32_t> greedy_toks;
                int32_t next_tok = argmax_token(logits);
                for (int step = 0; step < 600; ++step) {
                    if (next_tok == eos_id || next_tok == inst_open_id) break;
                    greedy_toks.push_back(next_tok);
                    if (step + 1 >= 600) break;
                    next_tok = argmax_token(sess.forward({next_tok}, 1, 0));
                }
                const std::string text = sanitize_utf8(tok.decode(greedy_toks));
                int hits = 0;
                const bool ok = grade_response(text, req_groups, hits);
                std::printf("  [MTP-SLICE %s] grade=%d/%d %s (%zu toks)\n", iid.c_str(), hits,
                            static_cast<int>(req_groups.size()), ok ? "PASS" : "FAIL", greedy_toks.size());
                FAF_CHECK(ok, "Eval item ", iid, " failed under use_mtp=true injected slice!");
                ++passed;

                // Test MTP forward_mtp_top2 + forward_verify + keep_verify speculative loop on first 16 tokens!
                sess.import_state(0, header_state_buf.data(), header_state_buf.size(), H_len, 0);
                for (size_t ci = 0; ci < slices.size(); ++ci) {
                    sess.append_dsa_kv_slice(0, slices[ci].data(), slices[ci].size(), slice_rows[ci], true);
                }
                auto l0 = prefill_chunks(sess, sfx, true);
                int32_t cur = argmax_token(l0);
                std::vector<int32_t> spec_toks;
                int spec_accepted = 0, spec_drafted = 0;
                while (static_cast<int>(spec_toks.size()) < 16 && cur != eos_id && cur != inst_open_id) {
                    auto d0 = sess.forward_mtp_top2(0, cur, 0, 1.0f);
                    FAF_CHECK(!d0.nan && std::isfinite(d0.best_v) && d0.best >= 0 && d0.best < tok.size(),
                              "Invalid MTP step 0 output");
                    auto d1 = sess.forward_mtp_top2(0, d0.best, 1, 1.0f);
                    FAF_CHECK(!d1.nan && std::isfinite(d1.best_v) && d1.best >= 0 && d1.best < tok.size(),
                              "Invalid MTP step 1 output");
                    spec_drafted += 2;
                    std::vector<int32_t> v_ids = {cur, d0.best, d1.best};
                    auto v_logits = sess.forward_verify(v_ids, 3, 0);
                    const int64_t V = static_cast<int64_t>(v_logits.size()) / 3;
                    FAF_CHECK(V == model.dims().vocab, "Unexpected verify vocab stride ", V);
                    auto row_argmax = [&](int r) -> int32_t {
                        const float *p = v_logits.data() + static_cast<size_t>(r) * static_cast<size_t>(V);
                        for (int64_t j = 0; j < V; ++j) FAF_CHECK(std::isfinite(p[j]), "NaN in verify logits");
                        return static_cast<int32_t>(std::max_element(p, p + V) - p);
                    };
                    const int32_t g0 = row_argmax(0);
                    spec_toks.push_back(cur);
                    if (g0 == d0.best) {
                        spec_toks.push_back(d0.best);
                        ++spec_accepted;
                        const int32_t g1 = row_argmax(1);
                        if (g1 == d1.best) {
                            spec_toks.push_back(d1.best);
                            ++spec_accepted;
                            cur = row_argmax(2);
                            sess.keep_verify(0, 3);
                        } else {
                            cur = g1;
                            sess.keep_verify(0, 2);
                        }
                    } else {
                        cur = g0;
                        sess.keep_verify(0, 1);
                    }
                }
                const size_t cmp_n = std::min<size_t>(16, std::min(spec_toks.size(), greedy_toks.size()));
                FAF_CHECK(cmp_n >= 10, "Too few tokens generated in MTP check");
                for (size_t k = 0; k < cmp_n; ++k) {
                    FAF_CHECK(spec_toks[k] == greedy_toks[k], "Speculative MTP mismatch vs greedy at pos ", k,
                              ": got ", spec_toks[k], " want ", greedy_toks[k]);
                }
                std::printf("    [MTP SPEC PARITY %s] %zu/%zu exact tokens, accepted=%d/%d drafts\n", iid.c_str(),
                            cmp_n, cmp_n, spec_accepted, spec_drafted);
            }
            FAF_CHECK(passed == static_cast<int>(wanted_ids.size()), "Only passed ", passed, "/", wanted_ids.size());
            std::printf("[BAKE] --verify-mtp-slice ALL PASSED (%d/%d + MTP spec parity)!\n", passed, passed);
            return 0;
        }

        // Full bake loop!
        {
            std::ofstream clr(opts.progress_log, std::ios::trunc);
        }
        FafEngramHeader hdr_tmpl{};
        hdr_tmpl.flags = kEngramFlagKvQ8 | kEngramFlagHasMtp;
        hdr_tmpl.n_cartridges = static_cast<uint32_t>(rbi.cartridges.size());
        hdr_tmpl.n_cards = static_cast<uint32_t>(cards.size());
        hdr_tmpl.header_tokens = static_cast<uint32_t>(H_len);
        hdr_tmpl.bytes_per_token = static_cast<uint32_t>(bpt);
        hdr_tmpl.n_dsa_layers = static_cast<uint32_t>(model.dims().n_dsa);
        hdr_tmpl.kv_dim = static_cast<uint32_t>(model.dims().kv_dim());
        hdr_tmpl.idx_dim = static_cast<uint32_t>(model.dims().idx_dim);
        hdr_tmpl.sys_close_id = static_cast<uint32_t>(sys_close_id);

        log_progress_line(opts.progress_log, "[BAKE] Starting streaming bake of " + std::to_string(cards.size()) +
                                                 " cards -> " + opts.out_engram);
        FafEngramWriter writer(opts.out_engram, hdr_tmpl, header_ids, meta_json, router_blob,
                               static_cast<uint32_t>(cards.size()));

        sess.import_state(0, header_state_buf.data(), header_state_buf.size(), H_len, 0);
        Mistral5Snapshot work_snap = sess.make_snapshot(0);
        std::vector<uint8_t> slice_buf;
        const auto t_start = std::chrono::steady_clock::now();
        uint64_t baked_toks = 0;

        for (size_t i = 0; i < cards.size(); ++i) {
            if (use_snapshot_reset) {
                sess.restore_snapshot(work_snap, 0);
            } else {
                sess.import_state(0, header_state_buf.data(), header_state_buf.size(), H_len, 0);
            }
            prefill_chunks(sess, cards[i].tokens, false);
            sess.export_dsa_kv_slice(0, H_len, static_cast<int64_t>(cards[i].tokens.size()), slice_buf, true);
            writer.append_card_slice(static_cast<uint32_t>(i), cards[i].cartridge_idx, cards[i].local_id,
                                     static_cast<uint32_t>(cards[i].tokens.size()), 0, slice_buf.data(),
                                     slice_buf.size());
            baked_toks += cards[i].tokens.size();

            const size_t done = i + 1;
            if (done % 500 == 0 || done == cards.size()) {
                const double elapsed_s =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                const double rate = done / std::max(1e-6, elapsed_s);
                const double total_eta_min = (cards.size() / std::max(1e-6, rate)) / 60.0;
                const double rem_eta_min = ((cards.size() - done) / std::max(1e-6, rate)) / 60.0;
                const double gib = writer.current_slices_bytes() / static_cast<double>(1ull << 30);
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "[BAKE %5zu/%zu] toks=%llu slices=%.3f GiB elapsed=%.1fs (%.2f cards/s) eta_rem=%.1f min (total=%.1f min)",
                              done, cards.size(), (unsigned long long)baked_toks, gib, elapsed_s, rate, rem_eta_min,
                              total_eta_min);
                log_progress_line(opts.progress_log, buf);
                if (done == 500 && total_eta_min > 90.0) {
                    FAF_FAIL("Projected total bake ETA ", total_eta_min, " min exceeds 90 min limit");
                }
            }
        }

        const uint64_t written_bytes = writer.finish();
        FAF_CHECK(written_bytes <= kMaxEngramBytes, "Finished engram blob exceeds 35 GiB limit: ", written_bytes);
        log_progress_line(opts.progress_log,
                          "[BAKE] Finished engram blob (" + std::to_string(written_bytes) + " B). Attaching onto " +
                              opts.weights + " -> " + opts.out_faf);
        const uint64_t off = faf_attach_engram(opts.weights, opts.out_engram, opts.out_faf);
        log_progress_line(opts.progress_log,
                          "[BAKE] DONE! Monolithic .faf v7 ready at " + opts.out_faf + " (engram_offset=" +
                              std::to_string(off) + ")");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "faf-bake-engram FAILED: %s\n", e.what());
        return 1;
    }
}
