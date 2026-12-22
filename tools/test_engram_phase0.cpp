// Phase-0 Scientific Gate for IP-601 (Baked Engram Memory on Mistral 5 / NemoChonk).
// Tests whether NoPE 8-layer Sparse-MQA (DSA) KV+k_idx slices injected directly without
// regenerating the 32 recurrent GDP blocks preserve factual recall, multi-card composition,
// and bit-identical untriggered baseline behavior.

#include "common/check.hpp"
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
    std::string eval_path = "/work/phase0_eval.json";
    std::string out_path = "/work/phase0_receipt.json";
    bool kv_q8 = true;
    int max_tokens = 220;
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
        else if (a == "--eval") o.eval_path = need_val("--eval");
        else if (a == "--out") o.out_path = need_val("--out");
        else if (a == "--kv-q8") o.kv_q8 = (std::stoi(need_val("--kv-q8")) != 0);
        else if (a == "--max-tokens") o.max_tokens = std::stoi(need_val("--max-tokens"));
        else FAF_FAIL("Unknown option: ", a);
    }
    return o;
}

std::string read_file_str(const std::string &path) {
    std::ifstream ifs(path, std::ios::binary);
    FAF_CHECK(ifs.is_open(), "Failed to open file: ", path);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

std::string sanitize_utf8(std::string s) {
    while (!s.empty() && !json::valid_utf8(s)) {
        s.pop_back();
    }
    if (!json::valid_utf8(s)) return "[invalid utf8]";
    return s;
}

std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back(static_cast<char>(std::tolower(c)));
    return out;
}

std::vector<int32_t> encode_plain(const Tokenizer &tok, const std::string &text) {
    if (text.empty()) return {};
    return tok.encode(text, {{0, text.size()}});
}

void pad_to_mult32(std::vector<int32_t> &ids, int32_t pad_tok) {
    while (ids.size() % 32 != 0) ids.push_back(pad_tok);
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
    return static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

struct GenResult {
    std::string text;
    std::vector<int32_t> tokens;
    std::vector<float> first_logits;
    int32_t first_top1 = -1;
    double decode_ms = 0.0;
};

GenResult greedy_generate(Mistral5Session &sess, const Tokenizer &tok, const std::vector<float> &first_logits,
                          int32_t eos_id, int32_t inst_open_id, int max_tokens) {
    GenResult res;
    res.first_logits = first_logits;
    int32_t next_tok = argmax_token(first_logits);
    res.first_top1 = next_tok;

    const auto t0 = std::chrono::steady_clock::now();
    for (int step = 0; step < max_tokens; ++step) {
        if (next_tok == eos_id || next_tok == inst_open_id) break;
        res.tokens.push_back(next_tok);
        if (step + 1 >= max_tokens) break;
        auto next_logits = sess.forward({next_tok}, 1, /*seq=*/0);
        next_tok = argmax_token(next_logits);
    }
    res.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    res.text = sanitize_utf8(tok.decode(res.tokens));
    return res;
}

struct GradeResult {
    bool pass = false;
    int groups_hit = 0;
    int groups_total = 0;
    double recall = 0.0;
    std::vector<bool> per_group;
};

GradeResult grade_response(const std::string &response, const std::vector<std::vector<std::string>> &req_groups) {
    const std::string lower = to_lower_ascii(response);
    GradeResult g;
    g.groups_total = static_cast<int>(req_groups.size());
    for (const auto &grp : req_groups) {
        bool hit = false;
        for (const auto &pat : grp) {
            if (lower.find(to_lower_ascii(pat)) != std::string::npos) {
                hit = true;
                break;
            }
        }
        g.per_group.push_back(hit);
        if (hit) ++g.groups_hit;
    }
    g.pass = (g.groups_hit == g.groups_total);
    g.recall = (g.groups_total > 0) ? (static_cast<double>(g.groups_hit) / g.groups_total) : 1.0;
    return g;
}

struct CardData {
    std::string id;
    std::string title;
    std::string text;
};

struct EvalItem {
    std::string id;
    std::string domain;
    std::vector<CardData> cards;
    std::string question;
    std::vector<std::vector<std::string>> required_groups;
};

struct ArmSummary {
    int passed = 0;
    int total = 0;
    double recall_sum = 0.0;
    double prefill_or_inject_ms_sum = 0.0;
    double slice_bytes_sum = 0.0;
    int slice_tokens_sum = 0;
};

void accumulate(ArmSummary &s, const GradeResult &g, double ms, size_t slice_bytes = 0, int slice_toks = 0) {
    s.total += 1;
    if (g.pass) s.passed += 1;
    s.recall_sum += g.recall;
    s.prefill_or_inject_ms_sum += ms;
    s.slice_bytes_sum += static_cast<double>(slice_bytes);
    s.slice_tokens_sum += slice_toks;
}

json::Value make_arm_json(const GradeResult &g, const GenResult &gen, double ms, size_t slice_bytes = 0,
                          int slice_toks = 0) {
    auto obj = json::Value::object();
    obj.set("pass", json::Value::boolean(g.pass));
    obj.set("groups_hit", json::Value::integer(g.groups_hit));
    obj.set("groups_total", json::Value::integer(g.groups_total));
    obj.set("recall", json::Value::number(g.recall));
    obj.set("setup_ms", json::Value::number(ms));
    obj.set("decode_ms", json::Value::number(gen.decode_ms));
    obj.set("gen_tokens", json::Value::integer(static_cast<int64_t>(gen.tokens.size())));
    if (slice_toks > 0) {
        obj.set("slice_tokens", json::Value::integer(slice_toks));
        obj.set("slice_bytes", json::Value::integer(static_cast<int64_t>(slice_bytes)));
    }
    obj.set("response", json::Value::string(gen.text));
    return obj;
}

json::Value make_summary_json(const ArmSummary &s) {
    auto obj = json::Value::object();
    obj.set("passed", json::Value::integer(s.passed));
    obj.set("total", json::Value::integer(s.total));
    const double pass_rate = (s.total > 0) ? (static_cast<double>(s.passed) / s.total) : 0.0;
    const double mean_recall = (s.total > 0) ? (s.recall_sum / s.total) : 0.0;
    const double mean_ms = (s.total > 0) ? (s.prefill_or_inject_ms_sum / s.total) : 0.0;
    obj.set("pass_rate", json::Value::number(pass_rate));
    obj.set("mean_recall", json::Value::number(mean_recall));
    obj.set("mean_setup_ms", json::Value::number(mean_ms));
    if (s.slice_tokens_sum > 0) {
        obj.set("total_slice_bytes", json::Value::number(s.slice_bytes_sum));
        obj.set("total_slice_tokens", json::Value::integer(s.slice_tokens_sum));
        obj.set("bytes_per_token", json::Value::number(s.slice_bytes_sum / s.slice_tokens_sum));
    }
    return obj;
}

}  // namespace

int main(int argc, char **argv) {
    try {
        const CliOpts opts = parse_cli(argc, argv);

        std::printf("[PHASE0] Loading tokenizer: %s\n", opts.tokenizer.c_str());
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
        FAF_CHECK(nl_toks.size() == 1, "Expected single-token newline, got ", nl_toks.size());
        const int32_t pad_tok = nl_toks[0];

        std::printf("[PHASE0] Parsing eval JSON: %s\n", opts.eval_path.c_str());
        const json::Value eval_root = json::Value::parse(read_file_str(opts.eval_path));
        std::vector<EvalItem> items;
        for (const auto &iv : eval_root.find("items")->as_array("items")) {
            EvalItem it;
            it.id = iv.find("id")->as_string("item.id");
            it.domain = iv.find("domain")->as_string("item.domain");
            it.question = iv.find("question")->as_string("item.question");
            for (const auto &cv : iv.find("cards")->as_array("item.cards")) {
                CardData cd;
                cd.id = cv.find("id")->as_string("card.id");
                cd.title = cv.find("title")->as_string("card.title");
                cd.text = cv.find("text")->as_string("card.text");
                it.cards.push_back(std::move(cd));
            }
            for (const auto &gv : iv.find("required_groups")->as_array("item.required_groups")) {
                std::vector<std::string> grp;
                for (const auto &pv : gv.as_array("group")) grp.push_back(pv.as_string("pat"));
                it.required_groups.push_back(std::move(grp));
            }
            items.push_back(std::move(it));
        }
        std::vector<std::pair<std::string, std::string>> off_items;
        for (const auto &ov : eval_root.find("off_domain")->as_array("off_domain")) {
            off_items.emplace_back(ov.find("id")->as_string("off.id"),
                                   ov.find("question")->as_string("off.question"));
        }

        std::printf("[PHASE0] Loading Mistral5 model: %s (kv_q8=%d)\n", opts.weights.c_str(), opts.kv_q8 ? 1 : 0);
        Mistral5Model model(opts.weights, kernels::Act::BF16, /*allow_truncated=*/false);
        Mistral5Session sess(model, /*capacity=*/8192, /*max_chunk=*/512, /*n_seqs=*/1,
                             /*use_mtp=*/false, /*pool_capacity=*/0, /*kv_q8=*/opts.kv_q8);

        // Build shared header H for Arm B / C2 / D.
        const std::string header_text = "Verified domain reference notes follow. Use them verbatim when answering.\n\n";
        std::vector<int32_t> header_ids = {bos_id, sys_open_id};
        {
            auto ht = encode_plain(tok, header_text);
            header_ids.insert(header_ids.end(), ht.begin(), ht.end());
        }
        pad_to_mult32(header_ids, pad_tok);
        const int64_t H_len = static_cast<int64_t>(header_ids.size());

        auto make_stock_prompt = [&](const std::string &q) {
            std::vector<int32_t> ids = {bos_id, inst_open_id};
            auto qt = encode_plain(tok, q);
            ids.insert(ids.end(), qt.begin(), qt.end());
            ids.push_back(inst_close_id);
            ids.push_back(think_open_id);
            ids.push_back(think_close_id);
            return ids;
        };

        auto make_after_sys_prompt = [&](const std::string &q, bool close_sys) {
            std::vector<int32_t> ids;
            if (close_sys) ids.push_back(sys_close_id);
            ids.push_back(inst_open_id);
            auto qt = encode_plain(tok, q);
            ids.insert(ids.end(), qt.begin(), qt.end());
            ids.push_back(inst_close_id);
            ids.push_back(think_open_id);
            ids.push_back(think_close_id);
            return ids;
        };

        auto make_card_body = [&](const std::string &text) {
            auto ids = encode_plain(tok, text + "\n\n");
            pad_to_mult32(ids, pad_tok);
            return ids;
        };

        // Warmup 1 token + off-domain BEFORE baseline runs.
        std::printf("[PHASE0] Running BEFORE off-domain baselines (%zu queries)...\n", off_items.size());
        std::vector<GenResult> off_before;
        for (const auto &[oid, oq] : off_items) {
            sess.reset(0);
            auto p = make_stock_prompt(oq);
            auto logits = prefill_chunks(sess, p, true);
            auto gen = greedy_generate(sess, tok, logits, eos_id, inst_open_id, opts.max_tokens);
            std::printf("  [OFF BEFORE %s] top1=%d gen_toks=%zu\n", oid.c_str(), gen.first_top1, gen.tokens.size());
            off_before.push_back(std::move(gen));
        }

        ArmSummary sum_A, sum_B, sum_C1, sum_C2, sum_D, sum_D_rev;
        ArmSummary sum_single_A, sum_single_B, sum_mix_A, sum_mix_B;
        auto items_json = json::Value::array();

        for (size_t idx = 0; idx < items.size(); ++idx) {
            const auto &it = items[idx];
            std::printf("[PHASE0 %zu/%zu] %s (%s, %zu card(s))\n", idx + 1, items.size(), it.id.c_str(),
                        it.domain.c_str(), it.cards.size());

            auto item_obj = json::Value::object();
            item_obj.set("id", json::Value::string(it.id));
            item_obj.set("domain", json::Value::string(it.domain));
            item_obj.set("num_cards", json::Value::integer(static_cast<int64_t>(it.cards.size())));

            // Arm A: Stock Baseline
            double ms_A = 0.0;
            GenResult gen_A;
            {
                sess.reset(0);
                const auto t0 = std::chrono::steady_clock::now();
                auto p = make_stock_prompt(it.question);
                auto logits = prefill_chunks(sess, p, true);
                ms_A = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                gen_A = greedy_generate(sess, tok, logits, eos_id, inst_open_id, opts.max_tokens);
            }
            const auto gr_A = grade_response(gen_A.text, it.required_groups);
            accumulate(sum_A, gr_A, ms_A);
            if (it.cards.size() == 1) accumulate(sum_single_A, gr_A, ms_A);
            else accumulate(sum_mix_A, gr_A, ms_A);
            item_obj.set("arm_A", make_arm_json(gr_A, gen_A, ms_A));

            // Prepare padded card body tokens for B / C2 / D.
            std::vector<std::vector<int32_t>> card_bodies;
            for (const auto &c : it.cards) card_bodies.push_back(make_card_body(c.text));

            // Arm B: Full 40L Prefix Oracle
            double ms_B = 0.0;
            GenResult gen_B;
            {
                sess.reset(0);
                std::vector<int32_t> full_ids = header_ids;
                for (const auto &cb : card_bodies) full_ids.insert(full_ids.end(), cb.begin(), cb.end());
                auto sfx = make_after_sys_prompt(it.question, /*close_sys=*/true);
                full_ids.insert(full_ids.end(), sfx.begin(), sfx.end());
                const auto t0 = std::chrono::steady_clock::now();
                auto logits = prefill_chunks(sess, full_ids, true);
                ms_B = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                gen_B = greedy_generate(sess, tok, logits, eos_id, inst_open_id, opts.max_tokens);
            }
            const auto gr_B = grade_response(gen_B.text, it.required_groups);
            accumulate(sum_B, gr_B, ms_B);
            if (it.cards.size() == 1) accumulate(sum_single_B, gr_B, ms_B);
            else accumulate(sum_mix_B, gr_B, ms_B);
            item_obj.set("arm_B", make_arm_json(gr_B, gen_B, ms_B));

            if (it.cards.size() == 1) {
                // Arm C1: Pure zero-GDP 8L DSA KV+k_idx slice
                std::vector<int32_t> c1_toks = {bos_id, sys_open_id};
                {
                    auto ct = encode_plain(tok, it.cards[0].text);
                    c1_toks.insert(c1_toks.end(), ct.begin(), ct.end());
                }
                c1_toks.push_back(sys_close_id);
                pad_to_mult32(c1_toks, pad_tok);
                const int64_t c1_len = static_cast<int64_t>(c1_toks.size());

                std::vector<uint8_t> c1_slice;
                sess.reset(0);
                prefill_chunks(sess, c1_toks, false);
                sess.export_dsa_kv_slice(0, 0, c1_len, c1_slice);

                double ms_C1 = 0.0;
                GenResult gen_C1;
                {
                    sess.reset(0);  // GDP states zero!
                    const auto t0 = std::chrono::steady_clock::now();
                    sess.append_dsa_kv_slice(0, c1_slice.data(), c1_slice.size(), c1_len);
                    auto sfx = make_after_sys_prompt(it.question, /*close_sys=*/false);
                    auto logits = prefill_chunks(sess, sfx, true);
                    ms_C1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    gen_C1 = greedy_generate(sess, tok, logits, eos_id, inst_open_id, opts.max_tokens);
                }
                const auto gr_C1 = grade_response(gen_C1.text, it.required_groups);
                accumulate(sum_C1, gr_C1, ms_C1, c1_slice.size(), static_cast<int>(c1_len));
                item_obj.set("arm_C1", make_arm_json(gr_C1, gen_C1, ms_C1, c1_slice.size(), static_cast<int>(c1_len)));

                // Arm C2: Shared Header H (40L GDP+DSA) + 8L DSA card slice
                const int64_t c2_len = static_cast<int64_t>(card_bodies[0].size());
                std::vector<uint8_t> c2_slice;
                sess.reset(0);
                prefill_chunks(sess, header_ids, false);
                prefill_chunks(sess, card_bodies[0], false);
                sess.export_dsa_kv_slice(0, H_len, c2_len, c2_slice);

                double ms_C2 = 0.0;
                GenResult gen_C2;
                {
                    sess.reset(0);
                    const auto t0 = std::chrono::steady_clock::now();
                    prefill_chunks(sess, header_ids, false);
                    sess.append_dsa_kv_slice(0, c2_slice.data(), c2_slice.size(), c2_len);
                    auto sfx = make_after_sys_prompt(it.question, /*close_sys=*/true);
                    auto logits = prefill_chunks(sess, sfx, true);
                    ms_C2 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    gen_C2 = greedy_generate(sess, tok, logits, eos_id, inst_open_id, opts.max_tokens);
                }
                const auto gr_C2 = grade_response(gen_C2.text, it.required_groups);
                accumulate(sum_C2, gr_C2, ms_C2, c2_slice.size(), static_cast<int>(c2_len));
                item_obj.set("arm_C2", make_arm_json(gr_C2, gen_C2, ms_C2, c2_slice.size(), static_cast<int>(c2_len)));

                std::printf("  A=%d/%d B=%d/%d C1=%d/%d C2=%d/%d (slice=%zuB / %lld tok)\n",
                            gr_A.groups_hit, gr_A.groups_total, gr_B.groups_hit, gr_B.groups_total,
                            gr_C1.groups_hit, gr_C1.groups_total, gr_C2.groups_hit, gr_C2.groups_total,
                            c2_slice.size(), static_cast<long long>(c2_len));
            } else {
                // Multi-card Arm D & Arm D_rev (extract each card independently after H)
                FAF_CHECK(it.cards.size() == 2, "Expected 2 cards for multi-card item ", it.id);
                std::vector<std::vector<uint8_t>> slices(2);
                std::vector<int64_t> lens(2);
                for (size_t ci = 0; ci < 2; ++ci) {
                    lens[ci] = static_cast<int64_t>(card_bodies[ci].size());
                    sess.reset(0);
                    prefill_chunks(sess, header_ids, false);
                    prefill_chunks(sess, card_bodies[ci], false);
                    sess.export_dsa_kv_slice(0, H_len, lens[ci], slices[ci]);
                }

                auto run_concat = [&](size_t first_idx, size_t second_idx, double &out_ms, GenResult &out_gen) {
                    sess.reset(0);
                    const auto t0 = std::chrono::steady_clock::now();
                    prefill_chunks(sess, header_ids, false);
                    sess.append_dsa_kv_slice(0, slices[first_idx].data(), slices[first_idx].size(), lens[first_idx]);
                    sess.append_dsa_kv_slice(0, slices[second_idx].data(), slices[second_idx].size(), lens[second_idx]);
                    auto sfx = make_after_sys_prompt(it.question, /*close_sys=*/true);
                    auto logits = prefill_chunks(sess, sfx, true);
                    out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    out_gen = greedy_generate(sess, tok, logits, eos_id, inst_open_id, opts.max_tokens);
                };

                double ms_D = 0.0, ms_Dr = 0.0;
                GenResult gen_D, gen_Dr;
                run_concat(0, 1, ms_D, gen_D);
                run_concat(1, 0, ms_Dr, gen_Dr);

                const size_t tot_bytes = slices[0].size() + slices[1].size();
                const int tot_toks = static_cast<int>(lens[0] + lens[1]);
                const auto gr_D = grade_response(gen_D.text, it.required_groups);
                const auto gr_Dr = grade_response(gen_Dr.text, it.required_groups);
                accumulate(sum_D, gr_D, ms_D, tot_bytes, tot_toks);
                accumulate(sum_D_rev, gr_Dr, ms_Dr, tot_bytes, tot_toks);
                item_obj.set("arm_D", make_arm_json(gr_D, gen_D, ms_D, tot_bytes, tot_toks));
                item_obj.set("arm_D_rev", make_arm_json(gr_Dr, gen_Dr, ms_Dr, tot_bytes, tot_toks));

                std::printf("  A=%d/%d B=%d/%d D=%d/%d D_rev=%d/%d (sum_slice=%zuB / %d tok)\n",
                            gr_A.groups_hit, gr_A.groups_total, gr_B.groups_hit, gr_B.groups_total,
                            gr_D.groups_hit, gr_D.groups_total, gr_Dr.groups_hit, gr_Dr.groups_total,
                            tot_bytes, tot_toks);
            }

            items_json.push(std::move(item_obj));
        }

        // Off-domain AFTER check: verify bit-identity vs BEFORE runs
        std::printf("[PHASE0] Running AFTER off-domain bit-identity checks...\n");
        bool all_bit_identical = true;
        auto off_json = json::Value::array();
        for (size_t i = 0; i < off_items.size(); ++i) {
            const auto &[oid, oq] = off_items[i];
            sess.reset(0);
            auto p = make_stock_prompt(oq);
            auto logits = prefill_chunks(sess, p, true);
            auto after = greedy_generate(sess, tok, logits, eos_id, inst_open_id, opts.max_tokens);
            const auto &before = off_before[i];

            float max_abs_diff = 0.0f;
            FAF_CHECK(before.first_logits.size() == after.first_logits.size(), "logits size mismatch");
            for (size_t j = 0; j < before.first_logits.size(); ++j) {
                max_abs_diff = std::max(max_abs_diff, std::abs(before.first_logits[j] - after.first_logits[j]));
            }
            const bool tokens_exact = (before.tokens == after.tokens);
            const bool logits_exact = (max_abs_diff == 0.0f);
            if (!tokens_exact || !logits_exact) all_bit_identical = false;

            std::printf("  [OFF %s] tokens_exact=%s max_abs_diff=%.3e\n", oid.c_str(),
                        tokens_exact ? "true" : "FALSE", max_abs_diff);
            auto oo = json::Value::object();
            oo.set("id", json::Value::string(oid));
            oo.set("tokens_exact", json::Value::boolean(tokens_exact));
            oo.set("logits_max_abs_diff", json::Value::number(static_cast<double>(max_abs_diff)));
            oo.set("before_tokens", json::Value::integer(static_cast<int64_t>(before.tokens.size())));
            oo.set("after_tokens", json::Value::integer(static_cast<int64_t>(after.tokens.size())));
            oo.set("response_prefix", json::Value::string(after.text.substr(0, 200)));
            off_json.push(std::move(oo));
        }

        // Assemble final JSON receipt
        auto root = json::Value::object();
        root.set("weights", json::Value::string(opts.weights));
        root.set("kv_q8", json::Value::boolean(opts.kv_q8));
        root.set("header_tokens", json::Value::integer(H_len));
        root.set("bit_identity_pass", json::Value::boolean(all_bit_identical));

        auto summary = json::Value::object();
        summary.set("all_arm_A", make_summary_json(sum_A));
        summary.set("all_arm_B", make_summary_json(sum_B));
        summary.set("single_arm_A", make_summary_json(sum_single_A));
        summary.set("single_arm_B", make_summary_json(sum_single_B));
        summary.set("single_arm_C1", make_summary_json(sum_C1));
        summary.set("single_arm_C2", make_summary_json(sum_C2));
        summary.set("mix_arm_A", make_summary_json(sum_mix_A));
        summary.set("mix_arm_B", make_summary_json(sum_mix_B));
        summary.set("mix_arm_D", make_summary_json(sum_D));
        summary.set("mix_arm_D_rev", make_summary_json(sum_D_rev));
        root.set("summary", std::move(summary));
        root.set("items", std::move(items_json));
        root.set("off_domain", std::move(off_json));

        {
            std::ofstream ofs(opts.out_path, std::ios::binary);
            FAF_CHECK(ofs.is_open(), "Failed to open output receipt: ", opts.out_path);
            ofs << root.dump() << "\n";
        }

        std::printf("\n=== PHASE-0 SCORECARD (kv_q8=%d) ===\n", opts.kv_q8 ? 1 : 0);
        std::printf("Single (16): A=%d/%d (%.1f%% rec) | B=%d/%d (%.1f%%) | C1=%d/%d (%.1f%%) | C2=%d/%d (%.1f%%)\n",
                    sum_single_A.passed, sum_single_A.total, 100.0 * sum_single_A.recall_sum / sum_single_A.total,
                    sum_single_B.passed, sum_single_B.total, 100.0 * sum_single_B.recall_sum / sum_single_B.total,
                    sum_C1.passed, sum_C1.total, 100.0 * sum_C1.recall_sum / sum_C1.total,
                    sum_C2.passed, sum_C2.total, 100.0 * sum_C2.recall_sum / sum_C2.total);
        std::printf("Multi  (4) : A=%d/%d (%.1f%% rec) | B=%d/%d (%.1f%%) | D=%d/%d (%.1f%%) | D_rev=%d/%d (%.1f%%)\n",
                    sum_mix_A.passed, sum_mix_A.total, 100.0 * sum_mix_A.recall_sum / sum_mix_A.total,
                    sum_mix_B.passed, sum_mix_B.total, 100.0 * sum_mix_B.recall_sum / sum_mix_B.total,
                    sum_D.passed, sum_D.total, 100.0 * sum_D.recall_sum / sum_D.total,
                    sum_D_rev.passed, sum_D_rev.total, 100.0 * sum_D_rev.recall_sum / sum_D_rev.total);
        std::printf("Off-domain bit-identity: %s\n", all_bit_identical ? "PASS" : "FAIL");
        if (sum_C2.slice_tokens_sum > 0) {
            std::printf("C2 slice bytes/tok: %.1f B/tok (total %d tok)\n",
                        sum_C2.slice_bytes_sum / sum_C2.slice_tokens_sum, sum_C2.slice_tokens_sum);
        }
        std::printf("Receipt saved to: %s\n", opts.out_path.c_str());

        FAF_CHECK(all_bit_identical, "Off-domain bit-identity FAILED!");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAILED: %s\n", e.what());
        return 1;
    }
}

