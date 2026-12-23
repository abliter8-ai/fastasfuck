// Stage-1 unit test verifying:
//   1. CanonicalLexicalTokenizer 100/100 exact parity with Python kittyCart
//   2. FafEngramRouter 0/45 off-domain false triggers + 20/20 Phase-0 routing coverage

#include "common/check.hpp"
#include "formats/engram.hpp"
#include "formats/faf.hpp"
#include "serve/json.hpp"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

using namespace faf;

namespace {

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

}  // namespace

int main(int argc, char **argv) {
    try {
        const std::string inputs_dir = (argc > 1) ? argv[1] : "/work/bake_inputs";
        const auto rm = json::Value::parse(read_str(inputs_dir + "/router_meta.json"));
        const auto ps = json::Value::parse(read_str(inputs_dir + "/parity_suite.json"));

        const auto py_res = str_arr(*rm.find("reserved_words"));
        const auto &cpp_res = CanonicalLexicalTokenizer::reserved_map();
        FAF_CHECK(py_res.size() == cpp_res.size(), "reserved_words count mismatch: ", py_res.size(), " vs ",
                  cpp_res.size());
        for (size_t i = 0; i < py_res.size(); ++i) {
            auto it = cpp_res.find(py_res[i]);
            FAF_CHECK(it != cpp_res.end() && it->second == static_cast<int32_t>(1024 + i),
                      "reserved word mismatch at ", i, ": ", py_res[i]);
        }
        std::printf("[TEST 0] Reserved map parity: PASS (%zu words)\n", py_res.size());

        const auto &vecs = ps.find("tokenizer_vectors")->as_array("tokenizer_vectors");
        for (size_t i = 0; i < vecs.size(); ++i) {
            const std::string &txt = vecs[i].find("text")->as_string("vec.text");
            const auto &want_arr = vecs[i].find("ids")->as_array("vec.ids");
            const auto got = CanonicalLexicalTokenizer::encode(txt);
            FAF_CHECK(got.size() == want_arr.size(), "Token count mismatch on vec ", i, " ('", txt, "'): got ",
                      got.size(), " want ", want_arr.size());
            for (size_t j = 0; j < got.size(); ++j) {
                const int32_t want_id = static_cast<int32_t>(want_arr[j].as_int("id"));
                FAF_CHECK(got[j] == want_id, "Token mismatch on vec ", i, " pos ", j, ": got ", got[j], " want ",
                          want_id, " ('", txt, "')");
            }
        }
        std::printf("[TEST 1] CanonicalLexicalTokenizer parity: %zu/%zu EXACT PASS\n", vecs.size(), vecs.size());

        EngramRouterBuildInput rbi;
        rbi.dict_words = str_arr(*rm.find("dict_words"));
        rbi.stop_words = str_arr(*rm.find("generic_stop_and_stdlib"));
        rbi.compound_words = str_arr(*rm.find("common_compound_words"));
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
            ci.postings_raw = read_bytes(inputs_dir + "/" + cv.find("postings_file")->as_string("postings_file"));
            ci.anchor_vocab = str_arr(*cv.find("anchor_vocab"));
            ci.titles_lower = str_arr(*cv.find("titles_lower"));
            rbi.cartridges.push_back(std::move(ci));
        }

        const auto rblob = build_engram_router_blob(rbi);
        std::printf("[TEST 2] Built FAFRTR01 router blob: %.2f MiB\n", rblob.size() / (1024.0 * 1024.0));

        FafEngramRouter router;
        router.load_from_bytes(rblob);

        const auto *s_val = ps.find("safety_60");
        if (!s_val) s_val = ps.find("safety_45");
        FAF_CHECK(s_val != nullptr, "Expected safety_60 or safety_45 in parity_suite.json");
        const auto &s_arr = s_val->as_array("safety");
        int false_hits = 0;
        for (const auto &sv : s_arr) {
            const std::string &sid = sv.find("id")->as_string("id");
            const std::string &sp = sv.find("prompt")->as_string("prompt");
            const auto hits = router.route(sp, 5, 6144);
            if (!hits.empty()) {
                std::fprintf(stderr, "FALSE TRIGGER [%s]: hit %s rec=%u score=%.3f\n", sid.c_str(),
                             hits[0].slug.c_str(), hits[0].local_rec_id, hits[0].score);
                ++false_hits;
            }
        }
        FAF_CHECK(false_hits == 0, "Safety gate failed: ", false_hits, "/", s_arr.size());
        std::printf("[TEST 3] Off-domain safety gate: 0/%zu PASS\n", s_arr.size());

        std::vector<std::string> gid_to_recid;
        {
            std::ifstream ifs(inputs_dir + "/cards.jsonl");
            std::string line;
            while (std::getline(ifs, line)) {
                if (line.empty()) continue;
                auto row = json::Value::parse(line);
                gid_to_recid.push_back(row.find("cartridge_slug")->as_string("s") + ":" + row.find("id")->as_string("id"));
            }
        }
        const auto &p0 = ps.find("phase0_queries")->as_array("phase0_queries");
        int covered_all = 0;
        for (const auto &qv : p0) {
            const std::string &qid = qv.find("id")->as_string("id");
            const std::string &q = qv.find("question")->as_string("q");
            const auto want = str_arr(*qv.find("expected_cards"));
            const auto hits = router.route(q, 5, 6144);
            std::unordered_set<std::string> got_ids;
            for (const auto &h : hits) got_ids.insert(gid_to_recid.at(h.global_card_id));
            int hit_cnt = 0;
            for (const auto &w : want) {
                if (got_ids.count(w)) ++hit_cnt;
            }
            std::printf("  [P0 ROUTE %s] matched=%d/%zu (top=%s:%.1f)\n", qid.c_str(), hit_cnt, want.size(),
                        hits.empty() ? "NONE" : gid_to_recid[hits[0].global_card_id].c_str(),
                        hits.empty() ? 0.0f : hits[0].score);
            if (hit_cnt == static_cast<int>(want.size())) ++covered_all;
        }
        std::printf("[TEST 4] Phase-0 20-query routing exact coverage: %d/%zu\n", covered_all, p0.size());
        FAF_CHECK(covered_all == static_cast<int>(p0.size()), "Expected 20/20 routing coverage");

        if (const auto *ext = ps.find("extra_7cart_queries")) {
            const auto &earr = ext->as_array("extra_7cart_queries");
            int ext_ok = 0;
            for (const auto &qv : earr) {
                const std::string &qid = qv.find("id")->as_string("id");
                const std::string &q = qv.find("question")->as_string("q");
                const auto want = str_arr(*qv.find("expected_cards"));
                const auto hits = router.route(q, 5, 6144);
                std::unordered_set<std::string> got_ids;
                for (const auto &h : hits) got_ids.insert(gid_to_recid.at(h.global_card_id));
                int hit_cnt = 0;
                for (const auto &w : want) if (got_ids.count(w)) ++hit_cnt;
                std::printf("  [EXT ROUTE %s] matched=%d/%zu (top=%s:%.1f)\n", qid.c_str(), hit_cnt, want.size(),
                            hits.empty() ? "NONE" : gid_to_recid[hits[0].global_card_id].c_str(),
                            hits.empty() ? 0.0f : hits[0].score);
                if (hit_cnt == static_cast<int>(want.size())) ++ext_ok;
            }
            FAF_CHECK(ext_ok == static_cast<int>(earr.size()), "Expected 100% 7-cartridge extra routing");
            std::printf("[TEST 5] Extra 7-cartridge routing coverage: %d/%zu PASS\n", ext_ok, earr.size());
        }

        std::printf("ALL STAGE-1 ENGRAM UNIT TESTS PASSED!\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAILED: %s\n", e.what());
        return 1;
    }
}

