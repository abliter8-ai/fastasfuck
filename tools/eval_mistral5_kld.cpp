// Exact full-vocab PPL & KL(REF || CAND) evaluator for Mistral 5 (.faf) packs.
#include "common/check.hpp"
#include "runtime/mistral5.hpp"
#include "serve/tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace faf;

static std::vector<double> row_log_probs(const float *logits, int64_t V) {
    float mx = -1e30f;
    for (int64_t v = 0; v < V; ++v) mx = std::max(mx, logits[v]);
    double s = 0.0;
    for (int64_t v = 0; v < V; ++v) s += std::exp(static_cast<double>(logits[v] - mx));
    const double lse = static_cast<double>(mx) + std::log(s);
    std::vector<double> lp(static_cast<size_t>(V));
    for (int64_t v = 0; v < V; ++v) lp[static_cast<size_t>(v)] = static_cast<double>(logits[v]) - lse;
    return lp;
}

int main(int argc, char **argv) {
    try {
        std::string weights_path, tekken_path, text_path, dump_ref, cmp_ref;
        int64_t n_tokens = 512, chunk = 16;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
            else if (a == "--tokenizer" && i + 1 < argc) tekken_path = argv[++i];
            else if (a == "--text" && i + 1 < argc) text_path = argv[++i];
            else if (a == "--tokens" && i + 1 < argc) n_tokens = std::stoll(argv[++i]);
            else if (a == "--chunk" && i + 1 < argc) chunk = std::stoll(argv[++i]);
            else if (a == "--dump-ref" && i + 1 < argc) dump_ref = argv[++i];
            else if (a == "--compare-ref" && i + 1 < argc) cmp_ref = argv[++i];
        }
        FAF_CHECK(!weights_path.empty() && !tekken_path.empty(),
                  "Usage: eval_mistral5_kld --weights W.faf --tokenizer tekken.json --text corpus.txt [--tokens 512] [--dump-ref ref.bin | --compare-ref ref.bin]");

        std::vector<int32_t> ids;
        if (!cmp_ref.empty()) {
            FILE *fp = std::fopen(cmp_ref.c_str(), "rb");
            FAF_CHECK(fp != nullptr, "Cannot open ", cmp_ref);
            int64_t hdr[2]{};
            FAF_CHECK(std::fread(hdr, sizeof(int64_t), 2, fp) == 2, "bad header");
            ids.resize(static_cast<size_t>(hdr[0]));
            FAF_CHECK(std::fread(ids.data(), sizeof(int32_t), ids.size(), fp) == ids.size(), "bad ids");
            std::fclose(fp);
        } else {
            FAF_CHECK(!text_path.empty(), "Need --text for --dump-ref");
            std::ifstream ifs(text_path);
            FAF_CHECK(ifs.is_open(), "Cannot open ", text_path);
            std::stringstream ss;
            ss << ifs.rdbuf();
            Tokenizer tok(tekken_path);
            ids = {1};  // BOS
            auto enc = tok.encode(ss.str());
            ids.insert(ids.end(), enc.begin(), enc.end());
            if (static_cast<int64_t>(ids.size()) > n_tokens + 1) ids.resize(static_cast<size_t>(n_tokens + 1));
        }

        const int64_t n_eval = static_cast<int64_t>(ids.size()) - 1;
        Mistral5Model model(weights_path, kernels::Act::BF16);
        const int64_t V = model.dims().vocab;
        Mistral5Session sess(model, /*capacity=*/n_eval + 128, /*max_chunk=*/chunk, /*n_seqs=*/1);
        sess.set_precision(kernels::AttnPrecision::Exact, kernels::GdpPrecision::Exact);

        FILE *f_out = nullptr;
        FILE *f_in = nullptr;
        if (!dump_ref.empty()) {
            f_out = std::fopen(dump_ref.c_str(), "wb");
            FAF_CHECK(f_out != nullptr, "Cannot write ", dump_ref);
            int64_t hdr[2] = {static_cast<int64_t>(ids.size()), V};
            std::fwrite(hdr, sizeof(int64_t), 2, f_out);
            std::fwrite(ids.data(), sizeof(int32_t), ids.size(), f_out);
        } else if (!cmp_ref.empty()) {
            f_in = std::fopen(cmp_ref.c_str(), "rb");
            int64_t hdr[2]{};
            FAF_CHECK(std::fread(hdr, sizeof(int64_t), 2, f_in) == 2, "hdr");
            FAF_CHECK(hdr[0] == static_cast<int64_t>(ids.size()) && hdr[1] == V, "vocab mismatch");
            std::fseek(f_in, static_cast<long>(ids.size() * sizeof(int32_t)), SEEK_CUR);
        }

        std::vector<float> ref_row(static_cast<size_t>(V));
        std::vector<float> cand_f32(static_cast<size_t>(V));
        std::vector<double> kls;
        kls.reserve(static_cast<size_t>(n_eval));
        double nll_cand = 0.0, nll_ref = 0.0;
        int64_t top1_agree = 0;

        for (int64_t p = 0; p < n_eval; p += chunk) {
            int64_t n = std::min(chunk, n_eval - p);
            std::vector<int32_t> seg(ids.begin() + p, ids.begin() + p + n);
            auto logits = sess.forward(seg, /*n_logits=*/n, /*seq=*/0);
            FAF_CHECK(static_cast<int64_t>(logits.size()) == n * V, "logits size mismatch");
            for (int64_t r = 0; r < n; ++r) {
                const float *row = logits.data() + r * V;
                auto lp_c = row_log_probs(row, V);
                int32_t target = ids[static_cast<size_t>(p + r + 1)];
                nll_cand += -lp_c[static_cast<size_t>(target)];

                if (f_out) {
                    for (int64_t v = 0; v < V; ++v) cand_f32[static_cast<size_t>(v)] = static_cast<float>(lp_c[static_cast<size_t>(v)]);
                    std::fwrite(cand_f32.data(), sizeof(float), static_cast<size_t>(V), f_out);
                }
                if (f_in) {
                    FAF_CHECK(std::fread(ref_row.data(), sizeof(float), static_cast<size_t>(V), f_in) == static_cast<size_t>(V), "short read");
                    nll_ref += -static_cast<double>(ref_row[static_cast<size_t>(target)]);
                    double kl = 0.0;
                    int64_t arg_r = 0, arg_c = 0;
                    float best_r = ref_row[0];
                    double best_c = lp_c[0];
                    for (int64_t v = 0; v < V; ++v) {
                        double lr = static_cast<double>(ref_row[static_cast<size_t>(v)]);
                        double lc = lp_c[static_cast<size_t>(v)];
                        if (ref_row[static_cast<size_t>(v)] > best_r) { best_r = ref_row[static_cast<size_t>(v)]; arg_r = v; }
                        if (lc > best_c) { best_c = lc; arg_c = v; }
                        double pr = std::exp(lr);
                        if (pr > 0.0) kl += pr * (lr - lc);
                    }
                    if (arg_r == arg_c) ++top1_agree;
                    kls.push_back(kl);
                }
            }
        }

        if (f_out) std::fclose(f_out);
        if (f_in) std::fclose(f_in);

        const double mean_nll_c = nll_cand / static_cast<double>(n_eval);
        std::cout << std::fixed << std::setprecision(6);
        std::cout << "weights=" << weights_path << " tokens=" << n_eval
                  << " NLL=" << mean_nll_c << " PPL=" << std::exp(mean_nll_c) << std::endl;
        if (!kls.empty()) {
            double kl_sum = 0.0, kl_max = 0.0;
            for (double v : kls) { kl_sum += v; kl_max = std::max(kl_max, v); }
            std::sort(kls.begin(), kls.end());
            double mean_kl = kl_sum / static_cast<double>(kls.size());
            double med_kl = kls[kls.size() / 2];
            double p95_kl = kls[static_cast<size_t>(0.95 * static_cast<double>(kls.size() - 1))];
            double mean_nll_r = nll_ref / static_cast<double>(n_eval);
            std::cout << "REF_NLL=" << mean_nll_r << " REF_PPL=" << std::exp(mean_nll_r)
                      << " dPPL=" << (std::exp(mean_nll_c) - std::exp(mean_nll_r)) << std::endl;
            std::cout << "KL(REF||CAND): mean=" << mean_kl << " median=" << med_kl
                      << " p95=" << p95_kl << " max=" << kl_max
                      << " top1_agree=" << top1_agree << "/" << n_eval
                      << " (" << std::setprecision(2) << (100.0 * (double)top1_agree / (double)n_eval) << "%)" << std::endl;
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
