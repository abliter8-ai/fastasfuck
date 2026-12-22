// Prints a faf file's metadata and tensor index (formats/faf.hpp); --verify re-hashes every
// component. Usage: inspect_faf FILE [--verify] [--threads N]

#include "common/args.hpp"
#include "formats/engram.hpp"
#include "formats/faf.hpp"

#include <cstdio>
#include <exception>
#include <map>
#include <string>
#include <thread>

using namespace faf;

namespace {

int run(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s FILE [--verify] [--threads N]\n", argv[0]);
        return 2;
    }
    bool verify = false;
    int threads = (int)std::max(1u, std::thread::hardware_concurrency());
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--verify") verify = true;
        else if (a == "--threads" && i + 1 < argc) threads = (int)parse_int(argv[++i], "--threads", 1, 1024);
        else FAF_CHECK(false, "unknown argument '", a, "'");
    }
    const FafFile f(argv[1]);
    std::printf("%s: faf v%u, %llu bytes (weights_end=%llu), data at %llu\n", f.path().c_str(), f.version(),
                (unsigned long long)f.file_bytes(), (unsigned long long)f.weights_end(),
                (unsigned long long)f.data_offset());
    std::printf("  %-20s %s\n", "layout_summary", f.summarize_layout().c_str());
    for (const auto &[k, v] : f.meta()) std::printf("  %-20s %s\n", k.c_str(), v.c_str());
    std::map<std::string, std::pair<int, uint64_t>> by_enc;
    for (const FafTensor &t : f.tensors()) {
        std::string shape;
        for (int64_t d : t.shape) shape += (shape.empty() ? "" : " x ") + std::to_string(d);
        std::printf("  %-14s %-24s %12llu B  %s%s\n", faf_encoding_name(t.encoding), ("[" + shape + "]").c_str(),
                    (unsigned long long)t.bytes(), t.name.c_str(),
                    t.parts.empty() ? "" : ("  (" + std::to_string(t.parts.size()) + " parts)").c_str());
        auto &e = by_enc[faf_encoding_name(t.encoding)];
        e.first += 1, e.second += t.bytes();
    }
    for (const auto &[enc, e] : by_enc)
        std::printf("%-14s %5d tensors %8.2f GiB\n", enc.c_str(), e.first, (double)e.second / (1ull << 30));
    if (f.has_engram()) {
        FafEngramStore es;
        es.open(f.path(), f.engram_offset(), f.engram_bytes());
        const auto &eh = es.header();
        uint64_t total_toks = 0;
        for (uint32_t r : es.card_rows()) total_toks += r;
        std::printf("engram_tail: FAFENGRM v%u at %llu (%llu bytes, %.2f GiB), cartridges=%u, cards=%u, tokens=%llu, kv_q8=%u, mtp=%u, %u B/tok\n",
                    eh.version, (unsigned long long)f.engram_offset(), (unsigned long long)f.engram_bytes(),
                    (double)f.engram_bytes() / (1ull << 30), eh.n_cartridges, eh.n_cards, (unsigned long long)total_toks,
                    (eh.flags & kEngramFlagKvQ8) ? 1u : 0u, (eh.flags & kEngramFlagHasMtp) ? 1u : 0u, eh.bytes_per_token);
        for (const auto &ci : es.router().cartridges()) {
            std::printf("  cart %-14s cards=%5u (start=%5u) postings=%8llu anchors=%5zu tau=%.2f\n",
                        ci.slug.c_str(), ci.card_count, ci.card_start, (unsigned long long)ci.postings_count,
                        ci.anchor_count, ci.tau_activate);
        }
    }
    if (verify) {
        f.verify_hashes(threads);
        std::printf("verify: all %zu tensors' component hashes match\n", f.tensors().size());
        if (f.has_engram()) {
            f.verify_engram_hash();
            std::printf("verify: embedded engram blob hash matches\n");
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "inspect_faf: %s\n", e.what());
        return 1;
    }
}
