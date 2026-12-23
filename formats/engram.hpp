#pragma once

// Disk-resident baked engram memory (`FAFENGRM` v1) + Two-Stage Lexical Router (`FAFRTR01`)
// for monolithic `.faf v7` model files.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace faf {

inline constexpr char kEngramMagic[8] = {'F', 'A', 'F', 'E', 'N', 'G', 'R', 'M'};
inline constexpr char kRouterMagic[8] = {'F', 'A', 'F', 'R', 'T', 'R', '0', '1'};
inline constexpr uint32_t kEngramVersion = 1;
inline constexpr size_t kEngramSliceAlign = 4096;

inline constexpr uint32_t kEngramFlagKvQ8 = 1u << 0;
inline constexpr uint32_t kEngramFlagHasMtp = 1u << 1;

struct FafEngramHeader {
    char magic[8];
    uint32_t version = 1;
    uint32_t flags = 0;
    uint32_t n_cartridges = 0;
    uint32_t n_cards = 0;
    uint32_t header_tokens = 32;
    uint32_t bytes_per_token = 0;
    uint32_t n_dsa_layers = 8;
    uint32_t kv_dim = 256;
    uint32_t idx_dim = 128;
    uint32_t sys_close_id = 18;
    uint64_t meta_off = 0;
    uint64_t meta_bytes = 0;
    uint64_t router_off = 0;
    uint64_t router_bytes = 0;
    uint64_t card_table_off = 0;
    uint64_t card_table_bytes = 0;
    uint64_t slices_off = 0;
    uint64_t slices_bytes = 0;
    uint64_t total_bytes = 0;
    uint64_t header_hash = 0;
};
static_assert(sizeof(FafEngramHeader) == 128, "FafEngramHeader must be 128 bytes");

struct FafEngramCardEntry {
    uint64_t slice_rel_off = 0;  // relative to start of FAFENGRM
    uint32_t slice_bytes = 0;
    uint32_t n_rows = 0;
    uint16_t cartridge_idx = 0;
    uint16_t local_rec_id = 0;
    uint32_t flags = 0;
    uint64_t slice_hash = 0;
    uint64_t reserved0 = 0;
    uint64_t reserved1 = 0;
};
static_assert(sizeof(FafEngramCardEntry) == 48, "FafEngramCardEntry must be 48 bytes");

#pragma pack(push, 1)
struct EngramPosting24 {
    uint32_t key_hi;
    uint64_t key_lo;
    uint16_t record_id;
    uint16_t idf_x256;
    uint32_t flags;
    uint32_t suffix_row;
};
#pragma pack(pop)
static_assert(sizeof(EngramPosting24) == 24, "EngramPosting24 must be 24 bytes");

inline constexpr uint32_t kEngramFlagDomainAnchor = 0x01u;
inline constexpr uint32_t kEngramFlagExplicitTrigger = 0x02u;
inline constexpr uint32_t kEngramFlagNoviceTrigger = 0x04u;
inline constexpr uint32_t kEngramFlagSpecialistAnchor = 0x08u;
inline constexpr uint32_t kEngramFlagTitleContent = 0x10u;
inline constexpr uint16_t kEngramNoRecord = 0xFFFFu;

std::string fold_latin_diacritics(std::string_view text);
uint64_t engram_tok_seq_hash(const std::vector<int32_t> &toks);

class CanonicalLexicalTokenizer {
public:
    static constexpr int kBitsPerToken = 23;
    static constexpr int32_t kControlThreshold = 1024;
    static constexpr uint32_t kAlphaLo = 2048;
    static constexpr uint32_t kAlphaSpan = 4194304u - 2048u;
    static constexpr uint32_t kSpecLo = 4194304u;
    static constexpr uint32_t kSpecSpan = 8388608u - 4194304u;

    static uint32_t blake2b_32(std::string_view input);
    static int32_t hash_piece(std::string_view lower_piece);
    static std::vector<int32_t> encode(std::string_view text);
    static const std::unordered_map<std::string_view, int32_t> &reserved_map();
};

struct EngramCartridgeInfo {
    std::string slug;
    uint32_t card_start = 0;
    uint32_t card_count = 0;
    uint32_t bits_per_token = 23;
    uint32_t control_threshold = 1024;
    uint32_t max_window_tokens = 256;
    bool has_specialist_flag = true;
    float tau_activate = 3.2f;
    uint64_t postings_count = 0;
    size_t anchor_count = 0;
};

struct EngramRouteHit {
    uint32_t global_card_id = 0;
    uint32_t cartridge_idx = 0;
    uint32_t local_rec_id = 0;
    uint32_t n_rows = 0;
    float score = 0.0f;
    bool specialist_anchored = false;
    std::string slug;
    std::string title;
};

struct EngramRouterBuildInput {
    std::vector<std::string> dict_words;
    std::vector<std::string> stop_words;
    std::vector<std::string> compound_words;
    struct CartInput {
        std::string slug;
        uint32_t card_start = 0;
        uint32_t card_count = 0;
        uint32_t bits_per_token = 23;
        uint32_t control_threshold = 1024;
        uint32_t max_window_tokens = 256;
        bool has_specialist_flag = true;
        float tau_activate = 3.2f;
        std::vector<uint8_t> postings_raw;
        std::vector<std::string> anchor_vocab;
        std::vector<std::string> titles_lower;
    };
    std::vector<CartInput> cartridges;
};

std::vector<uint8_t> build_engram_router_blob(const EngramRouterBuildInput &in);

class FafEngramRouter {
public:
    void load_from_bytes(std::vector<uint8_t> blob);

    const std::vector<EngramCartridgeInfo> &cartridges() const { return cart_infos_; }
    std::vector<EngramRouteHit> route(std::string_view user_text, int top_k = 3, int max_tokens = 2048,
                                      const std::vector<uint32_t> *card_rows = nullptr) const;
    bool empty() const { return carts_.empty(); }

private:
    struct CartRuntime {
        EngramCartridgeInfo info;
        const EngramPosting24 *postings = nullptr;
        size_t n_postings = 0;
        std::vector<std::string> anchors;
        std::unordered_set<std::string_view> anchor_set;
        std::unordered_map<std::string, std::string_view> compound_map;
        std::unordered_map<std::string, std::vector<uint32_t>> trigram_index;
        std::vector<std::string_view> titles_lower;
    };

    struct RankedRec {
        uint32_t local_rec_id = 0;
        float score = 0.0f;
        bool specialist = false;
    };

    std::vector<uint8_t> blob_;
    std::vector<std::string_view> dict_words_;
    std::unordered_set<std::string_view> stop_words_;
    std::unordered_set<std::string_view> compound_words_;
    std::unordered_set<std::string_view> all_anchors_;
    std::unordered_set<std::string> all_compounds_;
    std::vector<EngramCartridgeInfo> cart_infos_;
    std::vector<CartRuntime> carts_;

    bool is_single_common_word(std::string_view w) const;
    bool is_common_or_stdlib_word(std::string_view term) const;
    bool has_unmatched_typo_candidate(std::string_view prompt) const;
    std::vector<std::pair<std::string, std::string>> fuzzy_recover_anchors(const CartRuntime &c,
                                                                           std::string_view raw_text) const;
    std::vector<RankedRec> score_tokens(const CartRuntime &c, const std::vector<int32_t> &tids, int top_m) const;
};

class FafEngramStore {
public:
    FafEngramStore() = default;
    ~FafEngramStore();
    FafEngramStore(const FafEngramStore &) = delete;
    FafEngramStore &operator=(const FafEngramStore &) = delete;

    void open(const std::string &path, uint64_t engram_offset = 0, uint64_t engram_bytes = 0);

    const FafEngramHeader &header() const { return hdr_; }
    const std::vector<int32_t> &header_ids() const { return header_ids_; }
    const std::string &meta_json() const { return meta_json_; }
    const std::vector<FafEngramCardEntry> &cards() const { return cards_; }
    const std::vector<uint32_t> &card_rows() const { return card_rows_; }
    const FafEngramRouter &router() const { return router_; }

    std::vector<EngramRouteHit> route(std::string_view user_text, int top_k = 3, int max_tokens = 2048) const;
    void read_card_slice(uint32_t global_card_id, std::vector<uint8_t> &out) const;

    static void write_standalone(const std::string &out_path, const FafEngramHeader &hdr_tmpl,
                                 const std::vector<int32_t> &header_ids, const std::string &meta_json,
                                 const std::vector<uint8_t> &router_blob,
                                 const std::vector<FafEngramCardEntry> &cards,
                                 const std::vector<uint8_t> &slices_blob);

private:
    int fd_ = -1;
    std::string path_;
    uint64_t base_offset_ = 0;
    uint64_t blob_bytes_ = 0;
    FafEngramHeader hdr_{};
    std::vector<int32_t> header_ids_;
    std::string meta_json_;
    std::vector<FafEngramCardEntry> cards_;
    std::vector<uint32_t> card_rows_;
    FafEngramRouter router_;
};

class FafEngramWriter {
public:
    FafEngramWriter(const std::string &out_path, const FafEngramHeader &hdr_tmpl,
                    const std::vector<int32_t> &header_ids, const std::string &meta_json,
                    const std::vector<uint8_t> &router_blob, uint32_t n_cards);
    ~FafEngramWriter();
    FafEngramWriter(const FafEngramWriter &) = delete;
    FafEngramWriter &operator=(const FafEngramWriter &) = delete;

    void append_card_slice(uint32_t card_idx, uint16_t cartridge_idx, uint16_t local_rec_id, uint32_t n_rows,
                           uint32_t flags, const uint8_t *data, size_t bytes, uint64_t tok_seq_hash = 0);
    uint64_t finish();
    uint64_t current_slices_bytes() const { return cur_slices_rel_ - hdr_.slices_off; }

private:
    int fd_ = -1;
    std::string path_;
    FafEngramHeader hdr_{};
    std::vector<FafEngramCardEntry> cards_;
    uint64_t cur_slices_rel_ = 0;
    bool finished_ = false;
};

}  // namespace faf

