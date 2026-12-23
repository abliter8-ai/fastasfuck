#include "formats/engram.hpp"

#include "common/check.hpp"
#include "common/io.hpp"
#include "formats/faf.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cerrno>
#include <cstring>
#include <set>

namespace faf {

namespace {

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

inline uint64_t rotr64(uint64_t x, int n) { return (x >> n) | (x << (64 - n)); }

inline uint64_t load64_le(const uint8_t *p) {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t load32_le(const uint8_t *p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline char ascii_lower(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

std::string to_lower_str(std::string_view s) {
    std::string out(s);
    for (char &c : out) c = ascii_lower(c);
    return out;
}

std::string fold_latin_diacritics_impl(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        const uint8_t b0 = static_cast<uint8_t>(s[i]);
        if (b0 == 0xC3u && i + 1 < s.size()) {
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            if (b1 >= 0x80u && b1 <= 0xBFu) {
                ++i;
                if (b1 <= 0x85u) { out.push_back('A'); continue; }
                if (b1 == 0x86u) { out += "AE"; continue; }
                if (b1 == 0x87u) { out.push_back('C'); continue; }
                if (b1 <= 0x8Bu) { out.push_back('E'); continue; }
                if (b1 <= 0x8Fu) { out.push_back('I'); continue; }
                if (b1 == 0x90u) { out.push_back('D'); continue; }
                if (b1 == 0x91u) { out.push_back('N'); continue; }
                if (b1 <= 0x96u || b1 == 0x98u) { out.push_back('O'); continue; }
                if (b1 >= 0x99u && b1 <= 0x9Cu) { out.push_back('U'); continue; }
                if (b1 == 0x9Du) { out.push_back('Y'); continue; }
                if (b1 == 0x9Eu) { out += "TH"; continue; }
                if (b1 == 0x9Fu) { out += "ss"; continue; }
                if (b1 >= 0xA0u && b1 <= 0xA5u) { out.push_back('a'); continue; }
                if (b1 == 0xA6u) { out += "ae"; continue; }
                if (b1 == 0xA7u) { out.push_back('c'); continue; }
                if (b1 <= 0xABu) { out.push_back('e'); continue; }
                if (b1 <= 0xAFu) { out.push_back('i'); continue; }
                if (b1 == 0xB0u) { out.push_back('d'); continue; }
                if (b1 == 0xB1u) { out.push_back('n'); continue; }
                if (b1 <= 0xB6u || b1 == 0xB8u) { out.push_back('o'); continue; }
                if (b1 >= 0xB9u && b1 <= 0xBCu) { out.push_back('u'); continue; }
                if (b1 == 0xBDu || b1 == 0xBFu) { out.push_back('y'); continue; }
                if (b1 == 0xBEu) { out += "th"; continue; }
                out.push_back(static_cast<char>(b0));
                out.push_back(static_cast<char>(b1));
                continue;
            }
        }
        out.push_back(static_cast<char>(b0));
    }
    return out;
}


inline bool is_ascii_alpha(char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
inline bool is_ascii_digit(char c) { return c >= '0' && c <= '9'; }
inline bool is_ascii_alnum(char c) { return is_ascii_alpha(c) || is_ascii_digit(c); }

const char *const kReservedWords[] = {
    "about",
    "above",
    "across",
    "after",
    "again",
    "against",
    "all",
    "also",
    "always",
    "among",
    "and",
    "any",
    "append",
    "are",
    "args",
    "around",
    "arr",
    "array",
    "async",
    "await",
    "back",
    "bash",
    "because",
    "been",
    "before",
    "behind",
    "being",
    "below",
    "best",
    "between",
    "beyond",
    "bisect",
    "bool",
    "boolean",
    "both",
    "branch",
    "break",
    "bug",
    "bugs",
    "build",
    "bytes",
    "cache",
    "call",
    "callable",
    "calls",
    "can",
    "cannot",
    "capacity",
    "case",
    "catch",
    "ceil",
    "char",
    "check",
    "checks",
    "class",
    "clear",
    "client",
    "close",
    "cls",
    "code",
    "collections",
    "column",
    "command",
    "commands",
    "commit",
    "common",
    "compute",
    "config",
    "const",
    "container",
    "contiguous",
    "continue",
    "copy",
    "could",
    "count",
    "counter",
    "curr",
    "current",
    "data",
    "dataclass",
    "datetime",
    "def",
    "default",
    "defaultdict",
    "delete",
    "deque",
    "despite",
    "dict",
    "diff",
    "dir",
    "directory",
    "disk",
    "does",
    "done",
    "down",
    "during",
    "each",
    "edge",
    "edges",
    "either",
    "elif",
    "else",
    "empty",
    "end",
    "endswith",
    "enumerate",
    "err",
    "error",
    "errors",
    "etc",
    "even",
    "event",
    "events",
    "every",
    "example",
    "except",
    "extend",
    "fail",
    "failed",
    "false",
    "fetch",
    "field",
    "file",
    "files",
    "filter",
    "final",
    "finally",
    "find",
    "first",
    "fix",
    "flag",
    "flags",
    "float",
    "floor",
    "folder",
    "for",
    "format",
    "found",
    "from",
    "func",
    "function",
    "get",
    "git",
    "given",
    "global",
    "graph",
    "grid",
    "group",
    "had",
    "has",
    "hash",
    "hashlib",
    "have",
    "head",
    "header",
    "headers",
    "heapq",
    "height",
    "heights",
    "help",
    "here",
    "high",
    "host",
    "how",
    "http",
    "https",
    "idx",
    "image",
    "images",
    "import",
    "index",
    "inf",
    "init",
    "input",
    "insert",
    "inside",
    "install",
    "int",
    "integer",
    "integers",
    "interval",
    "intervals",
    "into",
    "issue",
    "issues",
    "item",
    "items",
    "iterable",
    "itertools",
    "join",
    "json",
    "just",
    "keep",
    "key",
    "keys",
    "kwargs",
    "large",
    "largest",
    "last",
    "left",
    "len",
    "length",
    "less",
    "let",
    "level",
    "lib",
    "like",
    "limit",
    "line",
    "lines",
    "linux",
    "list",
    "listnode",
    "load",
    "local",
    "localhost",
    "log",
    "logs",
    "long",
    "longest",
    "loop",
    "low",
    "lower",
    "macos",
    "made",
    "main",
    "make",
    "makes",
    "map",
    "mapping",
    "match",
    "math",
    "matrix",
    "max",
    "maximum",
    "may",
    "memo",
    "memory",
    "merge",
    "message",
    "method",
    "mid",
    "min",
    "minimum",
    "mode",
    "model",
    "models",
    "module",
    "more",
    "most",
    "move",
    "must",
    "name",
    "names",
    "need",
    "neither",
    "never",
    "new",
    "next",
    "node",
    "nodes",
    "none",
    "nonlocal",
    "not",
    "null",
    "num",
    "number",
    "numbers",
    "nums",
    "object",
    "off",
    "offset",
    "old",
    "once",
    "one",
    "only",
    "open",
    "opt",
    "option",
    "optional",
    "options",
    "order",
    "other",
    "out",
    "output",
    "outside",
    "over",
    "package",
    "page",
    "pair",
    "pairs",
    "param",
    "params",
    "parent",
    "parse",
    "part",
    "pass",
    "passed",
    "patch",
    "path",
    "pathlib",
    "paths",
    "payload",
    "point",
    "points",
    "pop",
    "port",
    "ports",
    "pos",
    "post",
    "prev",
    "primary",
    "print",
    "process",
    "profile",
    "prompt",
    "prompts",
    "public",
    "push",
    "put",
    "python",
    "queries",
    "query",
    "queue",
    "raise",
    "range",
    "read",
    "record",
    "remove",
    "replace",
    "repo",
    "req",
    "request",
    "requests",
    "res",
    "reset",
    "response",
    "result",
    "results",
    "return",
    "returns",
    "reverse",
    "reversed",
    "right",
    "root",
    "round",
    "row",
    "rows",
    "rule",
    "rules",
    "run",
    "running",
    "runs",
    "same",
    "save",
    "schema",
    "script",
    "search",
    "second",
    "select",
    "self",
    "send",
    "sequence",
    "server",
    "service",
    "session",
    "set",
    "setting",
    "settings",
    "setup",
    "sha256",
    "short",
    "shortest",
    "should",
    "show",
    "side",
    "since",
    "single",
    "size",
    "skip",
    "slice",
    "small",
    "smallest",
    "some",
    "sort",
    "sorted",
    "source",
    "split",
    "sql",
    "sqlite",
    "sqrt",
    "src",
    "stack",
    "start",
    "startswith",
    "state",
    "static",
    "status",
    "step",
    "steps",
    "still",
    "stop",
    "str",
    "stream",
    "string",
    "strings",
    "strip",
    "struct",
    "subarray",
    "subprocess",
    "substring",
    "substrings",
    "subtree",
    "such",
    "sum",
    "super",
    "sys",
    "system",
    "table",
    "tag",
    "tags",
    "tail",
    "take",
    "target",
    "task",
    "tasks",
    "temp",
    "test",
    "tests",
    "text",
    "than",
    "that",
    "the",
    "their",
    "them",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "three",
    "through",
    "throw",
    "time",
    "timeout",
    "tmp",
    "token",
    "tokens",
    "tool",
    "tools",
    "top",
    "total",
    "towards",
    "tree",
    "treenode",
    "true",
    "try",
    "tuple",
    "two",
    "type",
    "types",
    "typing",
    "under",
    "undirected",
    "union",
    "until",
    "update",
    "upper",
    "url",
    "urls",
    "use",
    "used",
    "user",
    "users",
    "uses",
    "using",
    "usr",
    "utc",
    "val",
    "valid",
    "validate",
    "value",
    "values",
    "var",
    "verify",
    "version",
    "vertex",
    "vertices",
    "video",
    "view",
    "visited",
    "void",
    "wait",
    "want",
    "was",
    "way",
    "weight",
    "weights",
    "well",
    "were",
    "what",
    "when",
    "where",
    "whether",
    "which",
    "while",
    "who",
    "why",
    "width",
    "will",
    "window",
    "windows",
    "with",
    "within",
    "without",
    "word",
    "words",
    "work",
    "write",
    "yaml",
    "yield",
    "your",
    "zero",
    "zip"
};

// Matches kittyCart/src/kittycart/tokenizer.py::_LEX_RE exactly.
std::vector<std::string_view> lex_scan_raw(std::string_view s) {
    std::vector<std::string_view> out;
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const char c = s[i];
        if (c == '-') {
            size_t j = i + 1;
            if (j < n && s[j] == '-') ++j;
            if (j < n && is_ascii_alnum(s[j])) {
                size_t k = j + 1;
                while (k < n && (is_ascii_alnum(s[k]) || s[k] == '_' || s[k] == '.' || s[k] == '-')) ++k;
                out.push_back(s.substr(i, k - i));
                i = k;
                continue;
            }
        }
        if (is_ascii_alpha(c) || c == '_') {
            size_t k = i + 1;
            while (k < n &&
                   (is_ascii_alnum(s[k]) || s[k] == '_' || s[k] == '@' || s[k] == '.' || s[k] == '/' || s[k] == '-')) {
                ++k;
            }
            out.push_back(s.substr(i, k - i));
            i = k;
            continue;
        }
        if (is_ascii_digit(c)) {
            size_t k = i + 1;
            while (k < n && is_ascii_digit(s[k])) ++k;
            while (k + 1 < n && s[k] == '.' && is_ascii_digit(s[k + 1])) {
                ++k;
                while (k < n && is_ascii_digit(s[k])) ++k;
            }
            out.push_back(s.substr(i, k - i));
            i = k;
            continue;
        }
        ++i;
    }
    return out;
}

std::vector<std::string_view> word_pieces_scan(std::string_view s) {
    return lex_scan_raw(s);
}

std::string_view strip_chars(std::string_view s, std::string_view chars) {
    while (!s.empty() && chars.find(s.front()) != std::string_view::npos) s.remove_prefix(1);
    while (!s.empty() && chars.find(s.back()) != std::string_view::npos) s.remove_suffix(1);
    return s;
}

std::string_view rstrip_chars(std::string_view s, std::string_view chars) {
    while (!s.empty() && chars.find(s.back()) != std::string_view::npos) s.remove_suffix(1);
    return s;
}

std::pair<uint32_t, uint64_t> pack_exact_key(int order, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
                                             int bits_per_token) {
    if (order == 1) t1 = t2 = t3 = 0;
    else if (order == 2) t2 = t3 = 0;
    else if (order == 3) t3 = 0;

    unsigned __int128 packed = static_cast<unsigned __int128>(t0)
                              | (static_cast<unsigned __int128>(t1) << bits_per_token)
                              | (static_cast<unsigned __int128>(t2) << (2 * bits_per_token))
                              | (static_cast<unsigned __int128>(t3) << (3 * bits_per_token))
                              | (static_cast<unsigned __int128>(order & 0xF) << (4 * bits_per_token));
    return {static_cast<uint32_t>(packed >> 64), static_cast<uint64_t>(packed & 0xFFFFFFFFFFFFFFFFULL)};
}

int damerau_levenshtein(std::string_view a, std::string_view b, int max_dist) {
    const int la = static_cast<int>(a.size());
    const int lb = static_cast<int>(b.size());
    if (std::abs(la - lb) > max_dist) return max_dist + 1;
    if (a == b) return 0;
    std::vector<int> dp((la + 1) * (lb + 1), 0);
    auto at = [&](int i, int j) -> int & { return dp[i * (lb + 1) + j]; };
    for (int i = 0; i <= la; ++i) at(i, 0) = i;
    for (int j = 0; j <= lb; ++j) at(0, j) = j;
    for (int i = 1; i <= la; ++i) {
        int row_min = max_dist + 1;
        for (int j = 1; j <= lb; ++j) {
            const int cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
            int v = std::min({at(i - 1, j) + 1, at(i, j - 1) + 1, at(i - 1, j - 1) + cost});
            if (i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1]) {
                v = std::min(v, at(i - 2, j - 2) + 1);
            }
            at(i, j) = v;
            if (v < row_min) row_min = v;
        }
        if (row_min > max_dist) return max_dist + 1;
    }
    return at(la, lb);
}

void append_u32(std::vector<uint8_t> &buf, uint32_t v) {
    const size_t at = buf.size();
    buf.resize(at + 4);
    std::memcpy(buf.data() + at, &v, 4);
}

std::vector<uint8_t> pack_string_table(const std::vector<std::string> &strs) {
    std::vector<uint8_t> out;
    const uint32_t cnt = static_cast<uint32_t>(strs.size());
    append_u32(out, cnt);
    uint64_t total_chars = 0;
    for (const auto &s : strs) total_chars += s.size() + 1;
    out.resize(4 + static_cast<size_t>(cnt + 1) * 4 + total_chars);
    uint32_t *offs = reinterpret_cast<uint32_t *>(out.data() + 4);
    uint32_t cur_off = 0;
    char *dst = reinterpret_cast<char *>(out.data() + 4 + static_cast<size_t>(cnt + 1) * 4);
    for (uint32_t i = 0; i < cnt; ++i) {
        std::memcpy(offs + i, &cur_off, 4);
        const size_t len = strs[i].size();
        if (len > 0) std::memcpy(dst + cur_off, strs[i].data(), len);
        dst[cur_off + len] = '\0';
        cur_off += static_cast<uint32_t>(len + 1);
    }
    std::memcpy(offs + cnt, &cur_off, 4);
    return out;
}

void unpack_string_table_views(const uint8_t *base, size_t len, std::vector<std::string_view> &out) {
    FAF_CHECK(len >= 8, "FAFRTR01: string table truncated");
    const uint32_t cnt = load32_le(base);
    const size_t hdr_bytes = 4 + static_cast<size_t>(cnt + 1) * 4;
    FAF_CHECK(len >= hdr_bytes, "FAFRTR01: string offsets truncated");
    const uint32_t *offs = reinterpret_cast<const uint32_t *>(base + 4);
    const char *chars = reinterpret_cast<const char *>(base + hdr_bytes);
    const size_t chars_len = len - hdr_bytes;
    out.clear();
    out.reserve(cnt);
    for (uint32_t i = 0; i < cnt; ++i) {
        uint32_t a = 0, b = 0;
        std::memcpy(&a, offs + i, 4);
        std::memcpy(&b, offs + i + 1, 4);
        FAF_CHECK(b > a && b <= chars_len, "FAFRTR01: invalid string offset");
        out.emplace_back(chars + a, static_cast<size_t>(b - a - 1));
    }
}

#pragma pack(push, 1)
struct RouterHeaderBin {
    char magic[8];
    uint32_t version;
    uint32_t n_cartridges;
    uint64_t dict_off, dict_bytes;
    uint64_t stop_off, stop_bytes;
    uint64_t comp_off, comp_bytes;
    uint64_t carts_off, carts_bytes;
    uint64_t reserved;
};
struct CartDescBin {
    char slug[32];
    uint32_t card_start;
    uint32_t card_count;
    uint32_t bits_per_token;
    uint32_t control_threshold;
    uint32_t max_window_tokens;
    uint32_t has_specialist_flag;
    float tau_activate;
    uint32_t reserved;
    uint64_t postings_off, postings_bytes;
    uint64_t anchors_off, anchors_bytes;
    uint64_t titles_off, titles_bytes;
};
#pragma pack(pop)

bool contains_ci(std::string_view hay_lower, std::string_view needle_lower) {
    return hay_lower.find(needle_lower) != std::string_view::npos;
}

bool is_troubleshoot_query(std::string_view prompt_lower) {
    static const char *const kWords[] = {
        "problem", "problems", "unable", "wrong", "error", "errors", "fail", "fails", "failed", "failing",
        "broken", "issue", "issues", "doesn't", "doesnt", "won't", "wont", "can't", "cant", "cannot",
        "missing", "rejected", "401", "403", "404", "422", "500"
    };
    for (const char *w : kWords) {
        size_t pos = 0;
        const size_t wlen = std::strlen(w);
        while ((pos = prompt_lower.find(w, pos)) != std::string_view::npos) {
            const bool left_ok = (pos == 0) || !is_ascii_alnum(prompt_lower[pos - 1]);
            const bool right_ok = (pos + wlen == prompt_lower.size()) || !is_ascii_alnum(prompt_lower[pos + wlen]);
            if (left_ok && right_ok) return true;
            pos += wlen;
        }
    }
    size_t pos = 0;
    while ((pos = prompt_lower.find("not", pos)) != std::string_view::npos) {
        const bool left_ok = (pos == 0) || !is_ascii_alnum(prompt_lower[pos - 1]);
        size_t k = pos + 3;
        if (left_ok && k < prompt_lower.size() && (prompt_lower[k] == ' ' || prompt_lower[k] == '\t' || prompt_lower[k] == '\n')) {
            while (k < prompt_lower.size() && (prompt_lower[k] == ' ' || prompt_lower[k] == '\t' || prompt_lower[k] == '\n')) ++k;
            if (prompt_lower.substr(k, 4) == "work" &&
                (k + 4 == prompt_lower.size() || !is_ascii_alnum(prompt_lower[k + 4]))) {
                return true;
            }
        }
        pos += 3;
    }
    return false;
}

bool is_troubleshoot_title(std::string_view title_lower) {
    static const char *const kTags[] = {
        "troubleshoot", "failure", "pitfall", "recovery", "prerequisites", "403", "401", "422", "error"
    };
    for (const char *t : kTags) {
        if (contains_ci(title_lower, t)) return true;
    }
    return false;
}

std::string strip_non_alnum(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (is_ascii_alnum(c)) out.push_back(ascii_lower(c));
    }
    return out;
}

}  // namespace

std::string fold_latin_diacritics(std::string_view text) { return fold_latin_diacritics_impl(text); }

uint64_t engram_tok_seq_hash(const std::vector<int32_t> &toks) {
    if (toks.empty()) return 1ull;
    const uint64_t h = faf_hash64(toks.data(), toks.size() * sizeof(int32_t));
    return h ? h : 1ull;
}

uint32_t CanonicalLexicalTokenizer::blake2b_32(std::string_view input) {
    static constexpr uint64_t kIV[8] = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL,
    };
    static constexpr uint8_t kSigma[12][16] = {
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
        {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
        {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4},
        {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
        {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13},
        {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
        {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11},
        {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
        {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5},
        {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0},
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
        {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
    };

    uint64_t h[8];
    for (int i = 0; i < 8; ++i) h[i] = kIV[i];
    h[0] ^= 0x01010004ULL;

    auto compress = [&](const uint8_t block[128], uint64_t t_low, bool is_last) {
        uint64_t m[16], v[16];
        for (int i = 0; i < 16; ++i) m[i] = load64_le(block + i * 8);
        for (int i = 0; i < 8; ++i) {
            v[i] = h[i];
            v[i + 8] = kIV[i];
        }
        v[12] ^= t_low;
        if (is_last) v[14] = ~v[14];

        auto G = [&](int a, int b, int c, int d, uint64_t x, uint64_t y) {
            v[a] = v[a] + v[b] + x;
            v[d] = rotr64(v[d] ^ v[a], 32);
            v[c] = v[c] + v[d];
            v[b] = rotr64(v[b] ^ v[c], 24);
            v[a] = v[a] + v[b] + y;
            v[d] = rotr64(v[d] ^ v[a], 16);
            v[c] = v[c] + v[d];
            v[b] = rotr64(v[b] ^ v[c], 63);
        };
        for (int r = 0; r < 12; ++r) {
            const auto *s = kSigma[r];
            G(0, 4, 8, 12, m[s[0]], m[s[1]]);
            G(1, 5, 9, 13, m[s[2]], m[s[3]]);
            G(2, 6, 10, 14, m[s[4]], m[s[5]]);
            G(3, 7, 11, 15, m[s[6]], m[s[7]]);
            G(0, 5, 10, 15, m[s[8]], m[s[9]]);
            G(1, 6, 11, 12, m[s[10]], m[s[11]]);
            G(2, 7, 8, 13, m[s[12]], m[s[13]]);
            G(3, 4, 9, 14, m[s[14]], m[s[15]]);
        }
        for (int i = 0; i < 8; ++i) h[i] ^= v[i] ^ v[i + 8];
    };

    const size_t n = input.size();
    uint64_t offset = 0;
    size_t pos = 0;
    while (pos + 128 < n) {
        offset += 128;
        compress(reinterpret_cast<const uint8_t *>(input.data() + pos), offset, false);
        pos += 128;
    }
    uint8_t last_block[128] = {};
    const size_t rem = n - pos;
    if (rem > 0) std::memcpy(last_block, input.data() + pos, rem);
    offset += rem;
    compress(last_block, offset, true);
    return static_cast<uint32_t>(h[0] & 0xFFFFFFFFULL);
}

const std::unordered_map<std::string_view, int32_t> &CanonicalLexicalTokenizer::reserved_map() {
    static const auto *m = [] {
        auto *mp = new std::unordered_map<std::string_view, int32_t>();
        const size_t n = sizeof(kReservedWords) / sizeof(kReservedWords[0]);
        mp->reserve(n * 2);
        for (size_t i = 0; i < n; ++i) mp->emplace(kReservedWords[i], static_cast<int32_t>(1024 + i));
        return mp;
    }();
    return *m;
}

int32_t CanonicalLexicalTokenizer::hash_piece(std::string_view lower_piece) {
    const auto &rm = reserved_map();
    if (const auto it = rm.find(lower_piece); it != rm.end()) return it->second;
    const uint32_t val = blake2b_32(lower_piece);
    bool all_alpha = !lower_piece.empty();
    for (char c : lower_piece) {
        if (!is_ascii_alpha(c)) {
            all_alpha = false;
            break;
        }
    }
    if (all_alpha) return static_cast<int32_t>(kAlphaLo + (val % kAlphaSpan));
    return static_cast<int32_t>(kSpecLo + (val % kSpecSpan));
}

std::vector<int32_t> CanonicalLexicalTokenizer::encode(std::string_view text) {
    const std::string folded = fold_latin_diacritics_impl(text);
    std::vector<int32_t> out;
    for (const std::string_view raw : lex_scan_raw(folded)) {
        const std::string_view clean = (raw.front() == '-') ? rstrip_chars(raw, "./") : strip_chars(raw, "./-");
        if (clean.empty()) continue;
        if (clean.size() == 1 && is_ascii_alpha(clean[0])) continue;
        out.push_back(hash_piece(to_lower_str(clean)));
    }
    return out;
}

std::vector<uint8_t> build_engram_router_blob(const EngramRouterBuildInput &in) {
    const std::vector<uint8_t> dict_tbl = pack_string_table(in.dict_words);
    const std::vector<uint8_t> stop_tbl = pack_string_table(in.stop_words);
    const std::vector<uint8_t> comp_tbl = pack_string_table(in.compound_words);

    RouterHeaderBin hdr{};
    std::memcpy(hdr.magic, kRouterMagic, 8);
    hdr.version = 1;
    hdr.n_cartridges = static_cast<uint32_t>(in.cartridges.size());

    uint64_t cur = align_up(sizeof(RouterHeaderBin), 8);
    hdr.dict_off = cur;
    hdr.dict_bytes = dict_tbl.size();
    cur = align_up(cur + hdr.dict_bytes, 8);
    hdr.stop_off = cur;
    hdr.stop_bytes = stop_tbl.size();
    cur = align_up(cur + hdr.stop_bytes, 8);
    hdr.comp_off = cur;
    hdr.comp_bytes = comp_tbl.size();
    cur = align_up(cur + hdr.comp_bytes, 8);
    hdr.carts_off = cur;
    hdr.carts_bytes = in.cartridges.size() * sizeof(CartDescBin);
    cur = align_up(cur + hdr.carts_bytes, 8);

    std::vector<CartDescBin> descs(in.cartridges.size());
    std::vector<std::vector<uint8_t>> anchor_tbls(in.cartridges.size());
    std::vector<std::vector<uint8_t>> title_tbls(in.cartridges.size());
    for (size_t i = 0; i < in.cartridges.size(); ++i) {
        const auto &ci = in.cartridges[i];
        auto &d = descs[i];
        std::memset(&d, 0, sizeof(d));
        std::memcpy(d.slug, ci.slug.data(), std::min<size_t>(ci.slug.size(), sizeof(d.slug) - 1));
        d.card_start = ci.card_start;
        d.card_count = ci.card_count;
        d.bits_per_token = ci.bits_per_token;
        d.control_threshold = ci.control_threshold;
        d.max_window_tokens = ci.max_window_tokens;
        d.has_specialist_flag = ci.has_specialist_flag ? 1u : 0u;
        d.tau_activate = ci.tau_activate;

        anchor_tbls[i] = pack_string_table(ci.anchor_vocab);
        title_tbls[i] = pack_string_table(ci.titles_lower);

        d.postings_off = cur;
        d.postings_bytes = ci.postings_raw.size();
        cur = align_up(cur + d.postings_bytes, 8);

        d.anchors_off = cur;
        d.anchors_bytes = anchor_tbls[i].size();
        cur = align_up(cur + d.anchors_bytes, 8);

        d.titles_off = cur;
        d.titles_bytes = title_tbls[i].size();
        cur = align_up(cur + d.titles_bytes, 8);
    }

    std::vector<uint8_t> blob(static_cast<size_t>(cur), 0);
    std::memcpy(blob.data(), &hdr, sizeof(hdr));
    if (!dict_tbl.empty()) std::memcpy(blob.data() + hdr.dict_off, dict_tbl.data(), dict_tbl.size());
    if (!stop_tbl.empty()) std::memcpy(blob.data() + hdr.stop_off, stop_tbl.data(), stop_tbl.size());
    if (!comp_tbl.empty()) std::memcpy(blob.data() + hdr.comp_off, comp_tbl.data(), comp_tbl.size());
    if (!descs.empty()) std::memcpy(blob.data() + hdr.carts_off, descs.data(), hdr.carts_bytes);
    for (size_t i = 0; i < in.cartridges.size(); ++i) {
        const auto &d = descs[i];
        if (!in.cartridges[i].postings_raw.empty()) {
            std::memcpy(blob.data() + d.postings_off, in.cartridges[i].postings_raw.data(), d.postings_bytes);
        }
        if (!anchor_tbls[i].empty()) {
            std::memcpy(blob.data() + d.anchors_off, anchor_tbls[i].data(), d.anchors_bytes);
        }
        if (!title_tbls[i].empty()) {
            std::memcpy(blob.data() + d.titles_off, title_tbls[i].data(), d.titles_bytes);
        }
    }
    return blob;
}

void FafEngramRouter::load_from_bytes(std::vector<uint8_t> blob) {
    blob_ = std::move(blob);
    FAF_CHECK(blob_.size() >= sizeof(RouterHeaderBin), "FAFRTR01: blob too small");
    RouterHeaderBin hdr{};
    std::memcpy(&hdr, blob_.data(), sizeof(hdr));
    FAF_CHECK(std::memcmp(hdr.magic, kRouterMagic, 8) == 0 && hdr.version == 1, "FAFRTR01: bad header");
    FAF_CHECK(hdr.dict_off + hdr.dict_bytes <= blob_.size(), "FAFRTR01: dict out of bounds");
    FAF_CHECK(hdr.stop_off + hdr.stop_bytes <= blob_.size(), "FAFRTR01: stop out of bounds");
    FAF_CHECK(hdr.comp_off + hdr.comp_bytes <= blob_.size(), "FAFRTR01: comp out of bounds");
    FAF_CHECK(hdr.carts_off + hdr.carts_bytes <= blob_.size(), "FAFRTR01: carts out of bounds");
    FAF_CHECK(hdr.carts_bytes == hdr.n_cartridges * sizeof(CartDescBin), "FAFRTR01: carts size mismatch");

    unpack_string_table_views(blob_.data() + hdr.dict_off, hdr.dict_bytes, dict_words_);
    std::vector<std::string_view> tmp_stops, tmp_comps;
    unpack_string_table_views(blob_.data() + hdr.stop_off, hdr.stop_bytes, tmp_stops);
    unpack_string_table_views(blob_.data() + hdr.comp_off, hdr.comp_bytes, tmp_comps);
    stop_words_.clear();
    for (auto s : tmp_stops) stop_words_.insert(s);
    compound_words_.clear();
    for (auto s : tmp_comps) compound_words_.insert(s);

    all_anchors_.clear();
    all_compounds_.clear();
    cart_infos_.clear();
    carts_.clear();
    carts_.resize(hdr.n_cartridges);

    for (uint32_t i = 0; i < hdr.n_cartridges; ++i) {
        CartDescBin d{};
        std::memcpy(&d, blob_.data() + hdr.carts_off + i * sizeof(CartDescBin), sizeof(d));
        FAF_CHECK(d.postings_off + d.postings_bytes <= blob_.size() && (d.postings_bytes % sizeof(EngramPosting24) == 0),
                  "FAFRTR01: bad postings span");
        FAF_CHECK(d.anchors_off + d.anchors_bytes <= blob_.size(), "FAFRTR01: bad anchors span");
        FAF_CHECK(d.titles_off + d.titles_bytes <= blob_.size(), "FAFRTR01: bad titles span");

        CartRuntime &c = carts_[i];
        c.info.slug = std::string(d.slug, ::strnlen(d.slug, sizeof(d.slug)));
        c.info.card_start = d.card_start;
        c.info.card_count = d.card_count;
        c.info.bits_per_token = d.bits_per_token;
        c.info.control_threshold = d.control_threshold;
        c.info.max_window_tokens = d.max_window_tokens;
        c.info.has_specialist_flag = (d.has_specialist_flag != 0);
        c.info.tau_activate = d.tau_activate;

        c.postings = reinterpret_cast<const EngramPosting24 *>(blob_.data() + d.postings_off);
        c.n_postings = d.postings_bytes / sizeof(EngramPosting24);
        c.info.postings_count = c.n_postings;

        std::vector<std::string_view> av;
        unpack_string_table_views(blob_.data() + d.anchors_off, d.anchors_bytes, av);
        c.anchors.reserve(av.size());
        for (auto a : av) c.anchors.emplace_back(a);
        std::sort(c.anchors.begin(), c.anchors.end());
        c.anchors.erase(std::unique(c.anchors.begin(), c.anchors.end()), c.anchors.end());
        c.info.anchor_count = c.anchors.size();

        for (uint32_t ai = 0; ai < c.anchors.size(); ++ai) {
            const std::string &anc = c.anchors[ai];
            if (anc.size() < 4) continue;
            c.anchor_set.insert(anc);
            all_anchors_.insert(anc);
            const std::string joined = strip_non_alnum(anc);
            if (joined.size() >= 6) {
                c.compound_map.try_emplace(joined, anc);
                all_compounds_.insert(joined);
                if (joined.size() >= 8 && c.anchor_set.find(joined) == c.anchor_set.end()) {
                    const std::string pj = "^" + joined + "$";
                    for (size_t k = 0; k + 3 <= pj.size(); ++k) c.trigram_index[pj.substr(k, 3)].push_back(ai);
                }
            }
            const std::string pa = "^" + anc + "$";
            for (size_t k = 0; k + 3 <= pa.size(); ++k) c.trigram_index[pa.substr(k, 3)].push_back(ai);
        }

        unpack_string_table_views(blob_.data() + d.titles_off, d.titles_bytes, c.titles_lower);
        cart_infos_.push_back(c.info);
    }
}

bool FafEngramRouter::is_single_common_word(std::string_view w) const {
    if (w.size() < 3 || stop_words_.count(w) || compound_words_.count(w)) return true;
    for (char c : w) {
        if (!is_ascii_alpha(c)) return false;
    }
    auto in_dict = [&](std::string_view cand) {
        return std::binary_search(dict_words_.begin(), dict_words_.end(), cand);
    };
    if (in_dict(w)) return true;
    if (w.size() >= 5 && w.substr(w.size() - 3) == "ies") {
        std::string s(w.substr(0, w.size() - 3));
        s.push_back('y');
        if (in_dict(s)) return true;
    }
    if (w.size() >= 6 && w.substr(w.size() - 4) == "iest") {
        std::string s(w.substr(0, w.size() - 4));
        s.push_back('y');
        if (in_dict(s)) return true;
    }
    static const char *const kSufs[] = {"s",   "es",  "d",   "ed",   "r",    "er",   "ers",  "est", "st",
                                         "ing", "ly",  "tion","ions", "ment", "ness", "able"};
    for (const char *suf : kSufs) {
        const size_t slen = std::strlen(suf);
        if (w.size() >= slen + 3 && w.substr(w.size() - slen) == std::string_view(suf, slen)) {
            const std::string_view stem = w.substr(0, w.size() - slen);
            if (in_dict(stem)) return true;
            std::string se(stem);
            se.push_back('e');
            if (in_dict(se)) return true;
            if (stem.size() >= 4 && stem[stem.size() - 1] == stem[stem.size() - 2]) {
                if (in_dict(stem.substr(0, stem.size() - 1))) return true;
            }
        }
    }
    return false;
}

bool FafEngramRouter::is_common_or_stdlib_word(std::string_view term) const {
    const std::string folded = fold_latin_diacritics_impl(term);
    const std::string raw_low = to_lower_str(strip_chars(folded, "`'\"()[]{},;: "));
    if (stop_words_.count(raw_low)) return true;
    const std::string_view w = strip_chars(raw_low, "./-");
    if (w.size() < 3 || stop_words_.count(w)) return true;
    if (w.find("..") != std::string_view::npos || w.find(':') != std::string_view::npos) return true;

    auto is_range_tag = [&](std::string_view s) -> bool {
        const size_t d = s.find('-');
        if (d != std::string_view::npos && d > 0 && d + 1 < s.size()) {
            bool l_dig = true, r_let = true, l_let = true, r_dig = true;
            for (char c : s.substr(0, d)) {
                l_dig &= is_ascii_digit(c);
                l_let &= is_ascii_alpha(c);
            }
            for (char c : s.substr(d + 1)) {
                r_let &= is_ascii_alpha(c);
                r_dig &= is_ascii_digit(c);
            }
            if ((l_dig && r_let) || (l_let && r_dig)) return true;
        }
        if (s.size() >= 3) {
            size_t p = 0;
            while (p < 2 && p < s.size() && (is_ascii_alpha(s[p]) || is_ascii_digit(s[p]))) ++p;
            if ((p == 1 || p == 2) && p + 1 < s.size() && (s[p] == '.' || s[p] == '-')) {
                bool rest_ok = true;
                for (size_t k = p + 1; k < s.size(); ++k) {
                    const char c = s[k];
                    rest_ok &= (is_ascii_alpha(c) || is_ascii_digit(c) || c == '.' || c == '-');
                }
                if (rest_ok) return true;
            }
        }
        return false;
    };
    if (is_range_tag(w)) return true;

    bool all_digits = !w.empty();
    for (char c : w) all_digits &= is_ascii_digit(c);
    if (all_digits) {
        if (w.size() < 4) return true;
        const int64_t val = std::strtoll(std::string(w).c_str(), nullptr, 10);
        if (val >= 1970 && val <= 2099) return true;
        return false;
    }

    {
        size_t p = (!w.empty() && w[0] == 'v') ? 1 : 0;
        if (p < w.size() && is_ascii_digit(w[p])) {
            while (p < w.size() && is_ascii_digit(w[p])) ++p;
            int groups = 0;
            while (p + 1 < w.size() && (w[p] == '.' || w[p] == '-') && is_ascii_digit(w[p + 1])) {
                ++groups;
                ++p;
                while (p < w.size() && is_ascii_digit(w[p])) ++p;
            }
            if (groups >= 1 && p == w.size()) return true;
        }
    }

    static const char *const kDomainCompoundAllow[] = {
        ".hermes", "eurokitty", "craft-", "iron-proxy", "seed-gate",
        "vibe-training", "failure-cluster", "godel-machine", "darwin-godel",
        "huxley-godel", "green-context", "green-contexts",
    };
    for (const char *pat : kDomainCompoundAllow) {
        if (w.find(pat) != std::string_view::npos) return false;
    }

    auto split_check = [&](bool is_slash, char delim) -> std::pair<bool, bool> {
        std::vector<std::string_view> parts;
        size_t start = 0;
        for (size_t i = 0; i <= w.size(); ++i) {
            const bool split_here = (i == w.size()) || (is_slash ? (w[i] == '_' || w[i] == '.' || w[i] == '/' || w[i] == '-') : (w[i] == delim));
            if (split_here) {
                const std::string_view part = w.substr(start, i - start);
                if (!part.empty()) {
                    if (!is_slash || (part != "db" && part != "py" && part != "ts" && part != "js" && part != "md" && part != "txt")) {
                        parts.push_back(part);
                    }
                }
                start = i + 1;
            }
        }
        if (parts.empty()) return {false, false};
        for (auto p : parts) {
            bool p_dig = true;
            for (char c : p) p_dig &= is_ascii_digit(c);
            if (!p_dig && !is_single_common_word(p)) return {true, false};
        }
        return {true, true};
    };

    if (w.find('/') != std::string_view::npos) {
        auto [had, ok] = split_check(true, '/');
        if (had && ok) return true;
    }
    if (w.find('_') != std::string_view::npos) {
        auto [had, ok] = split_check(false, '_');
        if (had && ok) return true;
    }
    if (w.find('-') != std::string_view::npos && w[0] != '-') {
        auto [had, ok] = split_check(false, '-');
        if (had && ok) return true;
    }
    return is_single_common_word(w);
}

bool FafEngramRouter::has_unmatched_typo_candidate(std::string_view prompt) const {
    if (all_anchors_.empty()) return false;
    const std::string folded = fold_latin_diacritics_impl(prompt);
    auto pcs = word_pieces_scan(folded);
    const size_t start = pcs.size() > 256 ? (pcs.size() - 256) : 0;
    std::vector<std::string> words;
    for (size_t i = start; i < pcs.size(); ++i) {
        const std::string w = to_lower_str(strip_chars(pcs[i], "`'\"()[]{},;: "));
        const std::string_view w_clean = (w.size() >= 2 && w[0] == '-' && w[1] == '-') ? strip_chars(w, "-") : std::string_view(w);
        if (w_clean.size() >= 2) words.emplace_back(w_clean);
        if (w_clean.size() >= 4 && !all_anchors_.count(w_clean) && !stop_words_.count(w_clean)) {
            if (!is_common_or_stdlib_word(w_clean)) return true;
        }
    }
    if (!all_compounds_.empty() && words.size() >= 2) {
        for (size_t i = 0; i + 1 < words.size(); ++i) {
            const std::string joined = strip_non_alnum(words[i] + words[i + 1]);
            if (joined.size() >= 6 &&
                (all_compounds_.count(joined) || (joined.size() >= 8 && !is_common_or_stdlib_word(joined)))) {
                return true;
            }
        }
    }
    return false;
}

std::vector<std::pair<std::string, std::string>> FafEngramRouter::fuzzy_recover_anchors(const CartRuntime &c,
                                                                                        std::string_view raw_text) const {
    if (c.anchors.empty()) return {};
    const std::string folded = fold_latin_diacritics_impl(raw_text);
    auto pcs = word_pieces_scan(folded);
    const size_t w_cap = c.info.max_window_tokens > 0 ? c.info.max_window_tokens : 256;
    const size_t start = pcs.size() > w_cap ? (pcs.size() - w_cap) : 0;
    std::vector<std::string> words;
    for (size_t i = start; i < pcs.size(); ++i) {
        const std::string w = to_lower_str(strip_chars(pcs[i], "`'\"()[]{},;: "));
        if (w.size() >= 2) words.push_back(w);
    }

    auto fuzzy_cand = [&](std::string_view probe, bool allow_dist2) -> std::string_view {
        if (c.anchor_set.count(probe)) return {};
        if (auto it = c.compound_map.find(std::string(probe)); it != c.compound_map.end()) return it->second;
        const int max_d = (allow_dist2 && probe.size() >= 8) ? 2 : 1;
        const std::string padded = "^" + std::string(probe) + "$";
        std::unordered_map<uint32_t, int> counts;
        for (size_t i = 0; i + 3 <= padded.size(); ++i) {
            if (auto it = c.trigram_index.find(padded.substr(i, 3)); it != c.trigram_index.end()) {
                for (uint32_t ai : it->second) counts[ai] += 1;
            }
        }
        std::string_view best;
        std::pair<int, int> best_key{max_d + 1, 999};
        for (const auto &[ai, shared] : counts) {
            if (shared < 2) continue;
            const std::string &cand = c.anchors[ai];
            const bool has_sep = (cand.find('-') != std::string::npos || cand.find('_') != std::string::npos ||
                                  cand.find('.') != std::string::npos);
            const std::string cand_norm = has_sep ? strip_non_alnum(cand) : cand;
            const int d1 = damerau_levenshtein(probe, cand, max_d);
            const int d2 = (cand_norm != cand) ? damerau_levenshtein(probe, cand_norm, max_d) : d1;
            const int d = std::min(d1, d2);
            if (d <= max_d) {
                const int max_len = static_cast<int>(std::max(probe.size(), cand_norm.size()));
                if (d == 2 && (1.0 - static_cast<double>(d) / max_len) < 0.78) continue;
                const std::pair<int, int> sk{d, std::abs(static_cast<int>(probe.size()) - static_cast<int>(cand_norm.size()))};
                if (sk < best_key) {
                    best_key = sk;
                    best = cand;
                }
            }
        }
        return best;
    };

    static const std::unordered_set<std::string_view> kBrandParts = {
        "craft", "kitty", "flare", "chonk", "grok", "hermes", "claude", "gemini", "mistral", "selene",
        "tekken", "halogen", "crucible", "gufo", "basalt", "strata", "exllama", "vertex", "firebase",
        "fastmcp", "anthropic", "llama"
    };
    static const std::unordered_set<std::string_view> kTechShort = {"mcp", "api", "cli", "sdk", "app", "rpc"};

    std::vector<std::pair<std::string, std::string>> recovered;
    std::unordered_set<std::string> seen_canon;

    for (size_t i = 0; i < words.size(); ++i) {
        for (int span : {3, 2}) {
            if (i + static_cast<size_t>(span) > words.size()) continue;
            bool skip_span = false;
            std::string raw_joined, alpha_joined;
            for (int k = 0; k < span; ++k) {
                const std::string &sw = words[i + k];
                if (sw.find('_') != std::string::npos || sw.find('/') != std::string::npos) skip_span = true;
                for (char ch : sw) if (is_ascii_digit(ch)) skip_span = true;
                if (k > 0) raw_joined.push_back(' ');
                raw_joined += sw;
                alpha_joined += sw;
            }
            if (skip_span) continue;
            const std::string joined = strip_non_alnum(alpha_joined);
            if (joined.size() < 6) continue;
            if (auto it = c.compound_map.find(joined); it != c.compound_map.end() && !seen_canon.count(std::string(it->second))) {
                const std::string_view exact_comp = it->second;
                bool has_brand = false, all_common = true;
                for (int k = 0; k < span; ++k) {
                    const std::string &sw = words[i + k];
                    if (kBrandParts.count(sw)) has_brand = true;
                    if (!is_common_or_stdlib_word(sw) && !kTechShort.count(sw)) all_common = false;
                }
                if (joined != "fastmcp" && joined != "llamaserver" && joined != "llamacpp" && !has_brand && all_common) continue;
                bool sep_all_common = false;
                if (exact_comp.find_first_of("._-") != std::string_view::npos) {
                    sep_all_common = true;
                    size_t st = 0;
                    for (size_t p = 0; p <= exact_comp.size(); ++p) {
                        if (p == exact_comp.size() || exact_comp[p] == '.' || exact_comp[p] == '_' || exact_comp[p] == '-') {
                            const auto cp = exact_comp.substr(st, p - st);
                            if (!cp.empty() && !is_common_or_stdlib_word(cp) && !kTechShort.count(cp)) {
                                sep_all_common = false;
                                break;
                            }
                            st = p + 1;
                        }
                    }
                }
                if (sep_all_common) continue;
                seen_canon.emplace(exact_comp);
                recovered.emplace_back(raw_joined, std::string(exact_comp));
            } else if (span == 2 && joined.size() >= 8 && !is_common_or_stdlib_word(joined)) {
                if (!is_single_common_word(words[i]) || !is_single_common_word(words[i + 1])) {
                    const auto cand = fuzzy_cand(joined, false);
                    if (!cand.empty() && cand.size() >= 7 && !seen_canon.count(std::string(cand))) {
                        seen_canon.emplace(cand);
                        recovered.emplace_back(raw_joined, std::string(cand));
                    }
                }
            }
        }
    }

    for (const std::string &w : words) {
        bool bad = (w.find('_') != std::string::npos || w.find('/') != std::string::npos);
        for (char ch : w) if (is_ascii_digit(ch)) bad = true;
        if (bad) continue;
        const std::string_view w_clean = (w.size() >= 2 && w[0] == '-' && w[1] == '-') ? strip_chars(w, "-") : std::string_view(w);
        if (w_clean.size() < 5 || c.anchor_set.count(w) || c.anchor_set.count(w_clean)) continue;
        if (stop_words_.count(w_clean) || is_common_or_stdlib_word(w_clean)) continue;
        const auto cand = fuzzy_cand(w, true);
        if (!cand.empty() && !seen_canon.count(std::string(cand))) {
            seen_canon.emplace(cand);
            recovered.emplace_back(w, std::string(cand));
        }
    }
    return recovered;
}

std::vector<FafEngramRouter::RankedRec> FafEngramRouter::score_tokens(const CartRuntime &c,
                                                                      const std::vector<int32_t> &tids,
                                                                      int top_m) const {
    if (c.n_postings == 0 || tids.empty()) return {};
    const size_t w_cap = c.info.max_window_tokens > 0 ? c.info.max_window_tokens : 256;
    const size_t w_start = (tids.size() > w_cap) ? (tids.size() - w_cap) : 0;
    const uint32_t max_id = (1u << c.info.bits_per_token) - 1u;

    struct Key128 {
        uint32_t hi;
        uint64_t lo;
        bool operator<(const Key128 &o) const { return hi < o.hi || (hi == o.hi && lo < o.lo); }
        bool operator==(const Key128 &o) const { return hi == o.hi && lo == o.lo; }
    };

    std::vector<Key128> query_keys;
    query_keys.reserve((tids.size() - w_start) * 4);
    int32_t win[4] = {0, 0, 0, 0};
    int wn = 0;
    for (size_t i = w_start; i < tids.size(); ++i) {
        const int32_t t = tids[i];
        if (t < static_cast<int32_t>(c.info.control_threshold) || static_cast<uint32_t>(t) > max_id) {
            wn = 0;
            continue;
        }
        if (wn < 4) {
            win[wn++] = t;
        } else {
            win[0] = win[1];
            win[1] = win[2];
            win[2] = win[3];
            win[3] = t;
        }
        for (int ord = 1; ord <= wn; ++ord) {
            const uint32_t t0 = static_cast<uint32_t>(win[wn - ord]);
            const uint32_t t1 = (ord >= 2) ? static_cast<uint32_t>(win[wn - ord + 1]) : 0;
            const uint32_t t2 = (ord >= 3) ? static_cast<uint32_t>(win[wn - ord + 2]) : 0;
            const uint32_t t3 = (ord >= 4) ? static_cast<uint32_t>(win[wn - ord + 3]) : 0;
            auto [hi, lo] = pack_exact_key(ord, t0, t1, t2, t3, static_cast<int>(c.info.bits_per_token));
            query_keys.push_back({hi, lo});
        }
    }
    std::sort(query_keys.begin(), query_keys.end());
    query_keys.erase(std::unique(query_keys.begin(), query_keys.end()), query_keys.end());
    if (query_keys.empty()) return {};

    struct RecAccum {
        double score = 0.0;
        bool has_anchor = false;
        bool has_specialist = false;
    };
    std::unordered_map<uint32_t, RecAccum> per_rec;
    uint64_t anchor_hits = 0;
    bool has_any_spec = false;

    for (const Key128 &k : query_keys) {
        size_t l = 0, r = c.n_postings;
        while (l < r) {
            const size_t m = l + (r - l) / 2;
            const auto &p = c.postings[m];
            if (p.key_hi < k.hi || (p.key_hi == k.hi && p.key_lo < k.lo)) l = m + 1;
            else r = m;
        }
        while (l < c.n_postings && c.postings[l].key_hi == k.hi && c.postings[l].key_lo == k.lo) {
            const EngramPosting24 &row = c.postings[l++];
            const double idf_w = static_cast<double>(row.idf_x256) / 256.0;
            const uint32_t fl = row.flags;
            if (fl & kEngramFlagDomainAnchor) {
                ++anchor_hits;
                if (row.record_id != kEngramNoRecord) {
                    auto &acc = per_rec[row.record_id];
                    acc.has_anchor = true;
                    if ((fl & kEngramFlagSpecialistAnchor) || !c.info.has_specialist_flag) {
                        acc.has_specialist = true;
                        has_any_spec = true;
                    }
                }
            } else if ((fl & kEngramFlagSpecialistAnchor) && row.record_id != kEngramNoRecord) {
                per_rec[row.record_id].has_specialist = true;
                has_any_spec = true;
            }
            if (row.record_id != kEngramNoRecord) {
                per_rec[row.record_id].score += idf_w;
            }
        }
    }

    if (anchor_hits == 0) return {};

    std::vector<RankedRec> out;
    out.reserve(per_rec.size());
    for (const auto &[rid, acc] : per_rec) {
        if (!acc.has_anchor) continue;
        double sc = acc.score;
        if (has_any_spec && acc.has_specialist) sc *= 1.35;
        if (sc >= static_cast<double>(c.info.tau_activate)) {
            sc = std::round(sc * 10000.0) / 10000.0;
            out.push_back({rid, static_cast<float>(sc), acc.has_specialist});
        }
    }
    std::sort(out.begin(), out.end(), [](const RankedRec &a, const RankedRec &b) {
        if (a.score != b.score) return a.score > b.score;
        return a.local_rec_id < b.local_rec_id;
    });
    if (out.size() > static_cast<size_t>(top_m)) out.resize(static_cast<size_t>(top_m));
    return out;
}

std::vector<EngramRouteHit> FafEngramRouter::route(std::string_view user_text, int top_k, int max_tokens,
                                                   const std::vector<uint32_t> *card_rows) const {
    if (carts_.empty() || user_text.empty() || top_k <= 0) return {};
    const std::string prompt_low = to_lower_str(user_text);
    const bool trouble = is_troubleshoot_query(prompt_low);
    const std::vector<int32_t> tids = CanonicalLexicalTokenizer::encode(user_text);
    const int cand_pool_k = std::max(top_k * 3, 10);

    struct Cand {
        uint32_t c_idx = 0;
        uint32_t local_id = 0;
        float score = 0.0f;
        bool specialist = false;
    };
    std::unordered_map<uint64_t, Cand> cand_map;
    float best_exact = 0.0f;

    auto add_ranked = [&](uint32_t ci, const std::vector<RankedRec> &ranked, bool force_spec) {
        const auto &c = carts_[ci];
        for (const auto &r : ranked) {
            float sc = r.score;
            if (trouble && r.local_rec_id < c.titles_lower.size() &&
                is_troubleshoot_title(c.titles_lower[r.local_rec_id])) {
                sc = static_cast<float>(std::round(static_cast<double>(sc) * 1.42 * 10000.0) / 10000.0);
            }
            const uint64_t key = (static_cast<uint64_t>(ci) << 32) | r.local_rec_id;
            const auto it = cand_map.find(key);
            if (it == cand_map.end() || sc > it->second.score) {
                cand_map[key] = {ci, r.local_rec_id, sc, r.specialist || force_spec};
            }
        }
    };

    for (uint32_t ci = 0; ci < carts_.size(); ++ci) {
        auto ranked = score_tokens(carts_[ci], tids, cand_pool_k);
        if (!ranked.empty()) {
            add_ranked(ci, ranked, false);
            for (const auto &kv : cand_map) best_exact = std::max(best_exact, kv.second.score);
        }
    }

    if ((cand_map.empty() || best_exact < 12.0f) && has_unmatched_typo_candidate(user_text)) {
        for (uint32_t ci = 0; ci < carts_.size(); ++ci) {
            const auto snaps = fuzzy_recover_anchors(carts_[ci], user_text);
            if (!snaps.empty()) {
                std::string aug(user_text);
                for (const auto &[raw_span, canon] : snaps) {
                    aug.push_back(' ');
                    aug += canon;
                }
                const auto aug_tids = CanonicalLexicalTokenizer::encode(aug);
                auto ranked2 = score_tokens(carts_[ci], aug_tids, cand_pool_k);
                if (!ranked2.empty()) add_ranked(ci, ranked2, true);
            }
        }
    }

    if (cand_map.empty()) return {};

    std::vector<Cand> cands;
    cands.reserve(cand_map.size());
    for (const auto &[k, v] : cand_map) cands.push_back(v);
    std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.c_idx != b.c_idx) return a.c_idx < b.c_idx;
        return a.local_id < b.local_id;
    });

    const float top_global = cands.front().score;
    std::vector<bool> picked(cands.size(), false);
    std::vector<Cand> ordered;
    ordered.reserve(cands.size());

    const uint32_t primary_c_idx = cands[0].c_idx;
    ordered.push_back(cands[0]);
    picked[0] = true;

    size_t sec_i = cands.size();
    const float sec_floor = std::max(12.0f, top_global * 0.07f);
    for (size_t i = 1; i < cands.size(); ++i) {
        if (cands[i].c_idx != primary_c_idx && cands[i].specialist && cands[i].score >= sec_floor) {
            sec_i = i;
            break;
        }
    }
    if (sec_i < cands.size()) {
        if (cands.size() >= 2 && cands[1].c_idx == primary_c_idx && cands[1].score >= top_global * 0.50f && top_k >= 3) {
            ordered.push_back(cands[1]);
            picked[1] = true;
        }
        ordered.push_back(cands[sec_i]);
        picked[sec_i] = true;
    }
    for (size_t i = 0; i < cands.size(); ++i) {
        if (!picked[i]) ordered.push_back(cands[i]);
    }

    std::vector<EngramRouteHit> out;
    int used_toks = 0;
    for (const auto &cd : ordered) {
        if (static_cast<int>(out.size()) >= top_k) break;
        const auto &c = carts_[cd.c_idx];
        const uint32_t gid = c.info.card_start + cd.local_id;
        const uint32_t n_rows = (card_rows && gid < card_rows->size()) ? (*card_rows)[gid] : 0;
        if (!out.empty() && max_tokens > 0 && n_rows > 0 && used_toks + static_cast<int>(n_rows) > max_tokens) continue;
        EngramRouteHit h;
        h.global_card_id = gid;
        h.cartridge_idx = cd.c_idx;
        h.local_rec_id = cd.local_id;
        h.n_rows = n_rows;
        h.score = cd.score;
        h.specialist_anchored = cd.specialist;
        h.slug = c.info.slug;
        if (cd.local_id < c.titles_lower.size()) h.title = std::string(c.titles_lower[cd.local_id]);
        used_toks += static_cast<int>(n_rows);
        out.push_back(std::move(h));
    }
    return out;
}

FafEngramStore::~FafEngramStore() {
    if (fd_ >= 0) ::close(fd_);
}

void FafEngramStore::open(const std::string &path, uint64_t engram_offset, uint64_t engram_bytes) {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    path_ = path;
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    FAF_CHECK(fd_ >= 0, "FafEngramStore: failed to open '", path, "': ", std::strerror(errno));
    base_offset_ = engram_offset;

    io::pread_all(fd_, &hdr_, sizeof(hdr_), base_offset_, "FafEngramStore header");
    FAF_CHECK(std::memcmp(hdr_.magic, kEngramMagic, 8) == 0, "FafEngramStore '", path, "': bad FAFENGRM magic");
    FAF_CHECK(hdr_.version == kEngramVersion, "FafEngramStore '", path, "': unsupported version ", hdr_.version);
    FAF_CHECK(hdr_.header_hash == faf_hash64(&hdr_, 120), "FafEngramStore '", path, "': header hash mismatch");
    FAF_CHECK(engram_bytes == 0 || hdr_.total_bytes == engram_bytes,
              "FafEngramStore '", path, "': header total_bytes=", hdr_.total_bytes, " != ", engram_bytes);
    blob_bytes_ = hdr_.total_bytes;

    FAF_CHECK(hdr_.meta_bytes >= 8, "FafEngramStore: meta section too small");
    std::vector<uint8_t> mbuf(static_cast<size_t>(hdr_.meta_bytes));
    io::pread_all(fd_, mbuf.data(), mbuf.size(), base_offset_ + hdr_.meta_off, "FafEngramStore meta");
    const uint32_t htoks = load32_le(mbuf.data());
    const uint32_t json_len = load32_le(mbuf.data() + 4);
    const size_t ids_off = 8;
    const size_t ids_bytes = static_cast<size_t>(htoks) * sizeof(int32_t);
    FAF_CHECK(ids_off + ids_bytes + json_len <= mbuf.size(), "FafEngramStore: corrupted meta framing");
    header_ids_.resize(htoks);
    if (ids_bytes > 0) std::memcpy(header_ids_.data(), mbuf.data() + ids_off, ids_bytes);
    meta_json_.assign(reinterpret_cast<const char *>(mbuf.data() + ids_off + ids_bytes), json_len);

    FAF_CHECK(hdr_.card_table_bytes == static_cast<uint64_t>(hdr_.n_cards) * sizeof(FafEngramCardEntry),
              "FafEngramStore: bad card table bytes");
    cards_.resize(hdr_.n_cards);
    if (!cards_.empty()) {
        io::pread_all(fd_, cards_.data(), static_cast<size_t>(hdr_.card_table_bytes),
                      base_offset_ + hdr_.card_table_off, "FafEngramStore card_table");
    }
    card_rows_.resize(cards_.size());
    for (size_t i = 0; i < cards_.size(); ++i) card_rows_[i] = cards_[i].n_rows;

    std::vector<uint8_t> rbuf(static_cast<size_t>(hdr_.router_bytes));
    if (!rbuf.empty()) {
        io::pread_all(fd_, rbuf.data(), rbuf.size(), base_offset_ + hdr_.router_off, "FafEngramStore router");
    }
    router_.load_from_bytes(std::move(rbuf));
}

std::vector<EngramRouteHit> FafEngramStore::route(std::string_view user_text, int top_k, int max_tokens) const {
    return router_.route(user_text, top_k, max_tokens, &card_rows_);
}

void FafEngramStore::read_card_slice(uint32_t global_card_id, std::vector<uint8_t> &out) const {
    FAF_CHECK(global_card_id < cards_.size(), "FafEngramStore: bad card id ", global_card_id);
    const auto &e = cards_[global_card_id];
    out.resize(e.slice_bytes);
    if (e.slice_bytes > 0) {
        io::pread_all(fd_, out.data(), e.slice_bytes, base_offset_ + e.slice_rel_off, "FafEngramStore read_card_slice");
    }
}

namespace {

std::vector<uint8_t> pack_meta_section(const std::vector<int32_t> &header_ids, const std::string &meta_json) {
    const uint32_t htoks = static_cast<uint32_t>(header_ids.size());
    const uint32_t jlen = static_cast<uint32_t>(meta_json.size());
    const size_t raw = 8 + static_cast<size_t>(htoks) * 4 + jlen;
    std::vector<uint8_t> buf(align_up(raw, kEngramSliceAlign), 0);
    std::memcpy(buf.data(), &htoks, 4);
    std::memcpy(buf.data() + 4, &jlen, 4);
    if (htoks > 0) std::memcpy(buf.data() + 8, header_ids.data(), static_cast<size_t>(htoks) * 4);
    if (jlen > 0) std::memcpy(buf.data() + 8 + static_cast<size_t>(htoks) * 4, meta_json.data(), jlen);
    return buf;
}

}  // namespace

void FafEngramStore::write_standalone(const std::string &out_path, const FafEngramHeader &hdr_tmpl,
                                      const std::vector<int32_t> &header_ids, const std::string &meta_json,
                                      const std::vector<uint8_t> &router_blob,
                                      const std::vector<FafEngramCardEntry> &cards,
                                      const std::vector<uint8_t> &slices_blob) {
    FafEngramHeader hdr = hdr_tmpl;
    std::memcpy(hdr.magic, kEngramMagic, 8);
    hdr.version = kEngramVersion;
    const std::vector<uint8_t> meta_sec = pack_meta_section(header_ids, meta_json);
    uint64_t cur = align_up(sizeof(FafEngramHeader), kEngramSliceAlign);
    hdr.meta_off = cur;
    hdr.meta_bytes = meta_sec.size();
    cur = align_up(cur + hdr.meta_bytes, kEngramSliceAlign);
    hdr.router_off = cur;
    hdr.router_bytes = router_blob.size();
    cur = align_up(cur + hdr.router_bytes, kEngramSliceAlign);
    hdr.card_table_off = cur;
    hdr.card_table_bytes = static_cast<uint64_t>(cards.size()) * sizeof(FafEngramCardEntry);
    cur = align_up(cur + hdr.card_table_bytes, kEngramSliceAlign);
    hdr.slices_off = cur;
    hdr.slices_bytes = slices_blob.size();
    cur = align_up(cur + hdr.slices_bytes, kEngramSliceAlign);
    hdr.total_bytes = cur;
    hdr.header_hash = faf_hash64(&hdr, 120);

    const int fd = ::open(out_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    FAF_CHECK(fd >= 0, "write_standalone: failed to open '", out_path, "'");
    FAF_CHECK(::ftruncate(fd, static_cast<off_t>(hdr.total_bytes)) == 0, "write_standalone: ftruncate failed");
    io::pwrite_all(fd, &hdr, sizeof(hdr), 0, "engram hdr");
    io::pwrite_all(fd, meta_sec.data(), meta_sec.size(), hdr.meta_off, "engram meta");
    if (!router_blob.empty()) io::pwrite_all(fd, router_blob.data(), router_blob.size(), hdr.router_off, "engram router");
    if (!cards.empty()) io::pwrite_all(fd, cards.data(), static_cast<size_t>(hdr.card_table_bytes), hdr.card_table_off, "engram cards");
    if (!slices_blob.empty()) io::pwrite_all(fd, slices_blob.data(), slices_blob.size(), hdr.slices_off, "engram slices");
    FAF_CHECK(::fdatasync(fd) == 0, "write_standalone: fdatasync failed");
    ::close(fd);
}

FafEngramWriter::FafEngramWriter(const std::string &out_path, const FafEngramHeader &hdr_tmpl,
                                 const std::vector<int32_t> &header_ids, const std::string &meta_json,
                                 const std::vector<uint8_t> &router_blob, uint32_t n_cards)
    : path_(out_path), hdr_(hdr_tmpl), cards_(n_cards) {
    std::memcpy(hdr_.magic, kEngramMagic, 8);
    hdr_.version = kEngramVersion;
    hdr_.n_cards = n_cards;
    const std::vector<uint8_t> meta_sec = pack_meta_section(header_ids, meta_json);

    uint64_t cur = align_up(sizeof(FafEngramHeader), kEngramSliceAlign);
    hdr_.meta_off = cur;
    hdr_.meta_bytes = meta_sec.size();
    cur = align_up(cur + hdr_.meta_bytes, kEngramSliceAlign);
    hdr_.router_off = cur;
    hdr_.router_bytes = router_blob.size();
    cur = align_up(cur + hdr_.router_bytes, kEngramSliceAlign);
    hdr_.card_table_off = cur;
    hdr_.card_table_bytes = static_cast<uint64_t>(n_cards) * sizeof(FafEngramCardEntry);
    cur = align_up(cur + hdr_.card_table_bytes, kEngramSliceAlign);
    hdr_.slices_off = cur;
    cur_slices_rel_ = cur;

    fd_ = ::open(out_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    FAF_CHECK(fd_ >= 0, "FafEngramWriter: failed to open '", out_path, "': ", std::strerror(errno));
    io::pwrite_all(fd_, meta_sec.data(), meta_sec.size(), hdr_.meta_off, "engram meta");
    if (!router_blob.empty()) io::pwrite_all(fd_, router_blob.data(), router_blob.size(), hdr_.router_off, "engram router");
}

FafEngramWriter::~FafEngramWriter() {
    if (fd_ >= 0) ::close(fd_);
}

void FafEngramWriter::append_card_slice(uint32_t card_idx, uint16_t cartridge_idx, uint16_t local_rec_id,
                                          uint32_t n_rows, uint32_t flags, const uint8_t *data, size_t bytes,
                                          uint64_t tok_seq_hash) {
    FAF_CHECK(!finished_ && fd_ >= 0, "FafEngramWriter: append after finish");
    FAF_CHECK(card_idx < cards_.size(), "FafEngramWriter: bad card index ", card_idx);
    FAF_CHECK(cur_slices_rel_ % kEngramSliceAlign == 0, "FafEngramWriter: unaligned slice cursor");
    auto &e = cards_[card_idx];
    e.slice_rel_off = cur_slices_rel_;
    e.slice_bytes = static_cast<uint32_t>(bytes);
    e.n_rows = n_rows;
    e.cartridge_idx = cartridge_idx;
    e.local_rec_id = local_rec_id;
    e.flags = flags;
    e.slice_hash = (bytes > 0) ? faf_hash64(data, bytes) : 0;
    e.reserved0 = tok_seq_hash;

    if (bytes > 0) {
        io::pwrite_all(fd_, data, bytes, e.slice_rel_off, "FafEngramWriter card slice");
        (void)::posix_fadvise(fd_, static_cast<off_t>(e.slice_rel_off), static_cast<off_t>(bytes), POSIX_FADV_DONTNEED);
    }
    cur_slices_rel_ = align_up(cur_slices_rel_ + bytes, kEngramSliceAlign);
}

uint64_t FafEngramWriter::finish() {
    FAF_CHECK(!finished_ && fd_ >= 0, "FafEngramWriter: finish called twice");
    hdr_.slices_bytes = cur_slices_rel_ - hdr_.slices_off;
    hdr_.total_bytes = align_up(cur_slices_rel_, kEngramSliceAlign);
    FAF_CHECK(::ftruncate(fd_, static_cast<off_t>(hdr_.total_bytes)) == 0, "FafEngramWriter: ftruncate failed");
    hdr_.header_hash = faf_hash64(&hdr_, 120);
    io::pwrite_all(fd_, &hdr_, sizeof(hdr_), 0, "FafEngramWriter hdr");
    if (!cards_.empty()) {
        io::pwrite_all(fd_, cards_.data(), static_cast<size_t>(hdr_.card_table_bytes), hdr_.card_table_off,
                       "FafEngramWriter card_table");
    }
    FAF_CHECK(::fdatasync(fd_) == 0, "FafEngramWriter: fdatasync failed: ", std::strerror(errno));
    ::close(fd_);
    fd_ = -1;
    finished_ = true;
    return hdr_.total_bytes;
}

}  // namespace faf

