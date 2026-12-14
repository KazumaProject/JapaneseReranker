#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace nrv4 {

// Live-verified SentencePiece 0.2.1 ID layout for NRV4:
//   0 = <pad>, 1 = <unk>, 2 = <s> ([BOS_CAND]), 3 = </s> ([EOS]), 4 = [SEP],
//   5 = [STYLE_STD], 6 = [STYLE_KANA], 7 = [STYLE_FORMAL], 8 = [STYLE_NONE],
//   9..264 = <0x00>..<0xFF>, 265..V-1 = normal pieces
constexpr int32_t kTokPad = 0;
constexpr int32_t kTokUnk = 1;
constexpr int32_t kTokBosCand = 2;
constexpr int32_t kTokEos = 3;
constexpr int32_t kTokSep = 4;
constexpr int32_t kTokStyleStd = 5;
constexpr int32_t kTokStyleKana = 6;
constexpr int32_t kTokStyleFormal = 7;
constexpr int32_t kTokStyleNone = 8;
constexpr int32_t kTokByteBase = 9;
constexpr int32_t kTokNormalBase = 265;

constexpr uint16_t kFlagFlatTrie = 1u << 0;

struct FlatTrieHeader {
    uint32_t vocab_size;
    uint32_t num_nodes;
    uint32_t num_edges;
    float unk_score;
};
static_assert(sizeof(FlatTrieHeader) == 16, "FlatTrieHeader must be 16 bytes");

struct FlatTrieNode {
    int32_t token_id;
    float score;
    uint32_t child_offset;
    uint16_t child_count;
    uint16_t reserved;
};
static_assert(sizeof(FlatTrieNode) == 16, "FlatTrieNode must be 16 bytes");

struct FlatTrieEdge {
    uint32_t byte_val;
    uint32_t target_node;
};
static_assert(sizeof(FlatTrieEdge) == 8, "FlatTrieEdge must be 8 bytes");

inline int32_t style_id_to_token(uint8_t style_id) {
    switch (style_id) {
        case 1: return kTokStyleStd;
        case 2: return kTokStyleKana;
        case 3: return kTokStyleFormal;
        default: return kTokStyleNone;
    }
}

inline size_t utf8_char_len(unsigned char c) {
    if (c < 0x80) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

class UnigramTokenizer {
public:
    /// Zero-copy O(1) mmap bind for pre-serialized flat Unigram Trie (0 heap alloc, ~0.01 ms).
    bool load_flat_mmap(const uint8_t * data, size_t size, uint32_t vocab_size) {
        if (size < sizeof(FlatTrieHeader)) return false;
        FlatTrieHeader fh{};
        std::memcpy(&fh, data, sizeof(FlatTrieHeader));
        if (fh.vocab_size != vocab_size || fh.num_nodes == 0) return false;
        const size_t nodes_bytes = static_cast<size_t>(fh.num_nodes) * sizeof(FlatTrieNode);
        const size_t edges_bytes = static_cast<size_t>(fh.num_edges) * sizeof(FlatTrieEdge);
        if (sizeof(FlatTrieHeader) + nodes_bytes + edges_bytes > size) return false;

        vocab_size_ = vocab_size;
        unk_score_ = fh.unk_score;
        flat_num_nodes_ = fh.num_nodes;
        flat_num_edges_ = fh.num_edges;
        flat_nodes_ = reinterpret_cast<const FlatTrieNode *>(data + sizeof(FlatTrieHeader));
        flat_edges_ = reinterpret_cast<const FlatTrieEdge *>(data + sizeof(FlatTrieHeader) + nodes_bytes);
        use_flat_ = true;
        nodes_.clear();
        nodes_.shrink_to_fit();
        return true;
    }

    /// Legacy fallback: build dynamic trie from piece list.
    bool load_from_buffer(const uint8_t * data, size_t size, uint32_t vocab_size) {
        use_flat_ = false;
        flat_nodes_ = nullptr;
        flat_edges_ = nullptr;
        nodes_.clear();
        nodes_.emplace_back();
        vocab_size_ = vocab_size;
        float min_normal = 0.0f;
        bool have_normal = false;

        size_t off = 0;
        auto read_u32 = [&](uint32_t & out) -> bool {
            if (off + 4 > size) return false;
            std::memcpy(&out, data + off, 4);
            off += 4;
            return true;
        };
        auto read_u16 = [&](uint16_t & out) -> bool {
            if (off + 2 > size) return false;
            std::memcpy(&out, data + off, 2);
            off += 2;
            return true;
        };
        auto read_f32 = [&](float & out) -> bool {
            if (off + 4 > size) return false;
            std::memcpy(&out, data + off, 4);
            off += 4;
            return true;
        };

        uint32_t n_entries = 0;
        if (!read_u32(n_entries) || n_entries != vocab_size) return false;
        for (uint32_t id = 0; id < n_entries; ++id) {
            uint16_t plen = 0;
            float score = 0.0f;
            if (!read_u16(plen) || !read_f32(score) || off + plen > size) return false;
            const char * piece = reinterpret_cast<const char *>(data + off);
            off += plen;
            if (id >= static_cast<uint32_t>(kTokNormalBase) && plen > 0) {
                if (!have_normal || score < min_normal) {
                    min_normal = score;
                    have_normal = true;
                }
                insert_piece(piece, plen, static_cast<int32_t>(id), score);
            }
        }
        unk_score_ = have_normal ? (min_normal - 10.0f) : -10.0f;
        return true;
    }

    /// Exact SentencePiece 0.2.1 Unigram Viterbi (`identity`, `add_dummy_prefix=False`,
    /// `escape_whitespaces=True`, `byte_fallback=True`).
    void encode(const std::string & utf8_text,
                std::vector<int32_t> & out_ids,
                int32_t & out_byte_fb_count) const {
        out_ids.clear();
        out_byte_fb_count = 0;
        if (utf8_text.empty()) return;

        std::string escaped;
        escaped.reserve(utf8_text.size() + 16);
        for (unsigned char c : utf8_text) {
            if (c == 0x20) {
                escaped.push_back(static_cast<char>(0xE2));
                escaped.push_back(static_cast<char>(0x96));
                escaped.push_back(static_cast<char>(0x81));
            } else {
                escaped.push_back(static_cast<char>(c));
            }
        }

        const size_t n = escaped.size();
        const float kNegInf = -std::numeric_limits<float>::infinity();
        std::vector<float> best_score(n + 1, kNegInf);
        std::vector<int32_t> best_id(n + 1, -1);
        std::vector<int32_t> best_prev(n + 1, -1);
        best_score[0] = 0.0f;

        size_t pos = 0;
        while (pos < n) {
            const size_t cp_len = std::min(utf8_char_len(static_cast<unsigned char>(escaped[pos])), n - pos);
            const float cur_score = best_score[pos];
            if (cur_score > kNegInf) {
                bool has_single_node = false;
                int32_t trie_cur = 0;
                for (size_t j = pos; j < n; ++j) {
                    const uint8_t b = static_cast<uint8_t>(escaped[j]);
                    const int32_t nxt = use_flat_ ? find_child_flat(trie_cur, b) : find_child_dyn(trie_cur, b);
                    if (nxt < 0) break;
                    trie_cur = nxt;
                    const int32_t tid = use_flat_ ? flat_nodes_[trie_cur].token_id : nodes_[trie_cur].token_id;
                    if (tid >= 0) {
                        const float pscore = use_flat_ ? flat_nodes_[trie_cur].score : nodes_[trie_cur].score;
                        const size_t end_pos = j + 1;
                        if (end_pos == pos + cp_len) has_single_node = true;
                        const float cand_score = cur_score + pscore;
                        if (cand_score > best_score[end_pos]) {
                            best_score[end_pos] = cand_score;
                            best_id[end_pos] = tid;
                            best_prev[end_pos] = static_cast<int32_t>(pos);
                        }
                    }
                }
                if (!has_single_node) {
                    const size_t end_pos = pos + cp_len;
                    const float cand_score = cur_score + unk_score_;
                    if (cand_score > best_score[end_pos]) {
                        best_score[end_pos] = cand_score;
                        best_id[end_pos] = kTokUnk;
                        best_prev[end_pos] = static_cast<int32_t>(pos);
                    }
                }
            }
            pos += cp_len;
        }

        struct Span { int32_t id; size_t start; size_t end; };
        std::vector<Span> spans;
        int32_t cur = static_cast<int32_t>(n);
        while (cur > 0 && best_prev[static_cast<size_t>(cur)] >= 0) {
            const int32_t prev = best_prev[static_cast<size_t>(cur)];
            spans.push_back(Span{best_id[static_cast<size_t>(cur)], static_cast<size_t>(prev), static_cast<size_t>(cur)});
            cur = prev;
        }
        std::reverse(spans.begin(), spans.end());

        out_ids.reserve(spans.size() + 8);
        for (const auto & sp : spans) {
            if (sp.id == kTokUnk) {
                for (size_t b = sp.start; b < sp.end; ++b) {
                    out_ids.push_back(kTokByteBase + static_cast<int32_t>(static_cast<unsigned char>(escaped[b])));
                    ++out_byte_fb_count;
                }
            } else {
                out_ids.push_back(sp.id);
            }
        }
    }

    uint32_t vocab_size() const { return vocab_size_; }

private:
    struct DynTrieNode {
        int32_t token_id = -1;
        float score = 0.0f;
        std::vector<std::pair<uint8_t, int32_t>> children;
    };

    inline int32_t find_child_flat(int32_t node_idx, uint8_t b) const {
        const FlatTrieNode & nd = flat_nodes_[node_idx];
        uint32_t lo = nd.child_offset;
        uint32_t hi = lo + nd.child_count;
        while (lo < hi) {
            const uint32_t mid = (lo + hi) >> 1;
            const uint32_t mv = flat_edges_[mid].byte_val;
            if (mv == b) return static_cast<int32_t>(flat_edges_[mid].target_node);
            if (mv < b) lo = mid + 1;
            else hi = mid;
        }
        return -1;
    }

    int32_t find_child_dyn(int32_t node_idx, uint8_t b) const {
        const auto & ch = nodes_[static_cast<size_t>(node_idx)].children;
        size_t lo = 0, hi = ch.size();
        while (lo < hi) {
            const size_t mid = (lo + hi) >> 1;
            if (ch[mid].first == b) return ch[mid].second;
            if (ch[mid].first < b) lo = mid + 1;
            else hi = mid;
        }
        return -1;
    }

    void insert_piece(const char * piece, uint16_t len, int32_t token_id, float score) {
        int32_t cur = 0;
        for (uint16_t i = 0; i < len; ++i) {
            const uint8_t b = static_cast<uint8_t>(piece[i]);
            int32_t nxt = find_child_dyn(cur, b);
            if (nxt < 0) {
                nxt = static_cast<int32_t>(nodes_.size());
                nodes_.emplace_back();
                auto & ch = nodes_[static_cast<size_t>(cur)].children;
                auto it = std::lower_bound(
                    ch.begin(), ch.end(), b,
                    [](const std::pair<uint8_t, int32_t> & p, uint8_t key) { return p.first < key; });
                ch.insert(it, {b, nxt});
            }
            cur = nxt;
        }
        nodes_[static_cast<size_t>(cur)].token_id = token_id;
        nodes_[static_cast<size_t>(cur)].score = score;
    }

    bool use_flat_ = false;
    uint32_t vocab_size_ = 0;
    float unk_score_ = -10.0f;
    uint32_t flat_num_nodes_ = 0;
    uint32_t flat_num_edges_ = 0;
    const FlatTrieNode * flat_nodes_ = nullptr;
    const FlatTrieEdge * flat_edges_ = nullptr;
    std::vector<DynTrieNode> nodes_;
};

}  // namespace nrv4
