#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace nrv4 {

constexpr uint32_t kSnlmMagic = 0x4D4C4E53u;  // "SNLM" LE
constexpr uint32_t kSnlmVersion = 1u;
constexpr uint32_t kQ4BlockSize = 32u;

// Exact 64-byte header matching python/nrv4/phase09_trackC_compress_sn.py
struct SnlmHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t vocab_size;
    uint16_t hidden_size;
    uint16_t n_layers;
    uint16_t n_unique_layers;
    uint16_t n_heads;
    uint16_t n_kv_heads;
    uint16_t ffn_dim;
    uint16_t emb_rank;
    uint16_t logz_hidden;
    uint16_t max_seq_len;
    uint16_t flags;         // 0x01=tie_emb, 0x02=weight_share_pairs, 0x04=emb_q4
    float rope_theta;
    float rms_eps;
    uint32_t vocab_offset;
    uint32_t weights_offset;
    uint32_t file_size;
    uint32_t crc32;
    uint32_t reserved0;
    uint32_t reserved1;
};
static_assert(sizeof(SnlmHeader) == 64, "SnlmHeader must be exactly 64 bytes");

struct Q4MatrixView {
    const uint8_t * qs = nullptr;   // [rows, cols / 2]
    const uint16_t * sc = nullptr;  // [rows, cols / 32] (IEEE-754 float16)
    uint32_t rows = 0;
    uint32_t cols = 0;
};

struct I8MatrixView {
    const int8_t * q = nullptr;     // [rows, cols]
    const float * sc = nullptr;     // [rows]
    uint32_t rows = 0;
    uint32_t cols = 0;
};

struct SnlmEmbView {
    bool is_q4 = false;
    Q4MatrixView u_q4;
    I8MatrixView u_i8;
    const float * v_proj = nullptr;  // [hidden, rank] or nullptr if rank == 0
    uint32_t rank = 0;
};

struct SnlmLayerView {
    const float * norm1 = nullptr;
    Q4MatrixView wq, wk, wv, wo;
    const float * norm2 = nullptr;
    Q4MatrixView w_gate, w_up, w_down;
};

struct SnlmMetrics {
    std::vector<float> scores;
    double elapsed_ms = 0.0;
    double prefix_ms = 0.0;
    double trie_ms = 0.0;
    double head_ms = 0.0;
    bool prefix_cache_hit = false;
    int32_t prefix_tokens = 0;
    int32_t trie_nodes = 0;
};

class SnlmRanker {
public:
    SnlmRanker() = default;
    ~SnlmRanker();

    SnlmRanker(const SnlmRanker &) = delete;
    SnlmRanker & operator=(const SnlmRanker &) = delete;

    bool load(const std::string & path, bool verify_crc32 = true);
    void unload();
    bool is_loaded() const { return mapped_ != nullptr; }
    const SnlmHeader & header() const { return hdr_; }

    /// Score K candidate token-id lists given [BOS]+left_ids prefix and right_ids suffix.
    /// Reuses cached prefix KV states automatically when prefix_ids matches previous call!
    SnlmMetrics score_token_ids(
        const std::vector<int32_t> & prefix_ids,
        const std::vector<std::vector<int32_t>> & cand_id_lists,
        const std::vector<int32_t> & suffix_ids,
        bool allow_prefix_cache = true);

    void set_threads(int32_t n_threads) { n_threads_ = (n_threads > 1) ? n_threads : 1; }
    void clear_prefix_cache();

    // Diagnostics / testing helpers
    std::string kernel_name() const;

private:
    int32_t n_threads_ = 1;
    void embed_lookup(int32_t tok_id, float * out_h) const;
    float target_dot(const float * h, int32_t tok_id) const;
    float predict_logz(const float * h) const;

    void run_layers_batched(
        const float * x_in,
        int32_t n_toks,
        const int32_t * pos_ids,
        const int32_t * parent_idx,   // -1 for root/prefix-attached, else ancestor index in [0..n_toks-1]; nullptr => standard causal [0..i]
        int32_t prefix_len,
        bool store_prefix_kv,
        float * h_out);

    SnlmHeader hdr_{};
    uint8_t * mapped_ = nullptr;
    size_t mapped_size_ = 0;
    int fd_ = -1;

    SnlmEmbView tok_emb_{};
    SnlmEmbView out_emb_{};
    bool tie_emb_ = true;
    std::vector<SnlmLayerView> unique_layers_;
    std::vector<uint32_t> layer_map_;
    const float * final_norm_ = nullptr;
    const float * logz_w1_ = nullptr;
    const float * logz_b1_ = nullptr;
    const float * logz_w2_ = nullptr;
    const float * logz_b2_ = nullptr;

    // Precomputed RoPE tables [max_seq_len, head_dim / 2]
    std::vector<float> rope_cos_;
    std::vector<float> rope_sin_;

    // Prefix KV Cache: [n_layers][prefix_len * kv_dim]
    std::vector<int32_t> cached_prefix_ids_;
    std::vector<float> cached_prefix_last_h_;  // [hidden_size]
    std::vector<std::vector<float>> prefix_k_;
    std::vector<std::vector<float>> prefix_v_;

    // Reusable scratch buffers (zero heap churn after warmup)
    std::vector<float> buf_x_;
    std::vector<float> buf_norm_;
    std::vector<float> buf_q_;
    std::vector<float> buf_k_;
    std::vector<float> buf_v_;
    std::vector<float> buf_att_;
    std::vector<float> buf_proj_;
    std::vector<float> buf_gate_;
    std::vector<float> buf_up_;
    std::vector<float> buf_down_;
    std::vector<float> buf_att_scores_;
    std::vector<int8_t> buf_xq_;
    std::vector<float> buf_xs_;
};

}  // namespace nrv4
