#pragma once

#include "nrv4_tokenizer.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace nrv4 {

constexpr uint32_t kNrv4Magic = 0x3456524Eu;  // "NRV4" LE
constexpr uint32_t kNrv4Version = 1u;

// Exact 64-byte header (4+4+4 + 20 + 12 + 20 = 64 bytes, naturally aligned, zero padding).
struct Nrv4Header {
    uint32_t magic;
    uint32_t version;
    uint32_t vocab_size;
    uint16_t d_emb;
    uint16_t hidden_size;
    uint16_t l_ctx;
    uint16_t l_cand;
    uint16_t n_heads;
    uint16_t ffn_dim;
    uint16_t n_styles;
    uint16_t max_ctx_len;
    uint16_t max_cand_len;
    uint16_t flags;
    float score_scale;
    float rope_theta;
    float rms_norm_eps;
    uint32_t vocab_offset;
    uint32_t weights_offset;
    uint32_t file_size;
    uint32_t crc32;
    uint32_t reserved;
};
static_assert(sizeof(Nrv4Header) == 64, "Nrv4Header must be exactly 64 bytes");

enum class KernelMode : int32_t {
    AUTO = 0,
    SDOT = 1,
    NEON_FALLBACK = 2,
    SCALAR = 3,
};

struct RankerOptions {
    int32_t n_threads = 1;
    int32_t max_left_chars = 64;
    int32_t max_right_chars = 24;
    int32_t max_right_tokens = 36;
    int32_t trie_arena_cap = 256;
    KernelMode kernel_mode = KernelMode::AUTO;
    bool verify_crc32 = true;
};

struct ScoreMetrics {
    std::vector<float> scores;
    std::vector<int32_t> token_lengths;
    std::vector<int32_t> byte_fallback_counts;
    double elapsed_ms = 0.0;
    double tokenize_ms = 0.0;
    double context_ms = 0.0;
    double candidate_ms = 0.0;
    double backbone_ms = 0.0;
    double head_ms = 0.0;
    bool context_cache_hit = false;
    bool timed_out = false;
    bool fallback_overflow = false;
    int32_t ctx_tokens = 0;
    int32_t total_trie_nodes = 0;
    int32_t sub_batches = 0;
};

struct ContextCacheKey {
    std::vector<int32_t> left_tokens;
    std::vector<int32_t> right_tokens;
    uint8_t style_id = 0;
    uint64_t model_generation = 0;

    bool operator==(const ContextCacheKey & o) const {
        return style_id == o.style_id &&
               model_generation == o.model_generation &&
               left_tokens == o.left_tokens &&
               right_tokens == o.right_tokens;
    }
};

struct QuantLinearView {
    const int8_t * weights = nullptr;  // [out_dim, in_dim]
    const float * scales = nullptr;    // [out_dim]
    uint32_t in_dim = 0;
    uint32_t out_dim = 0;
};

struct CtxLayerView {
    const float * norm1 = nullptr;
    QuantLinearView wq, wk, wv, wo;
    const float * norm2 = nullptr;
    QuantLinearView w_up, w_down;
};

struct CandLayerView {
    const float * norm1 = nullptr;
    QuantLinearView sq, sk, sv, so;
    const float * norm2 = nullptr;
    QuantLinearView cq, ck, cv, co;
    const float * norm3 = nullptr;
    QuantLinearView w_up, w_down;
};

class BoundedThreadPool {
public:
    BoundedThreadPool() = default;
    ~BoundedThreadPool() { shutdown(); }

    BoundedThreadPool(const BoundedThreadPool &) = delete;
    BoundedThreadPool & operator=(const BoundedThreadPool &) = delete;

    void init(int32_t n_threads);
    void shutdown();
    int32_t size() const { return n_threads_; }

    /// Runs `fn(tid, n_threads)` in parallel (when n_threads <= 1, runs directly on caller thread).
    void parallel_for_chunks(int32_t total_items, const std::function<void(int32_t, int32_t)> & fn);

private:
    void worker_loop(int32_t tid);

    int32_t n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::atomic<uint64_t> epoch_{0};
    std::atomic<int32_t> remaining_{0};
    std::atomic<bool> stop_{false};
    int32_t cur_total_ = 0;
    const std::function<void(int32_t, int32_t)> * cur_fn_ = nullptr;
};

class DirectNeuralRanker {
public:
    DirectNeuralRanker() = default;
    ~DirectNeuralRanker() { unload(); }

    DirectNeuralRanker(const DirectNeuralRanker &) = delete;
    DirectNeuralRanker & operator=(const DirectNeuralRanker &) = delete;

    /// Zero-copy mmap load from file path (default filesDir path).
    bool load_file(const std::string & path, const RankerOptions & opts = {});

    /// Page-aligned zero-copy mmap load from file descriptor + offset (Android 4KB/16KB AssetFileDescriptor safe).
    bool load_fd_offset(int fd, uint64_t start_offset, uint64_t byte_length, const RankerOptions & opts = {});

    void unload();
    void invalidate_context_cache() { ctx_cache_valid_ = false; }

    bool is_loaded() const { return loaded_; }
    const Nrv4Header & header() const { return hdr_; }
    const UnigramTokenizer & tokenizer() const { return tokenizer_; }
    uint64_t model_generation() const { return model_generation_; }
    const char * active_kernel_name() const;

    /// Exact batch-independent TCDR scoring with context cache & cooperative cancellation.
    ScoreMetrics score(
        const std::string & left,
        const std::string & right,
        const std::vector<std::string> & candidates,
        uint8_t style_id = 0,
        double timeout_ms = 0.0,
        const std::atomic<int64_t> * cancel_revision = nullptr,
        int64_t expected_revision = 0);

    static uint32_t compute_crc32(const uint8_t * data, size_t len);
    static bool runtime_has_sdot();
    static std::string clip_left_utf8(const std::string & s, int32_t max_chars);
    static std::string clip_right_utf8(const std::string & s, int32_t max_chars);

private:
    bool init_from_mapped_memory(const uint8_t * base, size_t len, const RankerOptions & opts);
    void allocate_arena();
    void run_linear_int8(const float * x, int32_t rows, const QuantLinearView & w, float * y);

    bool loaded_ = false;
    RankerOptions opts_{};
    Nrv4Header hdr_{};
    uint64_t model_generation_ = 0;
    KernelMode resolved_kernel_ = KernelMode::SCALAR;

    // mmap state
    void * map_ptr_ = nullptr;
    size_t map_len_ = 0;
    const uint8_t * file_base_ = nullptr;
    size_t file_len_ = 0;

    UnigramTokenizer tokenizer_;

    // Weight views into mmap buffer (zero copy)
    const int8_t * emb_weights_ = nullptr;   // [V, d_emb]
    const float * emb_scales_ = nullptr;     // [V]
    bool has_proj_ = false;
    QuantLinearView w_proj_;
    std::vector<CtxLayerView> ctx_layers_;
    std::vector<CandLayerView> cand_layers_;
    const float * final_norm_ = nullptr;
    const float * w_score_ = nullptr;        // [H] (v1 head)
    const float * e_style_head_ = nullptr;   // [n_styles, H] (v1 head)
    float b_score_ = 0.0f;

    // SN-TCDR head views (NRV4 flag 0x02)
    bool is_sn_tcdr_ = false;
    bool has_out_proj_ = false;
    QuantLinearView w_out_proj_;             // [d_emb, H] when H != d_emb
    const float * vocab_bias_ = nullptr;     // [V]
    const float * logz_w1_ = nullptr;        // [32, H]
    const float * logz_b1_ = nullptr;        // [32]
    const float * logz_w2_ = nullptr;        // [32]
    float logz_b2_ = 0.0f;

    // Precomputed RoPE cos/sin tables [max_pos, d_head/2]
    std::vector<float> rope_cos_;
    std::vector<float> rope_sin_;

    // Context cache state
    bool ctx_cache_valid_ = false;
    ContextCacheKey ctx_cache_key_{};
    int32_t cached_t_ctx_ = 0;

    // Pre-allocated single contiguous scratch arena (zero heap alloc during score())
    std::vector<uint8_t> arena_buf_;
    // Arena pointers:
    float * cached_cross_k_ = nullptr;  // [l_cand, max_ctx, H]
    float * cached_cross_v_ = nullptr;  // [l_cand, max_ctx, H]
    float * buf_x_ = nullptr;           // [max_tok, H]
    float * buf_norm_ = nullptr;        // [max_tok, H]
    float * buf_q_ = nullptr;           // [max_tok, H]
    float * buf_k_ = nullptr;           // [max_tok, H]
    float * buf_v_ = nullptr;           // [max_tok, H]
    float * buf_o_ = nullptr;           // [max_tok, H]
    float * buf_ffn_ = nullptr;         // [max_tok, ffn_dim]
    float * buf_attn_ = nullptr;        // [n_heads, max_tok, max_kv]
    int8_t * buf_qint8_ = nullptr;      // [max_tok, max(H, ffn_dim, d_emb)]
    float * buf_qscale_ = nullptr;      // [max_tok]
    float * buf_emb_tmp_ = nullptr;     // [max_tok, d_emb]

    // Pre-allocated tokenization & trie work buffers (zero alloc after warmup)
    std::vector<int32_t> tmp_left_ids_;
    std::vector<int32_t> tmp_right_ids_;
    std::vector<int32_t> tmp_ctx_ids_;
    std::vector<std::vector<int32_t>> tmp_cand_ids_;
    std::vector<int32_t> tmp_cand_bfb_;

    BoundedThreadPool pool_;
};

}  // namespace nrv4
