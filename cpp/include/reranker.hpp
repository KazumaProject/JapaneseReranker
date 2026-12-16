#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_model;
struct llama_context;
struct llama_batch_ext;

namespace ime {

enum class RerankMode : int32_t {
    AUTO = 0,
    FIM = 1,
    PROSE = 2,
};

struct RerankerOptions {
    int32_t n_threads = 2;
    int32_t n_gpu_layers = 0;
    int32_t n_ctx = 384;
    int32_t n_batch = 192;
    int32_t n_seq_max = 16;
    int32_t max_seq_len = 192;
    int32_t max_left_chars = 64;
    int32_t max_right_chars = 32;
    int32_t max_prose_right_chars = 24;
    RerankMode mode = RerankMode::AUTO;
    std::string default_style;
    bool quiet_logs = true;
    /// True (default): Sumire production fast path (common_c hoisting + Prefix-Tree Trie + persistent KV).
    /// False: Exact sequential single-candidate double-LSE reference path (for Phase 0.6a parity audit).
    bool use_fast_trie_path = true;
    /// When true, clears persistent KV cache before every score() call (for cold-cache benchmarking).
    bool disable_kv_reuse = false;
};

struct ScoreBreakdown {
    double tokenize_ms = 0.0;
    double prefix_decode_ms = 0.0;
    double trie_decode_ms = 0.0;
    double lse_ms = 0.0;
    int32_t decode_tokens = 0;
    int32_t cached_tokens = 0;
    int32_t tree_tokens = 0;
    bool used_fast_path = false;
};

struct ScoreResult {
    std::vector<float> scores;
    std::vector<int32_t> token_lengths;
    std::vector<int32_t> byte_fallback_counts;
    double elapsed_ms = 0.0;
    bool timed_out = false;
    ScoreBreakdown breakdown{};
};

class FimReranker {
public:
    FimReranker();
    ~FimReranker();

    FimReranker(const FimReranker &) = delete;
    FimReranker & operator=(const FimReranker &) = delete;

    FimReranker(FimReranker && other) noexcept;
    FimReranker & operator=(FimReranker && other) noexcept;

    /// Load a GGUF model with default options overridden by n_threads and n_gpu_layers.
    bool load(const std::string & gguf_path, int32_t n_threads = 2, int32_t n_gpu_layers = 0);

    /// Load a GGUF model with explicit RerankerOptions.
    bool load(const std::string & gguf_path, const RerankerOptions & options);

    /// Release model, context, and batch resources.
    void unload();

    /// Clear persistent KV cache state explicitly (useful for cold vs warm benchmarks).
    void clear_kv_cache();

    bool is_loaded() const { return model_ != nullptr && ctx_ != nullptr; }

    /// Score all candidates using shared-prefix Trie + persistent KV cache.
    std::vector<float> score(
        const std::string & left,
        const std::string & right,
        const std::string & reading,
        const std::vector<std::string> & candidates,
        float length_penalty = 0.7f,
        const std::string & style = "");

    /// Score candidates with timing/breakdown metadata, optional timeout_ms, and cooperative cancel.
    ScoreResult score_with_metrics(
        const std::string & left,
        const std::string & right,
        const std::string & reading,
        const std::vector<std::string> & candidates,
        float length_penalty = 0.7f,
        double timeout_ms = 0.0,
        const std::string & style = "",
        const std::atomic<int64_t> * cancel_revision = nullptr,
        int64_t expected_revision = 0);

    /// Tokenize text using the loaded GGUF vocabulary (parse_special=!is_v3_model_).
    std::vector<int32_t> tokenize(const std::string & text) const;

    int32_t vocab_size() const;
    int32_t n_threads() const { return options_.n_threads; }
    void set_n_threads(int32_t n_threads);
    RerankMode effective_mode() const { return effective_mode_; }
    bool is_v3_model() const { return is_v3_model_; }

    /// Normalize a style alias or extensible prefix tag (e.g. "standard" -> "[表記:標準]").
    static std::string normalize_style_prefix(const std::string & style);

    /// Normalize Katakana readings to Hiragana while preserving prolonged sound mark 'ー'.
    static std::string normalize_reading(const std::string & utf8_text);

    /// Clip UTF-8 text to the rightmost max_chars Unicode codepoints.
    static std::string clip_left_utf8(const std::string & utf8_text, int32_t max_chars);

    /// Clip UTF-8 text to the leftmost max_chars Unicode codepoints.
    static std::string clip_right_utf8(const std::string & utf8_text, int32_t max_chars);

private:
    llama_model * model_ = nullptr;
    llama_context * ctx_ = nullptr;
    llama_batch_ext * batch_ = nullptr;
    RerankerOptions options_{};
    RerankMode effective_mode_ = RerankMode::FIM;
    bool is_v3_model_ = false;
    int32_t pre_token_id_ = -1;
    int32_t bos_token_id_ = -1;
    int32_t unk_token_id_ = -1;
    std::unordered_map<std::string, int32_t> v3_control_ids_;
    std::vector<int32_t> byte_token_ids_;  // size 256 when byte fallback tokens exist
    std::vector<uint8_t> is_byte_token_;   // size n_vocab: 1 for <0x00>..<0xFF> byte fallback tokens
    struct CachedLogitRow {
        std::vector<float> logits;
        double lse = 0.0;
        bool valid = false;
    };
    std::vector<int32_t> cached_seq0_tokens_;
    std::vector<CachedLogitRow> cached_seq0_rows_;
};

}  // namespace ime
