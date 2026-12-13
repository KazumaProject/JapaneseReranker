#include "reranker.hpp"

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace {

int fail(const std::string & msg) {
    std::cerr << "[FAIL] " << msg << "\n";
    return 1;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <gguf_path> [n_threads]\n";
        return 1;
    }

    const std::string gguf_path = argv[1];
    const int32_t n_threads = (argc >= 3) ? std::stoi(argv[2]) : 4;

    // 1. Unit checks for UTF-8 reading normalization and context clipping.
    if (ime::FimReranker::normalize_reading("ラーメン") != "らーめん") {
        return fail("normalize_reading('ラーメン') != 'らーめん'");
    }
    if (ime::FimReranker::normalize_reading("コンピューター") != "こんぴゅーたー") {
        return fail("normalize_reading('コンピューター') != 'こんぴゅーたー'");
    }
    if (ime::FimReranker::clip_left_utf8("あいうえお", 3) != "うえお") {
        return fail("clip_left_utf8 failed");
    }
    if (ime::FimReranker::clip_right_utf8("あいうえお", 3) != "あいう") {
        return fail("clip_right_utf8 failed");
    }

    // 2. Load GGUF model.
    ime::FimReranker reranker;
    if (!reranker.load(gguf_path, n_threads, /*n_gpu_layers=*/0)) {
        return fail("Failed to load GGUF model: " + gguf_path);
    }
    if (reranker.vocab_size() <= 0) {
        return fail("Invalid vocab size.");
    }

    // 3. Verify tokenization mode contract:
    //    - Legacy FIM models parse FIM tags as single atomic tokens.
    //    - PROSE / v3 models treat literal tag strings as ordinary text (prompt-injection immunity).
    if (reranker.effective_mode() == ime::RerankMode::FIM) {
        const std::vector<std::string> specials = {"<PRE>", "<SUF>", "<READ>", "<MID>", "<END>"};
        for (const auto & sp : specials) {
            const auto toks = reranker.tokenize(sp);
            if (toks.size() != 1) {
                return fail("Special token did not tokenize to 1 token: " + sp);
            }
        }
    } else {
        const std::vector<std::string> probes = {"<PRE>", "<YOMI_IN>", "[表記:標準]"};
        for (const auto & pr : probes) {
            const auto toks = reranker.tokenize(pr);
            if (toks.size() <= 1) {
                return fail("PROSE/v3 prompt injection: literal tag tokenized as 1 token: " + pr);
            }
        }
    }

    // 4. Multi-sequence batched score must match scoring each candidate individually.
    const std::string left = "昨日は";
    const std::string right = "を渡って学校へ行った。";
    const std::string reading = "はし";
    const std::vector<std::string> candidates = {"箸", "橋", "端", "はし", "ハシ"};

    const auto batch_scores_1 = reranker.score(left, right, reading, candidates, 0.7f);
    const auto batch_scores_2 = reranker.score(left, right, reading, candidates, 0.7f);

    if (batch_scores_1.size() != candidates.size()) {
        return fail("Score vector size mismatch.");
    }

    // 4b. Verify style-tagged scoring is finite and batched matches single-candidate scoring.
    const auto styled_batch = reranker.score(left, right, reading, candidates, 0.7f, "standard");
    const auto styled_single = reranker.score(left, right, reading, {candidates[0]}, 0.7f, "standard");
    if (styled_batch.size() != candidates.size() || !std::isfinite(styled_batch[0]) ||
        std::fabs(styled_batch[0] - styled_single[0]) > 1e-2f) {
        return fail("Styled batch scoring diverged from single-candidate styled scoring.");
    }

    for (size_t i = 0; i < candidates.size(); ++i) {
        if (!std::isfinite(batch_scores_1[i])) {
            return fail("Non-finite score detected.");
        }
        if (std::fabs(batch_scores_1[i] - batch_scores_2[i]) > 1e-5f) {
            return fail("Repeated scoring is not deterministic.");
        }
        const auto single = reranker.score(left, right, reading, {candidates[i]}, 0.7f);
        const float diff = std::fabs(batch_scores_1[i] - single[0]);
        if (diff > 1e-2f) {
            return fail(
                "Multi-sequence KV-cache score diverged from single-candidate score: diff=" +
                std::to_string(diff));
        }
    }

    // 5. Verify chunking when K > n_seq_max - 1 (20 candidates > 15).
    std::vector<std::string> many_cands;
    for (int i = 0; i < 20; ++i) {
        many_cands.push_back(candidates[static_cast<size_t>(i) % candidates.size()]);
    }
    const auto many_scores = reranker.score(left, right, reading, many_cands, 0.7f);
    if (many_scores.size() != 20) {
        return fail("Chunked 20-candidate scoring size mismatch.");
    }
    for (size_t i = 0; i < 20; ++i) {
        const float expected = batch_scores_1[i % candidates.size()];
        if (std::fabs(many_scores[i] - expected) > 1e-2f) {
            return fail("Chunked multi-sequence score diverged from unchunked score.");
        }
    }

    std::cout << "[PASS] test_reranker: all checks passed (vocab=" << reranker.vocab_size()
              << ", threads=" << n_threads << ")\n";
    return 0;
}
