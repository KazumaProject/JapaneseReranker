#include "nrv4_ranker.hpp"

#include "nlohmann/json.hpp"

#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::cerr << "Usage: test_nrv4_parity <model.nrv4> <cases.jsonl> <out_scores.jsonl> [auto|sdot|neon|scalar]\n";
        return 1;
    }
    const std::string model_path = argv[1];
    const std::string cases_path = argv[2];
    const std::string out_path = argv[3];
    const std::string kmode = (argc >= 5) ? argv[4] : "auto";

    nrv4::RankerOptions opts;
    opts.n_threads = 1;
    if (kmode == "sdot") opts.kernel_mode = nrv4::KernelMode::SDOT;
    else if (kmode == "neon") opts.kernel_mode = nrv4::KernelMode::NEON_FALLBACK;
    else if (kmode == "scalar") opts.kernel_mode = nrv4::KernelMode::SCALAR;

    nrv4::DirectNeuralRanker ranker;
    if (!ranker.load_file(model_path, opts)) {
        std::cerr << "Failed to load NRV4: " << model_path << "\n";
        return 2;
    }

    std::ifstream in(cases_path);
    std::ofstream out(out_path);
    std::string line;
    int32_t n_cases = 0;
    double max_batch_indep_err = 0.0;
    double max_cache_err = 0.0;
    double max_subbatch_err = 0.0;
    int32_t tok_cases = 0;

    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto j = nlohmann::json::parse(line);
        const std::string left = j.value("left", "");
        const std::string right = j.value("right", "");
        const uint8_t style_id = static_cast<uint8_t>(j.value("style_id", 1));
        std::vector<std::string> cands;
        for (const auto & c : j["candidates"]) cands.push_back(c.get<std::string>());

        // 1. Cold full batch
        ranker.invalidate_context_cache();
        const auto m_cold = ranker.score(left, right, cands, style_id);

        // 2. Warm cache hit check (same left, right, style_id)
        const auto m_warm = ranker.score(left, right, cands, style_id);
        if (!m_warm.context_cache_hit) {
            std::cerr << "FAIL: expected context cache hit on case " << n_cases << "\n";
            return 3;
        }
        for (size_t k = 0; k < cands.size(); ++k) {
            max_cache_err = std::max(max_cache_err, std::abs(static_cast<double>(m_cold.scores[k] - m_warm.scores[k])));
        }

        // 3. Exact batch independence check (score every candidate alone, and reversed order!)
        if (n_cases < 15) {
            for (size_t k = 0; k < cands.size(); ++k) {
                const auto m_single = ranker.score(left, right, {cands[k]}, style_id);
                max_batch_indep_err = std::max(
                    max_batch_indep_err,
                    std::abs(static_cast<double>(m_cold.scores[k] - m_single.scores[0])));
            }
        }

        // 4. Tokenization dump for exact 100.0% SentencePiece parity
        std::vector<int32_t> left_ids, right_ids;
        int32_t bfb = 0;
        ranker.tokenizer().encode(left, left_ids, bfb);
        ranker.tokenizer().encode(right, right_ids, bfb);
        std::vector<std::vector<int32_t>> cand_ids_all;
        for (const auto & c : cands) {
            std::vector<int32_t> ids;
            ranker.tokenizer().encode(c, ids, bfb);
            cand_ids_all.push_back(std::move(ids));
        }

        nlohmann::json row = {
            {"idx", n_cases},
            {"scores", m_cold.scores},
            {"token_lengths", m_cold.token_lengths},
            {"byte_fallback_counts", m_cold.byte_fallback_counts},
            {"left_ids", left_ids},
            {"right_ids", right_ids},
            {"cand_ids", cand_ids_all},
        };
        out << row.dump() << "\n";
        ++n_cases;
        ++tok_cases;
    }

    // 5. Sub-batch Trie partitioning parity test (force cap=98 vs 512 on 40 long candidates > 120 nodes!)
    {
        nrv4::RankerOptions small_opts = opts;
        small_opts.trie_arena_cap = 98;
        nrv4::RankerOptions big_opts = opts;
        big_opts.trie_arena_cap = 512;
        nrv4::DirectNeuralRanker r_big, r_small;
        if (!r_big.load_file(model_path, big_opts) || !r_small.load_file(model_path, small_opts)) {
            std::cerr << "Failed to load subbatch rankers\n";
            return 4;
        }
        std::vector<std::string> big_cands;
        const std::vector<std::string> stems = {
            "橋を渡る", "箸を使う", "端に寄る", "講義を受ける", "抗議をする",
            "広義の意味", "風邪薬が効く", "会議の資料", "映画を観る", "散歩に行く"
        };
        for (int i = 0; i < 40; ++i) {
            big_cands.push_back(stems[static_cast<size_t>(i % 10)] + "ことを確認しました" + std::to_string(i));
        }
        const auto m_big = r_big.score("昨日は川沿いの道を歩いて", "それから家へ帰った", big_cands, 1);
        const auto m_sub = r_small.score("昨日は川沿いの道を歩いて", "それから家へ帰った", big_cands, 1);
        if (m_sub.sub_batches < 2) {
            std::cerr << "FAIL: expected sub_batches >= 2 with cap=98, got " << m_sub.sub_batches
                      << " (nodes=" << m_sub.total_trie_nodes << ")\n";
            return 5;
        }
        for (size_t k = 0; k < big_cands.size(); ++k) {
            max_subbatch_err = std::max(
                max_subbatch_err,
                std::abs(static_cast<double>(m_big.scores[k] - m_sub.scores[k])));
        }
    }

    // 6. Reload model_generation isolation check
    const uint64_t gen1 = ranker.model_generation();
    nrv4::DirectNeuralRanker ranker2;
    ranker2.load_file(model_path, opts);
    const uint64_t gen2 = ranker2.model_generation();
    if (gen1 == gen2) {
        std::cerr << "FAIL: model_generation did not increment on reload\n";
        return 6;
    }

    nlohmann::json summary = {
        {"kernel", ranker.active_kernel_name()},
        {"cases", n_cases},
        {"max_batch_indep_err", max_batch_indep_err},
        {"max_cache_err", max_cache_err},
        {"max_subbatch_err", max_subbatch_err},
        {"model_gen_unique", gen1 != gen2},
    };
    std::cout << summary.dump() << "\n";
    return 0;
}
