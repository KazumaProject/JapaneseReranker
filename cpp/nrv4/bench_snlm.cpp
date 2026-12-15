#include "snlm_ranker.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#if defined(__linux__) || defined(__ANDROID__)
#include <sys/resource.h>
#endif

using json = nlohmann::json;

namespace {

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double idx = p * static_cast<double>(v.size() - 1);
    const size_t lo = static_cast<size_t>(idx);
    const size_t hi = std::min(lo + 1, v.size() - 1);
    const double frac = idx - static_cast<double>(lo);
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

double read_peak_rss_mib() {
#if defined(__linux__) || defined(__ANDROID__)
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<double>(ru.ru_maxrss) / 1024.0;
    }
#endif
    return 0.0;
}

}  // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string jsonl_path;
    std::string dump_scores_path;
    int iters = 100;
    int warmup = 5;
    int threads = 1;
    int k_cap = 0;
    bool cold = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) model_path = argv[++i];
        else if (a == "--jsonl" && i + 1 < argc) jsonl_path = argv[++i];
        else if (a == "--dump-scores" && i + 1 < argc) dump_scores_path = argv[++i];
        else if (a == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) warmup = std::stoi(argv[++i]);
        else if ((a == "-t" || a == "--threads") && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--k-cap" && i + 1 < argc) k_cap = std::stoi(argv[++i]);
        else if (a == "--cold") cold = true;
    }

    if (model_path.empty() || jsonl_path.empty()) {
        std::fprintf(stderr, "Usage: %s -m model.snlm --jsonl pretokenized.jsonl [--iters N] [--warmup W] [--cold] [--dump-scores out.jsonl]\n", argv[0]);
        return 1;
    }

    const auto t_load0 = std::chrono::steady_clock::now();
    nrv4::SnlmRanker ranker;
    if (!ranker.load(model_path, true)) {
        std::fprintf(stderr, "Failed to load SNLM model: %s\n", model_path.c_str());
        return 2;
    }
    ranker.set_threads(threads);
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();

    struct Row {
        std::vector<int32_t> prefix;
        std::vector<std::vector<int32_t>> cands;
        std::vector<int32_t> suffix;
    };
    std::vector<Row> rows;
    {
        std::ifstream fin(jsonl_path);
        std::string line;
        while (std::getline(fin, line)) {
            if (line.empty()) continue;
            auto j = json::parse(line);
            Row r;
            r.prefix = j["prefix_ids"].get<std::vector<int32_t>>();
            r.cands = j["cand_ids"].get<std::vector<std::vector<int32_t>>>();
            if (k_cap > 0 && static_cast<int>(r.cands.size()) > k_cap) r.cands.resize(static_cast<size_t>(k_cap));
            r.suffix = j.value("suffix_ids", std::vector<int32_t>{});
            rows.push_back(std::move(r));
        }
    }
    if (rows.empty()) {
        std::fprintf(stderr, "No rows in %s\n", jsonl_path.c_str());
        return 3;
    }

    for (int w = 0; w < warmup; ++w) {
        const auto & r = rows[static_cast<size_t>(w) % rows.size()];
        ranker.score_token_ids(r.prefix, r.cands, r.suffix, !cold);
    }

    std::ofstream fout;
    if (!dump_scores_path.empty()) fout.open(dump_scores_path);

    const int n_run = std::min<int>(iters, static_cast<int>(rows.size()));
    std::vector<double> tot_ms, pref_ms, trie_ms, head_ms;
    double avg_trie = 0.0;
    for (int i = 0; i < n_run; ++i) {
        const auto & r = rows[static_cast<size_t>(i)];
        if (cold) ranker.clear_prefix_cache();
        auto m = ranker.score_token_ids(r.prefix, r.cands, r.suffix, !cold);
        tot_ms.push_back(m.elapsed_ms);
        pref_ms.push_back(m.prefix_ms);
        trie_ms.push_back(m.trie_ms);
        head_ms.push_back(m.head_ms);
        avg_trie += static_cast<double>(m.trie_nodes);
        if (fout.is_open()) {
            json out;
            out["scores"] = m.scores;
            out["elapsed_ms"] = m.elapsed_ms;
            out["trie_nodes"] = m.trie_nodes;
            fout << out.dump() << "\n";
        }
    }

    json rep;
    rep["model"] = model_path;
    rep["kernel"] = ranker.kernel_name();
    rep["threads"] = threads;
    rep["k_cap"] = k_cap;
    rep["load_ms"] = load_ms;
    rep["n_run"] = n_run;
    rep["cold"] = cold;
    rep["p50_ms"] = percentile(tot_ms, 0.50);
    rep["p90_ms"] = percentile(tot_ms, 0.90);
    rep["p95_ms"] = percentile(tot_ms, 0.95);
    rep["p99_ms"] = percentile(tot_ms, 0.99);
    rep["prefix_p50_ms"] = percentile(pref_ms, 0.50);
    rep["trie_p50_ms"] = percentile(trie_ms, 0.50);
    rep["head_p50_ms"] = percentile(head_ms, 0.50);
    rep["avg_trie_nodes"] = avg_trie / std::max(1, n_run);
    rep["peak_rss_mib"] = read_peak_rss_mib();
    std::cout << rep.dump(2) << std::endl;
    return 0;
}
