#include "reranker.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

double percentile(std::vector<double> sorted_vals, double pct) {
    if (sorted_vals.empty()) {
        return 0.0;
    }
    std::sort(sorted_vals.begin(), sorted_vals.end());
    const double idx = (pct / 100.0) * static_cast<double>(sorted_vals.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = static_cast<size_t>(std::ceil(idx));
    if (lo == hi) {
        return sorted_vals[lo];
    }
    const double frac = idx - static_cast<double>(lo);
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac;
}

void print_usage(const char * prog) {
    std::cerr << "Usage: " << prog << " --model <gguf_path> [options]\n"
              << "Options:\n"
              << "  -m, --model <path>       Path to GGUF model (required)\n"
              << "  -t, --threads <int>      CPU threads (default: 4)\n"
              << "  -ngl, --gpu-layers <int> GPU offload layers (default: 0)\n"
              << "  --iters <int>            Timed iterations (default: 100)\n"
              << "  --warmup <int>           Warmup iterations (default: 10)\n"
              << "  --num-candidates <int>   Candidates per request (default: 10)\n";
}

}  // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    int32_t n_threads = 4;
    int32_t n_gpu_layers = 0;
    int32_t iters = 100;
    int32_t warmup = 10;
    int32_t num_candidates = 10;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if ((arg == "-m" || arg == "--model") && i + 1 < argc) {
            model_path = argv[++i];
        } else if ((arg == "-t" || arg == "--threads") && i + 1 < argc) {
            n_threads = std::stoi(argv[++i]);
        } else if ((arg == "-ngl" || arg == "--gpu-layers") && i + 1 < argc) {
            n_gpu_layers = std::stoi(argv[++i]);
        } else if (arg == "--iters" && i + 1 < argc) {
            iters = std::stoi(argv[++i]);
        } else if (arg == "--warmup" && i + 1 < argc) {
            warmup = std::stoi(argv[++i]);
        } else if (arg == "--num-candidates" && i + 1 < argc) {
            num_candidates = std::stoi(argv[++i]);
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (model_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    ime::FimReranker reranker;
    if (!reranker.load(model_path, n_threads, n_gpu_layers)) {
        std::cerr << "Error: failed to load GGUF model: " << model_path << "\n";
        return 2;
    }

    // Representative IME request: ~30-char left context + ~15-char right context + 10 candidates.
    const std::string left = "昨日は友達と一緒に川沿いの道を歩いて古い";
    const std::string right = "を渡ってから学校へ向かった。";
    const std::string reading = "はし";
    const std::vector<std::string> base_candidates = {
        "橋", "箸", "端", "はし", "ハシ", "嘴", "階", "梯", "柱", "走り"
    };
    std::vector<std::string> candidates;
    candidates.reserve(static_cast<size_t>(num_candidates));
    for (int32_t i = 0; i < num_candidates; ++i) {
        candidates.push_back(base_candidates[static_cast<size_t>(i) % base_candidates.size()]);
    }

    for (int32_t w = 0; w < warmup; ++w) {
        (void)reranker.score_with_metrics(left, right, reading, candidates, 0.7f);
    }

    std::vector<double> latencies;
    latencies.reserve(static_cast<size_t>(iters));
    for (int32_t it = 0; it < iters; ++it) {
        const auto res = reranker.score_with_metrics(left, right, reading, candidates, 0.7f);
        latencies.push_back(res.elapsed_ms);
    }

    const double mean_ms =
        std::accumulate(latencies.begin(), latencies.end(), 0.0) / static_cast<double>(latencies.size());
    const double p50_ms = percentile(latencies, 50.0);
    const double p95_ms = percentile(latencies, 95.0);
    const double min_ms = *std::min_element(latencies.begin(), latencies.end());
    const double max_ms = *std::max_element(latencies.begin(), latencies.end());

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "=== bench_reranker ===\n"
              << "model          : " << model_path << "\n"
              << "threads        : " << n_threads << "\n"
              << "gpu_layers     : " << n_gpu_layers << "\n"
              << "candidates     : " << num_candidates << "\n"
              << "iterations     : " << iters << " (warmup=" << warmup << ")\n"
              << "P50 latency    : " << p50_ms << " ms\n"
              << "P95 latency    : " << p95_ms << " ms\n"
              << "Mean latency   : " << mean_ms << " ms\n"
              << "Min / Max      : " << min_ms << " / " << max_ms << " ms\n";
    return 0;
}
