#include "reranker.hpp"

#include "nlohmann/json.hpp"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

void print_usage(const char * prog) {
    std::cerr << "Usage: " << prog << " --model <gguf_path> [options]\n"
              << "Options:\n"
              << "  -m, --model <path>       Path to GGUF model (required)\n"
              << "  -t, --threads <int>      CPU threads (default: 4)\n"
              << "  -ngl, --gpu-layers <int> GPU offload layers (default: 0)\n"
              << "  --alpha <float>          Default length penalty exponent (default: 0.7)\n"
              << "  --mode <str>             Scoring mode: auto, prose, fim (default: auto)\n"
              << "  --style <str>            Default style prefix (e.g. standard, kana, formal, [表記:標準])\n"
              << "  --timeout-ms <double>    Per-request timeout in ms (0 = disabled, default: 0)\n"
              << "  --verbose                Enable llama.cpp stderr logs\n";
}

}  // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    ime::RerankerOptions opts;
    opts.n_threads = 4;
    opts.n_gpu_layers = 0;
    opts.quiet_logs = true;
    float default_alpha = 0.7f;
    double timeout_ms = 0.0;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if ((arg == "-m" || arg == "--model") && i + 1 < argc) {
            model_path = argv[++i];
        } else if ((arg == "-t" || arg == "--threads") && i + 1 < argc) {
            opts.n_threads = std::stoi(argv[++i]);
        } else if ((arg == "-ngl" || arg == "--gpu-layers") && i + 1 < argc) {
            opts.n_gpu_layers = std::stoi(argv[++i]);
        } else if (arg == "--alpha" && i + 1 < argc) {
            default_alpha = std::stof(argv[++i]);
        } else if (arg == "--mode" && i + 1 < argc) {
            const std::string mode_str = argv[++i];
            if (mode_str == "prose") {
                opts.mode = ime::RerankMode::PROSE;
            } else if (mode_str == "fim") {
                opts.mode = ime::RerankMode::FIM;
            } else if (mode_str == "auto") {
                opts.mode = ime::RerankMode::AUTO;
            } else {
                std::cerr << "Unknown --mode value: " << mode_str << " (expected: auto, prose, fim)\n";
                return 1;
            }
        } else if (arg == "--style" && i + 1 < argc) {
            opts.default_style = argv[++i];
        } else if (arg == "--timeout-ms" && i + 1 < argc) {
            timeout_ms = std::stod(argv[++i]);
        } else if (arg == "--verbose") {
            opts.quiet_logs = false;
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
        std::cerr << "Error: --model is required.\n";
        print_usage(argv[0]);
        return 1;
    }

    ime::FimReranker reranker;
    if (!reranker.load(model_path, opts)) {
        std::cerr << "Error: failed to load GGUF model: " << model_path << "\n";
        return 2;
    }

    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) {
            continue;
        }
        try {
            const auto req = nlohmann::json::parse(line);
            const std::string left = req.value("left", std::string{});
            const std::string right = req.value("right", std::string{});
            const std::string reading = req.value("reading", std::string{});
            const float alpha = req.value("alpha", default_alpha);
            const double req_timeout = req.value("timeout_ms", timeout_ms);
            const std::string style = req.value("style", std::string{});
            const std::vector<std::string> candidates =
                req.at("candidates").get<std::vector<std::string>>();

            const auto res = reranker.score_with_metrics(
                left, right, reading, candidates, alpha, req_timeout, style);

            nlohmann::json resp;
            resp["scores"] = res.scores;
            resp["token_lengths"] = res.token_lengths;
            resp["elapsed_ms"] = res.elapsed_ms;
            resp["latency_ms"] = res.elapsed_ms;
            resp["timed_out"] = res.timed_out;

            std::cout << resp.dump() << "\n" << std::flush;
        } catch (const std::exception & ex) {
            std::cerr << "Request error: " << ex.what() << "\n";
            return 3;
        }
    }

    return 0;
}
