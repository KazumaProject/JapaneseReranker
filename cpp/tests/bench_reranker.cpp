#include "reranker.hpp"

#include "nlohmann/json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/resource.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

struct BenchRequest {
    std::string left;
    std::string right;
    std::string reading;
    std::vector<std::string> candidates;
    int32_t label = -1;
};

struct MemStats {
    double rss_mib = -1.0;
    double peak_rss_mib = -1.0;
};

MemStats read_mem_stats() {
    MemStats out;
#if defined(__linux__) || defined(__ANDROID__)
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            double kb = 0.0;
            if (iss >> kb) {
                out.rss_mib = kb / 1024.0;
            }
        } else if (line.rfind("VmHWM:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            double kb = 0.0;
            if (iss >> kb) {
                out.peak_rss_mib = kb / 1024.0;
            }
        }
    }
#elif defined(__APPLE__)
    mach_task_basic_info info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        out.rss_mib = static_cast<double>(info.resident_size) / (1024.0 * 1024.0);
    }
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        out.peak_rss_mib = static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
    }
#endif
    return out;
}

double percentile(std::vector<double> vals, double pct) {
    if (vals.empty()) {
        return 0.0;
    }
    std::sort(vals.begin(), vals.end());
    const double idx = (pct / 100.0) * static_cast<double>(vals.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = static_cast<size_t>(std::ceil(idx));
    if (lo == hi) {
        return vals[lo];
    }
    const double frac = idx - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

std::vector<BenchRequest> load_jsonl_requests(const std::string & path, int32_t max_rows) {
    std::ifstream f(path);
    if (!f.is_open()) {
        throw std::runtime_error("Failed to open JSONL: " + path);
    }
    std::vector<BenchRequest> reqs;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) {
            continue;
        }
        auto j = nlohmann::json::parse(line);
        if (!j.contains("candidates") || !j["candidates"].is_array() || j["candidates"].empty()) {
            continue;
        }
        BenchRequest req;
        req.left = j.value("left", "");
        req.right = j.value("right", "");
        req.reading = j.value("reading", "");
        req.label = j.value("label", -1);
        for (const auto & c : j["candidates"]) {
            if (c.is_string()) {
                req.candidates.push_back(c.get<std::string>());
            }
        }
        if (!req.candidates.empty()) {
            reqs.push_back(std::move(req));
            if (max_rows > 0 && static_cast<int32_t>(reqs.size()) >= max_rows) {
                break;
            }
        }
    }
    return reqs;
}

std::vector<BenchRequest> make_short_clause_requests(int32_t num_candidates) {
    // Realistic short single-clause IME workload (K=8 typical, no right context).
    const std::vector<BenchRequest> base = {
        {"大学で経済学の", "", "こうぎ", {"講義", "抗議", "広義", "公議", "高義", "好誼", "こうぎ", "コウギ"}, 0},
        {"川沿いの古い", "", "はし", {"橋", "箸", "端", "はし", "ハシ", "嘴", "階", "梯"}, 0},
        {"昨日は映画を", "", "みました", {"見ました", "観ました", "診ました", "みました", "視ました", "看ました", "実ました", "三ました"}, 0},
        {"風邪薬がよく", "", "ききます", {"効きます", "聞きます", "聴きます", "利きます", "ききます", "訊きます", "来きます", "着きます"}, 0},
        {"会議の資料を", "", "つくります", {"作ります", "造ります", "創ります", "つくります", "着くります", "付くります", "突くります", "点くります"}, 0},
    };
    std::vector<BenchRequest> out;
    for (const auto & r : base) {
        BenchRequest nr = r;
        nr.candidates.clear();
        for (int32_t i = 0; i < num_candidates; ++i) {
            nr.candidates.push_back(r.candidates[static_cast<size_t>(i) % r.candidates.size()]);
        }
        out.push_back(std::move(nr));
    }
    return out;
}

std::vector<BenchRequest> make_warm_incremental_requests() {
    // Simulates incremental typing with identical left context so prefix KV cache hits!
    const std::string left = "昨日は友達と一緒に川沿いの道を歩いて、とても綺麗な";
    return {
        {left, "", "は", {"葉", "歯", "刃", "派", "羽", "は", "ハ", "波"}, 0},
        {left, "", "はし", {"橋", "箸", "端", "はし", "ハシ", "嘴", "階", "梯"}, 0},
        {left, "", "はしを", {"橋を", "箸を", "端を", "はしを", "ハシを", "嘴を", "階を", "梯を"}, 0},
        {left, "", "はしをわた", {"橋を渡", "箸を渡", "端を渡", "橋を綿", "橋を私", "はしをわた", "橋を渉", "端を綿"}, 0},
        {left, "", "はしをわたる", {"橋を渡る", "箸を渡る", "端を渡る", "はしを渡る", "橋を渉る", "橋をわたる", "橋を渡", "端を渉る"}, 0},
    };
}

void print_usage(const char * prog) {
    std::cerr << "Usage: " << prog << " --model <gguf_path> [options]\n"
              << "Options:\n"
              << "  -m, --model <path>        Path to GGUF model (required)\n"
              << "  -t, --threads <int>       CPU threads (default: 4)\n"
              << "  -ngl, --gpu-layers <int>  GPU offload layers (default: 0)\n"
              << "  --iters <int>             Timed iterations (default: 100)\n"
              << "  --warmup <int>            Warmup iterations (default: 10)\n"
              << "  --num-candidates <int>    Candidates for synthetic requests (default: 8)\n"
              << "  --length-penalty <float>  Length penalty alpha (default: 0.0 for PROSE)\n"
              << "  --jsonl <path>            Real Sumire Val JSONL\n"
              << "  --short-clause            Realistic short 1-clause K=8 workload\n"
              << "  --warm-sim                Realistic incremental typing (prefix KV hit)\n"
              << "  --cold                    Clear persistent KV cache before every iteration\n"
              << "  --no-trie                 Exact sequential single-candidate double-LSE reference\n"
              << "  --verbose-logs            Enable llama.cpp stderr logs (KleidiAI kernel audit)\n"
              << "  --dump-scores <path>      Dump per-row scores JSONL for parity/accuracy audit\n"
              << "  --style <str>             Style tag (default: none)\n"
              << "  --json                    Emit single-line JSON metrics\n";
}

}  // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string jsonl_path;
    std::string dump_scores_path;
    std::string style = "none";
    int32_t n_threads = 4;
    int32_t n_gpu_layers = 0;
    int32_t iters = 100;
    int32_t warmup = 10;
    int32_t num_candidates = 8;
    float length_penalty = 0.0f;
    bool short_clause = false;
    bool warm_sim = false;
    bool cold = false;
    bool no_trie = false;
    bool verbose_logs = false;
    bool json_out = false;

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
        } else if (arg == "--length-penalty" && i + 1 < argc) {
            length_penalty = std::stof(argv[++i]);
        } else if (arg == "--jsonl" && i + 1 < argc) {
            jsonl_path = argv[++i];
        } else if (arg == "--dump-scores" && i + 1 < argc) {
            dump_scores_path = argv[++i];
        } else if (arg == "--style" && i + 1 < argc) {
            style = argv[++i];
        } else if (arg == "--short-clause") {
            short_clause = true;
        } else if (arg == "--warm-sim") {
            warm_sim = true;
        } else if (arg == "--cold") {
            cold = true;
        } else if (arg == "--no-trie") {
            no_trie = true;
        } else if (arg == "--verbose-logs") {
            verbose_logs = true;
        } else if (arg == "--json") {
            json_out = true;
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

    ime::RerankerOptions opts;
    opts.n_threads = n_threads;
    opts.n_gpu_layers = n_gpu_layers;
    opts.quiet_logs = !verbose_logs;
    opts.use_fast_trie_path = !no_trie;
    opts.disable_kv_reuse = cold;

    const auto mem_before = read_mem_stats();
    const auto t_load0 = Clock::now();
    ime::FimReranker reranker;
    if (!reranker.load(model_path, opts)) {
        std::cerr << "Error: failed to load GGUF model: " << model_path << "\n";
        return 2;
    }
    const double load_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - t_load0).count();
    const auto mem_after_load = read_mem_stats();

    std::vector<BenchRequest> requests;
    std::string dataset_name;
    if (!jsonl_path.empty()) {
        requests = load_jsonl_requests(jsonl_path, iters);
        dataset_name = jsonl_path;
        if (requests.empty()) {
            std::cerr << "Error: no valid requests loaded from " << jsonl_path << "\n";
            return 3;
        }
    } else if (warm_sim) {
        requests = make_warm_incremental_requests();
        dataset_name = "warm_incremental_sim";
    } else if (short_clause) {
        requests = make_short_clause_requests(num_candidates);
        dataset_name = "short_clause_k" + std::to_string(num_candidates);
    } else {
        requests = make_short_clause_requests(num_candidates);
        dataset_name = "short_clause_k" + std::to_string(num_candidates);
    }

    for (int32_t w = 0; w < warmup; ++w) {
        const auto & req = requests[static_cast<size_t>(w) % requests.size()];
        (void)reranker.score_with_metrics(
            req.left, req.right, req.reading, req.candidates, length_penalty, 0.0, style);
    }
    if (cold) {
        reranker.clear_kv_cache();
    }

    std::ofstream dump_f;
    if (!dump_scores_path.empty()) {
        dump_f.open(dump_scores_path);
        if (!dump_f.is_open()) {
            std::cerr << "Error: failed to open dump file: " << dump_scores_path << "\n";
            return 4;
        }
    }

    const int32_t run_iters = (!dump_scores_path.empty() && !jsonl_path.empty())
        ? static_cast<int32_t>(requests.size())
        : iters;

    std::vector<double> latencies;
    latencies.reserve(static_cast<size_t>(run_iters));
    double total_cands = 0.0;
    double sum_tok_ms = 0.0, sum_pref_ms = 0.0, sum_trie_ms = 0.0, sum_lse_ms = 0.0;
    double sum_dec_toks = 0.0, sum_cached_toks = 0.0, sum_tree_toks = 0.0;
    int32_t fast_path_count = 0;
    int32_t correct_top1 = 0, labeled_total = 0;
    double mrr_sum = 0.0;

    for (int32_t it = 0; it < run_iters; ++it) {
        const auto & req = requests[static_cast<size_t>(it) % requests.size()];
        const auto res = reranker.score_with_metrics(
            req.left, req.right, req.reading, req.candidates, length_penalty, 0.0, style);
        latencies.push_back(res.elapsed_ms);
        total_cands += static_cast<double>(req.candidates.size());
        sum_tok_ms += res.breakdown.tokenize_ms;
        sum_pref_ms += res.breakdown.prefix_decode_ms;
        sum_trie_ms += res.breakdown.trie_decode_ms;
        sum_lse_ms += res.breakdown.lse_ms;
        sum_dec_toks += static_cast<double>(res.breakdown.decode_tokens);
        sum_cached_toks += static_cast<double>(res.breakdown.cached_tokens);
        sum_tree_toks += static_cast<double>(res.breakdown.tree_tokens);
        if (res.breakdown.used_fast_path) {
            ++fast_path_count;
        }

        if (req.label >= 0 && req.label < static_cast<int32_t>(res.scores.size())) {
            ++labeled_total;
            const float gold_s = res.scores[static_cast<size_t>(req.label)];
            int32_t rank = 1;
            for (size_t k = 0; k < res.scores.size(); ++k) {
                if (static_cast<int32_t>(k) == req.label) continue;
                if (res.scores[k] > gold_s ||
                    (res.scores[k] == gold_s && static_cast<int32_t>(k) < req.label)) {
                    ++rank;
                }
            }
            if (rank == 1) ++correct_top1;
            mrr_sum += 1.0 / static_cast<double>(rank);
        }

        if (dump_f.is_open()) {
            nlohmann::json row = {
                {"idx", it},
                {"label", req.label},
                {"scores", res.scores},
                {"elapsed_ms", res.elapsed_ms},
                {"used_fast_path", res.breakdown.used_fast_path},
            };
            dump_f << row.dump() << "\n";
        }
    }
    const auto mem_after_run = read_mem_stats();

    const double n_run = static_cast<double>(latencies.size());
    const double mean_ms = std::accumulate(latencies.begin(), latencies.end(), 0.0) / n_run;
    const double p50_ms = percentile(latencies, 50.0);
    const double p95_ms = percentile(latencies, 95.0);
    const double p99_ms = percentile(latencies, 99.0);
    const double min_ms = *std::min_element(latencies.begin(), latencies.end());
    const double max_ms = *std::max_element(latencies.begin(), latencies.end());

    if (json_out) {
        nlohmann::json j = {
            {"model", model_path},
            {"is_v3_model", reranker.is_v3_model()},
            {"effective_mode", static_cast<int32_t>(reranker.effective_mode())},
            {"threads", n_threads},
            {"iters", run_iters},
            {"warmup", warmup},
            {"dataset", dataset_name},
            {"length_penalty", length_penalty},
            {"cold", cold},
            {"no_trie", no_trie},
            {"avg_candidates", total_cands / n_run},
            {"load_ms", load_ms},
            {"mean_ms", mean_ms},
            {"p50_ms", p50_ms},
            {"p95_ms", p95_ms},
            {"p99_ms", p99_ms},
            {"min_ms", min_ms},
            {"max_ms", max_ms},
            {"avg_tokenize_ms", sum_tok_ms / n_run},
            {"avg_prefix_decode_ms", sum_pref_ms / n_run},
            {"avg_trie_decode_ms", sum_trie_ms / n_run},
            {"avg_lse_ms", sum_lse_ms / n_run},
            {"avg_decode_tokens", sum_dec_toks / n_run},
            {"avg_cached_tokens", sum_cached_toks / n_run},
            {"avg_tree_tokens", sum_tree_toks / n_run},
            {"fast_path_rate", static_cast<double>(fast_path_count) / n_run},
            {"rss_before_mib", mem_before.rss_mib},
            {"rss_after_load_mib", mem_after_load.rss_mib},
            {"rss_after_run_mib", mem_after_run.rss_mib},
            {"peak_rss_mib", mem_after_run.peak_rss_mib},
            {"labeled_total", labeled_total},
            {"top1_acc_all", static_cast<double>(correct_top1) / n_run},
            {"top1_acc_labeled", labeled_total > 0 ? static_cast<double>(correct_top1) / labeled_total : 0.0},
            {"mrr_labeled", labeled_total > 0 ? mrr_sum / labeled_total : 0.0},
        };
        std::cout << j.dump() << "\n";
    } else {
        std::cout << std::fixed << std::setprecision(2)
                  << "Model: " << model_path << " (t=" << n_threads << ", " << dataset_name << ")\n"
                  << "  load=" << load_ms << "ms  P50=" << p50_ms << "ms  P95=" << p95_ms
                  << "ms  P99=" << p99_ms << "ms  mean=" << mean_ms << "ms\n"
                  << "  breakdown: tok=" << (sum_tok_ms / n_run)
                  << "ms  pref=" << (sum_pref_ms / n_run)
                  << "ms  trie=" << (sum_trie_ms / n_run)
                  << "ms  lse=" << (sum_lse_ms / n_run)
                  << "ms  dec_toks=" << (sum_dec_toks / n_run)
                  << "  cached_toks=" << (sum_cached_toks / n_run) << "\n"
                  << "  RSS: load=" << mem_after_load.rss_mib << "MiB  peak=" << mem_after_run.peak_rss_mib << "MiB\n";
    }
    return 0;
}
