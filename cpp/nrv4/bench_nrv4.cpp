#include "nrv4_ranker.hpp"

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

struct MemStats {
    double rss_mib = -1.0;
    double peak_rss_mib = -1.0;
    double pss_mib = -1.0;
};

MemStats read_mem_stats() {
    MemStats out;
#if defined(__linux__) || defined(__ANDROID__)
    {
        std::ifstream f("/proc/self/status");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("VmRSS:", 0) == 0) {
                std::istringstream iss(line.substr(6));
                double kb = 0.0;
                if (iss >> kb) out.rss_mib = kb / 1024.0;
            } else if (line.rfind("VmHWM:", 0) == 0) {
                std::istringstream iss(line.substr(6));
                double kb = 0.0;
                if (iss >> kb) out.peak_rss_mib = kb / 1024.0;
            }
        }
    }
    {
        std::ifstream sf("/proc/self/smaps_rollup");
        std::string line;
        while (std::getline(sf, line)) {
            if (line.rfind("Pss:", 0) == 0) {
                std::istringstream iss(line.substr(4));
                double kb = 0.0;
                if (iss >> kb) out.pss_mib = kb / 1024.0;
                break;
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

std::string utf8_prefix_chars(const std::string & s, size_t max_chars) {
    size_t i = 0, chars = 0;
    while (i < s.size() && chars < max_chars) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        size_t adv = 1;
        if ((c & 0xE0) == 0xC0) adv = 2;
        else if ((c & 0xF0) == 0xE0) adv = 3;
        else if ((c & 0xF8) == 0xF0) adv = 4;
        if (i + adv > s.size()) break;
        i += adv;
        ++chars;
    }
    return s.substr(0, i);
}

size_t utf8_char_count(const std::string & s) {
    size_t i = 0, chars = 0;
    while (i < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        size_t adv = 1;
        if ((c & 0xE0) == 0xC0) adv = 2;
        else if ((c & 0xF0) == 0xE0) adv = 3;
        else if ((c & 0xF8) == 0xF0) adv = 4;
        if (i + adv > s.size()) break;
        i += adv;
        ++chars;
    }
    return chars;
}

double percentile(std::vector<double> vals, double pct) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const double idx = (pct / 100.0) * static_cast<double>(vals.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = static_cast<size_t>(std::ceil(idx));
    if (lo == hi) return vals[lo];
    const double frac = idx - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

struct Req {
    std::string left;
    std::string right;
    std::vector<std::string> candidates;
    std::vector<float> viterbi_costs;
    double candgen_ms = -1.0;
    int32_t adaptive_k = -1;
};

std::vector<Req> make_synthetic_k(int32_t k_count) {
    const std::vector<std::string> vocab = {
        "橋", "箸", "端", "はし", "ハシ", "嘴", "階", "梯", "柱", "走り",
        "講義", "抗議", "広義", "公議", "高義", "好誼", "こうぎ", "コウギ",
        "見ました", "観ました", "診ました", "みました", "視ました", "看ました",
        "効きます", "聞きます", "聴きます", "利きます", "ききます", "訊きます",
        "作ります", "造ります", "創ります", "つくります", "着くります", "付くります",
        "貴社の記者が汽車で帰社した", "記者の貴社が汽車で帰社した",
        "貴社の記者が記者で帰社した", "貴社の帰社が汽車で記者した",
        "風邪薬がよく効きます", "風薬がよく効きます", "風邪薬がよく聞きます",
        "会議の資料を作成します", "会議の史料を作成します", "会議の飼料を作成します",
        "橋を渡って学校へ行く", "箸を渡って学校へ行く", "端を渡って学校へ行く",
        "経済学の講義を受ける", "経済学の抗議を受ける",
    };
    const std::vector<std::pair<std::string, std::string>> ctxs = {
        {"昨日は友達と一緒に川沿いの道を歩いて古い", ""},
        {"大学で今学期から始まった経済学の", ""},
        {"体調が悪くて病院でもらった風邪薬がよく", ""},
        {"明日の午前中に予定されている会議の資料を", ""},
        {"駅前で待ち合わせしてから近くの映画館で映画を", ""},
    };
    std::vector<Req> out;
    for (size_t i = 0; i < ctxs.size(); ++i) {
        Req r;
        r.left = ctxs[i].first;
        r.right = ctxs[i].second;
        r.candidates.reserve(static_cast<size_t>(k_count));
        for (int32_t k = 0; k < k_count; ++k) {
            r.candidates.push_back(vocab[(i * 7 + static_cast<size_t>(k)) % vocab.size()] +
                                   (k >= static_cast<int32_t>(vocab.size()) ? std::to_string(k) : ""));
        }
        out.push_back(std::move(r));
    }
    return out;
}

std::vector<Req> load_jsonl(const std::string & path, int32_t limit, int32_t max_k) {
    std::ifstream f(path);
    std::vector<Req> out;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        auto j = nlohmann::json::parse(line);
        Req r;
        r.left = j.value("left", "");
        r.right = j.value("right", "");
        r.candgen_ms = j.value("candgen_ms", -1.0);
        r.adaptive_k = j.value("adaptive_k", -1);
        int32_t row_cap = max_k;
        if (r.adaptive_k > 0) {
            row_cap = (row_cap > 0) ? std::min(row_cap, r.adaptive_k) : r.adaptive_k;
        }
        for (const auto & c : j["candidates"]) {
            if (c.is_string()) {
                if (row_cap > 0 && static_cast<int32_t>(r.candidates.size()) >= row_cap) break;
                r.candidates.push_back(c.get<std::string>());
            }
        }
        if (j.contains("viterbi_costs") && j["viterbi_costs"].is_array()) {
            for (const auto & v : j["viterbi_costs"]) {
                if (v.is_number()) {
                    if (r.viterbi_costs.size() >= r.candidates.size()) break;
                    r.viterbi_costs.push_back(v.get<float>());
                }
            }
        } else if (j.contains("viterbi_scores") && j["viterbi_scores"].is_array()) {
            for (const auto & v : j["viterbi_scores"]) {
                if (v.is_number()) {
                    if (r.viterbi_costs.size() >= r.candidates.size()) break;
                    r.viterbi_costs.push_back(-v.get<float>());
                }
            }
        }
        if (!r.candidates.empty()) {
            out.push_back(std::move(r));
            if (limit > 0 && static_cast<int32_t>(out.size()) >= limit) break;
        }
    }
    return out;
}

std::vector<Req> expand_scenario_reqs(const std::vector<Req> & base, const std::string & scenario) {
    if (scenario == "incremental_typing") {
        std::vector<Req> seq;
        for (const auto & r : base) {
            size_t max_len = 0;
            for (const auto & c : r.candidates) max_len = std::max(max_len, utf8_char_count(c));
            const size_t steps = std::min<size_t>(std::max<size_t>(2, max_len), 10);
            for (size_t s = 1; s <= steps; ++s) {
                const size_t keep = std::max<size_t>(1, (max_len * s + steps - 1) / steps);
                Req step;
                step.left = r.left;
                step.right = r.right;
                step.candgen_ms = r.candgen_ms;
                for (size_t k = 0; k < r.candidates.size(); ++k) {
                    step.candidates.push_back(utf8_prefix_chars(r.candidates[k], keep));
                    if (k < r.viterbi_costs.size()) step.viterbi_costs.push_back(r.viterbi_costs[k]);
                }
                seq.push_back(std::move(step));
            }
        }
        return seq;
    }
    if (scenario == "backspace") {
        std::vector<Req> seq;
        for (const auto & r : base) {
            size_t max_len = 0;
            for (const auto & c : r.candidates) max_len = std::max(max_len, utf8_char_count(c));
            const size_t steps = std::min<size_t>(std::max<size_t>(2, max_len), 8);
            for (size_t s = steps; s >= 1; --s) {
                const size_t keep = std::max<size_t>(1, (max_len * s + steps - 1) / steps);
                Req step;
                step.left = r.left;
                step.right = r.right;
                step.candgen_ms = r.candgen_ms;
                for (size_t k = 0; k < r.candidates.size(); ++k) {
                    step.candidates.push_back(utf8_prefix_chars(r.candidates[k], keep));
                    if (k < r.viterbi_costs.size()) step.viterbi_costs.push_back(r.viterbi_costs[k]);
                }
                seq.push_back(std::move(step));
            }
        }
        return seq;
    }
    if (scenario == "range_change") {
        std::vector<Req> seq;
        for (const auto & r : base) {
            size_t max_len = 0;
            for (const auto & c : r.candidates) max_len = std::max(max_len, utf8_char_count(c));
            const size_t cuts[3] = {
                std::max<size_t>(1, max_len),
                std::max<size_t>(1, (max_len * 2) / 3),
                std::max<size_t>(1, max_len / 2),
            };
            for (size_t cut : cuts) {
                Req step;
                step.left = r.left;
                const std::string c0_pref = utf8_prefix_chars(r.candidates[0], cut);
                const std::string tail = (c0_pref.size() < r.candidates[0].size())
                    ? r.candidates[0].substr(c0_pref.size()) : "";
                step.right = tail + r.right;
                step.candgen_ms = r.candgen_ms;
                for (size_t k = 0; k < r.candidates.size(); ++k) {
                    step.candidates.push_back(utf8_prefix_chars(r.candidates[k], cut));
                    if (k < r.viterbi_costs.size()) step.viterbi_costs.push_back(r.viterbi_costs[k]);
                }
                seq.push_back(std::move(step));
            }
        }
        return seq;
    }
    if (scenario == "context_update") {
        std::vector<Req> seq;
        std::string rolling_left;
        for (const auto & r : base) {
            Req step = r;
            if (!rolling_left.empty()) step.left = rolling_left;
            rolling_left = step.left + (r.candidates.empty() ? "" : r.candidates[0]);
            if (rolling_left.size() > 180) {
                rolling_left = rolling_left.substr(rolling_left.size() - 180);
            }
            seq.push_back(std::move(step));
        }
        return seq;
    }
    return base;
}

}  // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string jsonl_path;
    int32_t n_threads = 1;
    int32_t iters = 50;
    int32_t warmup = 5;
    int32_t num_cands = 10;
    int32_t max_k = 0;
    bool cold = false;
    bool warm_cache = false;
    bool skip_crc = false;
    std::string kernel_str = "auto";
    std::string scenario = "default";
    std::string out_scores_path;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) model_path = argv[++i];
        else if ((a == "-t" || a == "--threads") && i + 1 < argc) n_threads = std::stoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) warmup = std::stoi(argv[++i]);
        else if (a == "--num-candidates" && i + 1 < argc) num_cands = std::stoi(argv[++i]);
        else if (a == "--max-k" && i + 1 < argc) max_k = std::stoi(argv[++i]);
        else if (a == "--jsonl" && i + 1 < argc) jsonl_path = argv[++i];
        else if (a == "--out-scores" && i + 1 < argc) out_scores_path = argv[++i];
        else if (a == "--cold") cold = true;
        else if (a == "--warm") warm_cache = true;
        else if (a == "--skip-crc") skip_crc = true;
        else if (a == "--kernel" && i + 1 < argc) kernel_str = argv[++i];
        else if (a == "--scenario" && i + 1 < argc) scenario = argv[++i];
    }
    if (model_path.empty()) {
        std::cerr << "Usage: bench_nrv4 -m <model.nrv4> [-t 1|2|4] [--num-candidates K] [--max-k K] [--scenario cold|warm_repeat|warm_stream|incremental_typing|backspace|range_change|context_update|adaptive_k] [--cold|--warm] [--skip-crc] [--jsonl path]\n";
        return 1;
    }
    if (scenario == "cold") { cold = true; warm_cache = false; }
    else if (scenario == "warm_repeat") { cold = false; warm_cache = true; }
    else if (scenario == "warm_stream" || scenario == "incremental_typing" ||
             scenario == "backspace" || scenario == "range_change" ||
             scenario == "context_update" || scenario == "adaptive_k") {
        cold = false; warm_cache = false;
    }

    nrv4::RankerOptions opts;
    opts.n_threads = n_threads;
    opts.verify_crc32 = !skip_crc;
    if (kernel_str == "sdot") opts.kernel_mode = nrv4::KernelMode::SDOT;
    else if (kernel_str == "neon") opts.kernel_mode = nrv4::KernelMode::NEON_FALLBACK;
    else if (kernel_str == "scalar") opts.kernel_mode = nrv4::KernelMode::SCALAR;

    const auto mem0 = read_mem_stats();
    const auto tl0 = Clock::now();
    nrv4::DirectNeuralRanker ranker;
    if (!ranker.load_file(model_path, opts)) {
        std::cerr << "Failed to load NRV4 model: " << model_path << "\n";
        return 2;
    }
    const double load_ms = std::chrono::duration<double, std::milli>(Clock::now() - tl0).count();
    const auto mem_load = read_mem_stats();

    const int32_t load_limit = (scenario == "incremental_typing" || scenario == "backspace" || scenario == "range_change")
        ? std::max<int32_t>(20, iters) : iters;
    std::vector<Req> base_reqs = jsonl_path.empty() ? make_synthetic_k(num_cands) : load_jsonl(jsonl_path, load_limit, max_k);
    std::vector<Req> reqs = expand_scenario_reqs(base_reqs, scenario);
    if (warm_cache && !reqs.empty()) {
        // Keep identical (left, right) across all iterations so Context Encoder cache hits!
        reqs.resize(1);
    }
    if (reqs.empty()) {
        std::cerr << "No benchmark requests loaded.\n";
        return 4;
    }
    if ((scenario == "incremental_typing" || scenario == "backspace" || scenario == "range_change") &&
        iters > static_cast<int32_t>(reqs.size())) {
        iters = static_cast<int32_t>(reqs.size());
    }

    for (int32_t w = 0; w < warmup; ++w) {
        const auto & r = reqs[static_cast<size_t>(w) % reqs.size()];
        (void)ranker.score(r.left, r.right, r.candidates, /*style_id=*/1);
    }

    std::vector<double> lats, tok_ms, ctx_ms, cand_ms, bb_ms, hd_ms, fus_ms, cg_ms, e2e_ms;
    lats.reserve(static_cast<size_t>(iters));
    double sum_ctx_tok = 0.0, sum_trie = 0.0, sum_sub = 0.0;
    double sum_actual_k = 0.0, sum_cand_chars = 0.0;
    int32_t min_actual_k = 1000000, max_actual_k = 0;
    int32_t hits = 0, overflows = 0;

    std::ofstream out_scores_f;
    if (!out_scores_path.empty()) {
        out_scores_f.open(out_scores_path);
        if (!out_scores_f) {
            std::cerr << "Failed to open --out-scores: " << out_scores_path << "\n";
            return 3;
        }
    }

    volatile float sink_fused = 0.0f;
    (void)sink_fused;
    for (int32_t it = 0; it < iters; ++it) {
        if (cold) ranker.invalidate_context_cache();
        const auto & r = reqs[static_cast<size_t>(it) % reqs.size()];
        const int32_t ak = static_cast<int32_t>(r.candidates.size());
        sum_actual_k += ak;
        if (ak < min_actual_k) min_actual_k = ak;
        if (ak > max_actual_k) max_actual_k = ak;
        size_t chars = 0;
        for (const auto & cs : r.candidates) chars += utf8_char_count(cs);
        sum_cand_chars += static_cast<double>(chars);

        const auto m = ranker.score(r.left, r.right, r.candidates, /*style_id=*/1);
        const auto tf0 = Clock::now();
        if (!r.viterbi_costs.empty() && r.viterbi_costs.size() >= m.scores.size()) {
            float min_v = r.viterbi_costs[0];
            for (size_t k = 1; k < m.scores.size(); ++k) {
                if (r.viterbi_costs[k] < min_v) min_v = r.viterbi_costs[k];
            }
            float best_s = -1e30f;
            for (size_t k = 0; k < m.scores.size(); ++k) {
                const float f = m.scores[k] - 1.5f * ((r.viterbi_costs[k] - min_v) / 1000.0f);
                if (f > best_s) best_s = f;
            }
            sink_fused = best_s;
        }
        const double f_ms = std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
        if (out_scores_f) {
            nlohmann::json row = {{"idx", it}, {"scores", m.scores}, {"elapsed_ms", m.elapsed_ms}};
            out_scores_f << row.dump() << "\n";
        }
        lats.push_back(m.elapsed_ms);
        tok_ms.push_back(m.tokenize_ms);
        ctx_ms.push_back(m.context_ms);
        cand_ms.push_back(m.candidate_ms);
        bb_ms.push_back(m.backbone_ms);
        hd_ms.push_back(m.head_ms);
        fus_ms.push_back(f_ms);
        if (r.candgen_ms >= 0.0) {
            cg_ms.push_back(r.candgen_ms);
            e2e_ms.push_back(r.candgen_ms + m.elapsed_ms + f_ms);
        }
        sum_ctx_tok += m.ctx_tokens;
        sum_trie += m.total_trie_nodes;
        sum_sub += m.sub_batches;
        if (m.context_cache_hit) ++hits;
        if (m.fallback_overflow) ++overflows;
    }
    const auto mem_end = read_mem_stats();

    auto avg = [](const std::vector<double> & v) {
        return v.empty() ? 0.0 : std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
    };
    const double n = static_cast<double>(iters);
    const int32_t requested_k = jsonl_path.empty() ? num_cands : (max_k > 0 ? max_k : max_actual_k);

    nlohmann::json j = {
        {"model", model_path},
        {"kernel", ranker.active_kernel_name()},
        {"threads", n_threads},
        {"scenario", scenario},
        {"requested_k", requested_k},
        {"num_candidates", requested_k},
        {"actual_k_mean", sum_actual_k / n},
        {"actual_k_min", min_actual_k},
        {"actual_k_max", max_actual_k},
        {"avg_cand_chars", sum_cand_chars / n},
        {"dataset", jsonl_path.empty() ? (warm_cache ? "short_warm" : "short_cold") : jsonl_path},
        {"cold", cold},
        {"warm", warm_cache},
        {"iters", iters},
        {"load_ms", load_ms},
        {"p50_ms", percentile(lats, 50.0)},
        {"p90_ms", percentile(lats, 90.0)},
        {"p95_ms", percentile(lats, 95.0)},
        {"p99_ms", percentile(lats, 99.0)},
        {"mean_ms", avg(lats)},
        {"avg_tok_ms", avg(tok_ms)},
        {"avg_ctx_ms", avg(ctx_ms)},
        {"avg_cand_ms", avg(cand_ms)},
        {"avg_backbone_ms", avg(bb_ms)},
        {"avg_head_ms", avg(hd_ms)},
        {"avg_fusion_ms", avg(fus_ms)},
        {"avg_ctx_tokens", sum_ctx_tok / n},
        {"avg_trie_nodes", sum_trie / n},
        {"avg_sub_batches", sum_sub / n},
        {"cache_hit_rate", static_cast<double>(hits) / n},
        {"overflow_count", overflows},
        {"rss_before_mib", mem0.rss_mib},
        {"rss_after_load_mib", mem_load.rss_mib},
        {"rss_after_run_mib", mem_end.rss_mib},
        {"peak_rss_mib", mem_end.peak_rss_mib},
        {"pss_after_load_mib", mem_load.pss_mib},
        {"pss_after_run_mib", mem_end.pss_mib},
    };
    if (!e2e_ms.empty()) {
        j["candgen_p50_ms"] = percentile(cg_ms, 50.0);
        j["candgen_p95_ms"] = percentile(cg_ms, 95.0);
        j["e2e_p50_ms"] = percentile(e2e_ms, 50.0);
        j["e2e_p90_ms"] = percentile(e2e_ms, 90.0);
        j["e2e_p95_ms"] = percentile(e2e_ms, 95.0);
        j["e2e_p99_ms"] = percentile(e2e_ms, 99.0);
    }
    std::cout << j.dump() << "\n";
    return 0;
}
