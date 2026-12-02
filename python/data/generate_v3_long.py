"""Generate long-span and punctuated N-best Stage 2 examples for v3 Bidirectional Prose Reranker.

Produces three balanced archetypes directly from clean Japanese prose corpora while
strictly excluding any overlap with AJIMEE-Bench and Anthy benchmarks via ``LeakFilter``:
  1. ``full_no_ctx``  : full sentence / long clause (12-52 chars), left="", right=""
  2. ``long_left_ctx``: left context (preceding clause/sentence) + long clause (10-45 chars), right=""
  3. ``long_bi_ctx``  : bidirectional multi-clause span (10-35 chars) with both left and right context

Preserves Japanese punctuation (``、。・「」（）？！``) inside readings and converts
in parallel via ``scripts/kotlin_cli_batch.sh --with-scores`` so continuous Viterbi
costs are included for Fusion-Aware Stage 2 training.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from sudachipy import Dictionary, Tokenizer

from python.data.converters.base import normalize_reading
from python.data.generate_fim import MAX_LEFT_CHARS, LeakFilter

LOGGER = logging.getLogger(__name__)

# Allowed punctuation preserved verbatim inside IME readings (mirrors AJIMEE-Bench).
_PRESERVED_PUNCT = frozenset("、。・「」（）？！")
_VALID_READING_CHAR_RE = re.compile(r"^[\u3041-\u3096ー、。・「」（）？！]+$")
_KANJI_RE = re.compile(r"[\u4e00-\u9fff\u3005]")
_BAD_SURFACE_RE = re.compile(r"[A-Za-z0-9ａ-ｚＡ-Ｚ０-９@#http://https://]")
_SPLIT_CLAUSE_RE = re.compile(r"(?<=[。！？、])")


def _extract_leak_filter(benchmark_paths: list[Path]) -> LeakFilter:
    lf = LeakFilter(min_match_chars=15)
    for bpath in benchmark_paths:
        if not bpath.is_file():
            continue
        texts: list[str] = []
        with bpath.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                left = str(rec.get("left", ""))
                right = str(rec.get("right", ""))
                target = str(rec.get("target", ""))
                if not target and isinstance(rec.get("acceptable_answers"), list) and rec["acceptable_answers"]:
                    target = str(rec["acceptable_answers"][0])
                full = f"{left}{target}{right}"
                if full:
                    texts.append(full)
                if target:
                    texts.append(target)
        lf.add_texts(texts)
    LOGGER.info("LeakFilter loaded %d shingles from %d benchmark files.", lf.num_shingles, len(benchmark_paths))
    return lf


def _morphemes_to_reading(morphemes: list[Any]) -> str | None:
    """Convert Sudachi morphemes to a hiragana + preserved-punctuation reading."""
    parts: list[str] = []
    for m in morphemes:
        surf = m.surface()
        if not surf:
            continue
        if len(surf) == 1 and surf in _PRESERVED_PUNCT:
            parts.append(surf)
            continue
        pos0 = m.part_of_speech()[0]
        if pos0 in ("空白", "補助記号", "記号"):
            # Reject other symbols/brackets not in preserved set.
            return None
        r = normalize_reading(m.reading_form())
        if not r or r == "*":
            return None
        parts.append(r)
    reading = "".join(parts)
    if not reading or not _VALID_READING_CHAR_RE.match(reading):
        return None
    return reading


def _sample_long_items(
    corpus_path: Path,
    leak_filter: LeakFilter,
    *,
    num_candidates_to_convert: int,
    seed: int = 42,
) -> list[dict[str, str]]:
    """Stream sentences from ``corpus_path`` and extract long/punctuated FIM-like triples."""
    rng = random.Random(seed)
    tokenizer = Dictionary().create()
    mode = Tokenizer.SplitMode.C

    # Read a large reservoir of clean Japanese lines (skipping lines with ASCII/digits).
    LOGGER.info("Scanning %s for clean long Japanese sentences...", corpus_path)
    clean_lines: list[str] = []
    with corpus_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not (14 <= len(s) <= 140):
                continue
            if _BAD_SURFACE_RE.search(s):
                continue
            if not _KANJI_RE.search(s):
                continue
            clean_lines.append(s)
    LOGGER.info("Found %d clean Japanese lines (14-140 chars, kanji-bearing, no ASCII/digits).", len(clean_lines))

    # Build adjacent sentence pairs BEFORE shuffling so left-context pairs come from real discourse!
    indices = list(range(len(clean_lines)))
    rng.shuffle(indices)

    items: list[dict[str, str]] = []
    seen_readings: set[str] = set()
    t0 = time.perf_counter()

    for idx in indices:
        if len(items) >= num_candidates_to_convert:
            break
        sent = clean_lines[idx]
        if leak_filter.is_leaked(sent):
            continue

        morphemes = list(tokenizer.tokenize(sent, mode))
        n_m = len(morphemes)
        if n_m < 5:
            continue

        # Choose archetype: 35% full_no_ctx, 35% long_left_ctx, 30% long_bi_ctx
        u = rng.random()
        left = ""
        right = ""
        span_morphemes: list[Any] = []
        archetype = ""

        if u < 0.35:
            # Archetype 1: Full sentence (or long leading clause), no context
            if len(sent) <= 48:
                span_morphemes = morphemes
            else:
                # Take first 8..min(n_m, 24) morphemes
                end = rng.randint(min(8, n_m), min(n_m, 22))
                span_morphemes = morphemes[:end]
            archetype = "full_no_ctx"
        elif u < 0.70:
            # Archetype 2: Left context + long continuation, right=""
            if rng.random() < 0.45 and idx > 0:
                prev_sent = clean_lines[idx - 1]
                if not leak_filter.is_leaked(prev_sent) and len(sent) <= 45:
                    left = prev_sent[-MAX_LEFT_CHARS:]
                    span_morphemes = morphemes
                    archetype = "long_left_ctx"
            if not span_morphemes:
                # Split inside sentence: left = [:split], target = [split:]
                split_lo = max(2, int(n_m * 0.25))
                split_hi = max(split_lo, int(n_m * 0.60))
                split = rng.randint(split_lo, split_hi)
                left = "".join(m.surface() for m in morphemes[:split])[-MAX_LEFT_CHARS:]
                span_morphemes = morphemes[split:]
                archetype = "long_left_ctx"
        else:
            # Archetype 3: Bidirectional long/multi-clause span
            if n_m < 8:
                continue
            start = rng.randint(2, max(2, n_m // 3))
            end = rng.randint(min(n_m - 2, start + 4), min(n_m - 1, start + 16))
            if end <= start + 3 or end >= n_m:
                continue
            left = "".join(m.surface() for m in morphemes[:start])[-MAX_LEFT_CHARS:]
            span_morphemes = morphemes[start:end]
            right = "".join(m.surface() for m in morphemes[end:])[:32]
            archetype = "long_bi_ctx"

        target = "".join(m.surface() for m in span_morphemes)
        if not (10 <= len(target) <= 48) or not _KANJI_RE.search(target):
            continue
        reading = _morphemes_to_reading(span_morphemes)
        if reading is None or not (12 <= len(reading) <= 58):
            continue
        # Deduplicate exact readings for high conversion throughput and diversity.
        if reading in seen_readings:
            continue
        seen_readings.add(reading)

        items.append(
            {
                "left": left,
                "right": right,
                "reading": reading,
                "target": target,
                "archetype": archetype,
            }
        )
        if len(items) % 25_000 == 0:
            LOGGER.info(
                "Sampled %d / %d long spans (%.1fs)",
                len(items),
                num_candidates_to_convert,
                time.perf_counter() - t0,
            )

    LOGGER.info("Sampled %d unique long/punctuated spans in %.1fs.", len(items), time.perf_counter() - t0)
    return items


def _convert_batch_kotlin(
    readings: list[str],
    *,
    top_k: int = 10,
    threads: int = 6,
) -> dict[str, dict[str, Any]]:
    """Run ``scripts/kotlin_cli_batch.sh --with-scores`` on all readings."""
    with tempfile.TemporaryDirectory(prefix="v3_long_kotlin_") as tmpdir:
        in_file = Path(tmpdir) / "readings.txt"
        out_file = Path(tmpdir) / "nbest.jsonl"
        in_file.write_text("\n".join(readings) + "\n", encoding="utf-8")

        cmd = [
            "bash",
            "scripts/kotlin_cli_batch.sh",
            "--input",
            str(in_file),
            "--output",
            str(out_file),
            "--top-k",
            str(top_k),
            "--threads",
            str(threads),
            "--with-scores",
        ]
        LOGGER.info("Running Kotlin batch converter on %d long readings...", len(readings))
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"kotlin_cli_batch.sh failed (rc={proc.returncode}):\n"
                f"STDOUT: {proc.stdout[-1000:]}\nSTDERR: {proc.stderr[-1000:]}"
            )
        LOGGER.info(
            "Kotlin batch conversion finished in %.1fs (%s).",
            time.perf_counter() - t0,
            proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "ok",
        )

        results: dict[str, dict[str, Any]] = {}
        with out_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                results[str(rec["reading"])] = rec
        return results


def generate_v3_long_dataset(
    corpus_path: Path,
    benchmark_paths: list[Path],
    output_path: Path,
    *,
    target_examples: int = 80_000,
    convert_pool_size: int = 160_000,
    top_k: int = 10,
    threads: int = 6,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate long/punctuated Stage 2 N-best JSONL records."""
    leak_filter = _extract_leak_filter(benchmark_paths)
    raw_items = _sample_long_items(
        corpus_path,
        leak_filter,
        num_candidates_to_convert=convert_pool_size,
        seed=seed,
    )

    readings = [it["reading"] for it in raw_items]
    converted = _convert_batch_kotlin(readings, top_k=top_k, threads=threads)

    records: list[dict[str, Any]] = []
    archetype_counts: dict[str, int] = {}
    punct_count = 0
    hard_count = 0

    for it in raw_items:
        conv = converted.get(it["reading"])
        if not conv:
            continue
        cands = [str(c) for c in conv.get("candidates", [])[:top_k]]
        costs = conv.get("costs", [])[: len(cands)]
        if len(cands) < 2:
            continue
        target = it["target"]
        if target not in cands:
            continue
        label = cands.index(target)

        rec: dict[str, Any] = {
            "left": it["left"],
            "right": it["right"],
            "reading": it["reading"],
            "target": target,
            "candidates": cands,
            "label": label,
            "granularity": it["archetype"],
        }
        if len(costs) == len(cands):
            # Continuous Viterbi scores = -cost (higher is better), matching generate_nbest.py
            rec["viterbi_scores"] = [-float(c) for c in costs]
        records.append(rec)

        archetype_counts[it["archetype"]] = archetype_counts.get(it["archetype"], 0) + 1
        if any(ch in _PRESERVED_PUNCT for ch in it["reading"]):
            punct_count += 1
        if label > 0:
            hard_count += 1

    # Prioritize keeping ALL hard cases (label > 0) + balanced easy cases up to target_examples.
    rng = random.Random(seed + 1)
    if len(records) > target_examples:
        hard = [r for r in records if r["label"] > 0]
        easy = [r for r in records if r["label"] == 0]
        rng.shuffle(hard)
        rng.shuffle(easy)
        # Keep up to 65% hard cases so model learns strong reranking while staying well-calibrated.
        n_hard = min(len(hard), int(target_examples * 0.65))
        n_easy = min(len(easy), target_examples - n_hard)
        selected = hard[:n_hard] + easy[:n_easy]
        rng.shuffle(selected)
    else:
        selected = records
        rng.shuffle(selected)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for rec in selected:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    final_hard = sum(1 for r in selected if r["label"] > 0)
    final_punct = sum(1 for r in selected if any(ch in _PRESERVED_PUNCT for ch in r["reading"]))
    final_arch: dict[str, int] = {}
    for r in selected:
        g = str(r["granularity"])
        final_arch[g] = final_arch.get(g, 0) + 1

    stats = {
        "pool_sampled": len(raw_items),
        "oracle_hits": len(records),
        "oracle_hit_rate": len(records) / max(len(raw_items), 1),
        "final_examples": len(selected),
        "final_hard_label_gt0": final_hard,
        "final_hard_ratio": final_hard / max(len(selected), 1),
        "final_punct_examples": final_punct,
        "final_punct_ratio": final_punct / max(len(selected), 1),
        "archetypes": final_arch,
        "output_path": str(output_path),
    }
    return stats


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Generate v3 long/punctuated Stage 2 N-best dataset.")
    parser.add_argument("--corpus", type=Path, default=Path("data/bundle/stage1_lm_corpus.txt"))
    parser.add_argument(
        "--benchmarks",
        type=Path,
        nargs="+",
        default=[Path("benchmarks/ajimee.jsonl"), Path("benchmarks/anthy.jsonl")],
    )
    parser.add_argument("--output", type=Path, default=Path("data/bundle/stage2_nbest_v3_long.jsonl"))
    parser.add_argument("--target-examples", type=int, default=80_000)
    parser.add_argument("--convert-pool-size", type=int, default=160_000)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = generate_v3_long_dataset(
        corpus_path=args.corpus,
        benchmark_paths=args.benchmarks,
        output_path=args.output,
        target_examples=args.target_examples,
        convert_pool_size=args.convert_pool_size,
        top_k=args.top_k,
        threads=args.threads,
        seed=args.seed,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
