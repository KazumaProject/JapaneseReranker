"""Build a leak-filtered 50% Japanese Wikipedia + 50% Web Stage 1 LM corpus for v5.

Because AJIMEE-Bench is derived from Japanese Wikipedia, this builder applies an
article-level 10-character sliding-window shingle filter against ALL benchmark files
(AJIMEE + Anthy): if ANY 10-char substring from any benchmark sentence appears anywhere
inside a Wikipedia article, the ENTIRE article is dropped before sentence extraction.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from datasets import load_dataset

DEFAULT_BENCHMARKS: tuple[Path, ...] = (
    Path("benchmarks/ajimee.jsonl"),
    Path("benchmarks/anthy.jsonl"),
)

_JP_CHAR_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]")
_KANJI_RE = re.compile(r"[\u4E00-\u9FFF]")
_URL_RE = re.compile(r"https?://|www\.")
_SENT_SPLIT_RE = re.compile(r"(?<=[。！？])\s*")


def build_strict_benchmark_shingles(
    benchmark_paths: Sequence[Path],
    *,
    shingle_len: int = 10,
    step: int = 2,
) -> tuple[set[str], set[str]]:
    """Build exact-target (short 6-9 char) and 10-char shingle sets from AJIMEE + Anthy."""
    short_targets: set[str] = set()
    shingles: set[str] = set()

    for path in benchmark_paths:
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                left = str(rec.get("left", ""))
                right = str(rec.get("right", ""))
                answers = [str(a) for a in rec.get("acceptable_answers", [])]
                if not answers and rec.get("target"):
                    answers = [str(rec["target"])]
                for ans in answers:
                    if 6 <= len(ans) < shingle_len:
                        short_targets.add(ans)
                    full = f"{left}{ans}{right}".strip()
                    if len(full) >= shingle_len:
                        for i in range(0, len(full) - shingle_len + 1, step):
                            shingles.add(full[i : i + shingle_len])
                    elif len(full) >= 6:
                        short_targets.add(full)
    return short_targets, shingles


def text_has_benchmark_leak(
    text: str,
    exact_targets: set[str],
    shingles: set[str],
    *,
    shingle_len: int = 10,
) -> bool:
    """Return True if ``text`` matches any 10-char shingle or short exact target in O(len(text))."""
    n = len(text)
    if n >= shingle_len:
        for i in range(n - shingle_len + 1):
            if text[i : i + shingle_len] in shingles:
                return True
    if exact_targets:
        # Check short (6..9 char) exact targets via O(len) hash lookups instead of O(|targets|).
        for k in (6, 7, 8, 9):
            if n >= k:
                for i in range(n - k + 1):
                    if text[i : i + k] in exact_targets:
                        return True
    return False


def _extract_clean_wiki_lines(article_text: str) -> list[str]:
    out: list[str] = []
    for para in article_text.splitlines():
        p = para.strip()
        if len(p) < 20 or _URL_RE.search(p):
            continue
        if p.startswith(("==", "*", "|", "{", "}", "Category:", "ファイル:", "出典", "参考文献", "外部リンク")):
            continue
        for sent in _SENT_SPLIT_RE.split(p):
            s = sent.strip()
            if not (18 <= len(s) <= 260):
                continue
            if not _KANJI_RE.search(s):
                continue
            jp_ratio = len(_JP_CHAR_RE.findall(s)) / max(1, len(s))
            if jp_ratio < 0.55:
                continue
            out.append(s)
    return out


def build_v5_stage1_corpus(
    web_corpus_path: Path,
    output_path: Path,
    *,
    benchmark_paths: Sequence[Path] = DEFAULT_BENCHMARKS,
    wiki_target_mb: float = 200.0,
    web_target_mb: float = 200.0,
    wiki_config: str = "20231101.ja",
    seed: int = 505,
) -> dict[str, Any]:
    """Stream leak-filtered Japanese Wikipedia + sample Web corpus into one shuffled file."""
    rng = random.Random(seed)
    exact_targets, shingles = build_strict_benchmark_shingles(benchmark_paths)

    wiki_target_bytes = int(wiki_target_mb * 1024 * 1024)
    web_target_bytes = int(web_target_mb * 1024 * 1024)

    wiki_lines: list[str] = []
    wiki_bytes = 0
    wiki_articles_seen = 0
    wiki_articles_dropped_leak = 0

    ds = load_dataset("wikimedia/wikipedia", wiki_config, split="train", streaming=True)
    for row in ds:
        wiki_articles_seen += 1
        text = str(row.get("text", ""))
        if not text:
            continue
        # Drop the ENTIRE Wikipedia article if ANY 10-char benchmark shingle matches.
        if text_has_benchmark_leak(text, exact_targets, shingles):
            wiki_articles_dropped_leak += 1
            continue
        for line in _extract_clean_wiki_lines(text):
            wiki_lines.append(line)
            wiki_bytes += len(line.encode()) + 1
            if wiki_bytes >= wiki_target_bytes:
                break
        if wiki_bytes >= wiki_target_bytes:
            break
        if wiki_articles_seen % 10_000 == 0:
            print(
                f"[v5_corpus] wiki articles={wiki_articles_seen:,} | "
                f"dropped_leak={wiki_articles_dropped_leak:,} | "
                f"collected={wiki_bytes / (1024*1024):.1f}/{wiki_target_mb:.0f} MiB",
                flush=True,
            )

    web_pool: list[str] = []
    web_dropped_leak = 0
    # Sample ~2x target lines before shuffling so we don't scan all 5M lines unnecessarily.
    web_scan_cap_bytes = int(web_target_bytes * 1.5)
    web_pool_bytes = 0
    with web_corpus_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            s = raw.strip()
            if len(s) < 12:
                continue
            if text_has_benchmark_leak(s, exact_targets, shingles):
                web_dropped_leak += 1
                continue
            web_pool.append(s)
            web_pool_bytes += len(s.encode()) + 1
            if web_pool_bytes >= web_scan_cap_bytes:
                break
    rng.shuffle(web_pool)

    web_lines: list[str] = []
    web_bytes = 0
    for line in web_pool:
        web_lines.append(line)
        web_bytes += len(line.encode()) + 1
        if web_bytes >= web_target_bytes:
            break

    combined = wiki_lines + web_lines
    rng.shuffle(combined)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as out:
        for line in combined:
            out.write(line + "\n")

    return {
        "output_path": str(output_path),
        "benchmark_shingles": len(shingles),
        "benchmark_exact_targets": len(exact_targets),
        "wiki_articles_seen": wiki_articles_seen,
        "wiki_articles_dropped_leak": wiki_articles_dropped_leak,
        "wiki_lines": len(wiki_lines),
        "wiki_mib": round(wiki_bytes / (1024 * 1024), 2),
        "web_lines": len(web_lines),
        "web_dropped_leak": web_dropped_leak,
        "web_mib": round(web_bytes / (1024 * 1024), 2),
        "total_lines": len(combined),
        "total_mib": round((wiki_bytes + web_bytes) / (1024 * 1024), 2),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build leak-free Wiki+Web Stage 1 corpus for v5.")
    parser.add_argument(
        "--web-corpus",
        type=Path,
        default=Path("data/bundle/stage1_lm_corpus.txt"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/bundle/stage1_lm_corpus_v5.txt"),
    )
    parser.add_argument("--wiki-mb", type=float, default=200.0)
    parser.add_argument("--web-mb", type=float, default=200.0)
    parser.add_argument("--seed", type=int, default=505)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    stats = build_v5_stage1_corpus(
        web_corpus_path=args.web_corpus,
        output_path=args.output,
        wiki_target_mb=args.wiki_mb,
        web_target_mb=args.web_mb,
        seed=args.seed,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
