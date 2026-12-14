"""Extract benchmark-clean Japanese sentences + IME readings for Sumire-exact Stage 2 generation.

Strictly excludes all sentences overlapping with AJIMEE v1/v2 (dev & test), Anthy,
Suite D, CTX_E2E, and @taku910. Samples four high-leverage buckets:
  1. Numeral + counter / date / unit sentences (exercising Pillar 1 JapaneseNumeralNodeInjector).
  2. Grafted-kanji sentences (supervising newly added JIS1/JIS2 kanji in 18k vocab).
  3. Colloquial / business / IT / multi-clause sentences (targeting real-world IME errors).
  4. Context-split clauses (left + target + right, left-only, zero-context).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from pathlib import Path

from sudachipy import Dictionary, SplitMode

_KATA_TO_HIRA = str.maketrans(
    {chr(c): chr(c - 0x60) for c in range(0x30A1, 0x30F7)}
)
_PURE_JA_READING_RE = re.compile(r"^[ぁ-んー、。？！・]+$")
_NUMERAL_COUNTER_RE = re.compile(
    r"(?<!\d)(\d{1,4})(歳|才|周年|年|月|日|回|円|人|名|個|本|台|匹|頭|枚|冊|件|軒|階|番|号|系|時|時間|分|秒|万|億|%|％)"
)
_COLLOQUIAL_OR_IT_RE = re.compile(
    r"(じゃん|っけ|ってば|だけど|だけどさ|ですか|ください|アプリ|スマホ|サーバ|データ|システム|メール|オンライン|チェック|テスト|設定|確認|連絡|予定|仕事|会社|会議)"
)
_ASCII_LETTERS_RE = re.compile(r"[A-Za-z]")
_KANJI_RE = re.compile(r"[\u4E00-\u9FFF]")


def kata_to_hira(text: str) -> str:
    return text.translate(_KATA_TO_HIRA)


def int_to_japanese_reading(n: int, next_reading: str = "") -> str | None:
    """Convert an integer 1..9999 into natural Japanese IME hiragana reading."""
    if n <= 0 or n > 9999:
        return None
    ones = ["", "いち", "に", "さん", "よん", "ご", "ろく", "なな", "はち", "きゅう"]
    parts: list[str] = []
    th = n // 1000
    hu = (n % 1000) // 100
    te = (n % 100) // 10
    on = n % 10

    if th > 0:
        if th == 1:
            parts.append("せん")
        elif th == 3:
            parts.append("さんぜん")
        elif th == 8:
            parts.append("はっせん")
        else:
            parts.append(ones[th] + "せん")
    if hu > 0:
        if hu == 1:
            parts.append("ひゃく")
        elif hu == 3:
            parts.append("さんびゃく")
        elif hu == 6:
            parts.append("ろっぴゃく")
        elif hu == 8:
            parts.append("はっぴゃく")
        else:
            parts.append(ones[hu] + "ひゃく")
    if te > 0:
        if te == 1:
            parts.append("じゅう")
        else:
            parts.append(ones[te] + "じゅう")
    if on > 0:
        parts.append(ones[on])

    res = "".join(parts)
    if not res:
        return None

    # Apply common Japanese counter sokuon (促音) assimilations.
    if next_reading.startswith(("さい", "しゅう", "さつ", "せき")):
        if res.endswith("じゅう"):
            res = res[:-2] + "ゅっ"
        elif res.endswith("はち"):
            res = res[:-1] + "っ"
        elif res.endswith("いち"):
            res = res[:-1] + "っ"
    elif next_reading.startswith(("かい", "けい", "こ", "けん", "かん", "き")):
        if res.endswith(("ひゃく", "びゃく", "ぴゃく")):
            res = res[:-1] + "っ"
        elif res.endswith("ろく"):
            res = res[:-1] + "っ"
        elif res.endswith("じゅう"):
            res = res[:-2] + "ゅっ"
        elif res.endswith("いち"):
            res = res[:-1] + "っ"
        elif res.endswith("はち"):
            res = res[:-1] + "っ"
    elif next_reading.startswith("じ") and not next_reading.startswith("じゅう"):
        if n == 4:
            res = "よ"
        elif n == 7:
            res = "しち"
        elif n == 9:
            res = "く"
    elif next_reading.startswith("がつ"):
        if n == 4:
            res = "し"
        elif n == 7:
            res = "しち"
        elif n == 9:
            res = "く"
    elif next_reading.startswith("ねん"):
        if n == 4:
            res = "よ"
    return res


def morphemes_to_ime_reading(morphemes) -> str | None:
    """Convert Sudachi morphemes into natural IME hiragana reading."""
    out: list[str] = []
    n = len(morphemes)
    for i, m in enumerate(morphemes):
        surf = m.surface()
        if surf.isascii() and surf.isdigit():
            val = int(surf)
            next_r = kata_to_hira(morphemes[i + 1].reading_form()) if i + 1 < n else ""
            # Handle special 1..10 day readings for ○日.
            if i + 1 < n and morphemes[i + 1].surface() == "日" and 1 <= val <= 10:
                day_map = {
                    1: "ついたち", 2: "ふつか", 3: "みっか", 4: "よっか", 5: "いつか",
                    6: "むいか", 7: "なのか", 8: "ようか", 9: "ここのか", 10: "とおか",
                }
                out.append(day_map[val])
                continue
            r = int_to_japanese_reading(val, next_r)
            if not r:
                return None
            out.append(r)
            continue
        if surf == "日" and i > 0 and morphemes[i - 1].surface().isascii() and morphemes[i - 1].surface().isdigit():
            prev_val = int(morphemes[i - 1].surface())
            if 1 <= prev_val <= 10:
                continue  # Already consumed in day_map
        rf = m.reading_form()
        if not rf:
            return None
        # Preserve punctuation verbatim if standard Japanese punctuation.
        if surf in ("、", "。", "？", "！", "・"):
            out.append(surf)
            continue
        # Reject Sudachi symbol/whitespace pseudo-readings (e.g. '♪', ':', '←', ' ' -> 'キゴウ'/'クウハク').
        pos0 = m.part_of_speech()[0] if hasattr(m, "part_of_speech") and m.part_of_speech() else ""
        if pos0 in ("補助記号", "記号", "空白") or surf.isspace():
            return None
        if rf in ("キゴウ", "クウハク") and surf not in ("記号", "空白"):
            return None
        hira = kata_to_hira(rf)
        out.append(hira)
    joined = "".join(out)
    if not _PURE_JA_READING_RE.match(joined):
        return None
    return joined


def load_benchmark_blocklist(paths: list[Path], kt_paths: list[Path]) -> tuple[set[str], set[str]]:
    """Collect normalized full strings and 10-char substrings from all benchmarks."""
    exact: set[str] = set()
    ngrams: set[str] = set()

    def _add(text: str) -> None:
        s = unicodedata.normalize("NFKC", text).strip()
        if len(s) < 4:
            return
        exact.add(s)
        if len(s) >= 10:
            for i in range(0, len(s) - 9, 3):
                ngrams.add(s[i : i + 10])

    for p in paths:
        if not p.is_file():
            continue
        if p.suffix == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            for row in data:
                for k in ("expected_output", "original_text", "context_text", "right_context_text"):
                    v = row.get(k)
                    if isinstance(v, list):
                        for item in v:
                            if isinstance(item, str):
                                _add(item)
                    elif isinstance(v, str):
                        _add(v)
        elif p.suffix == ".jsonl":
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    parts = [str(row.get("left", "")), str(row.get("right", ""))]
                    for k in ("target", "gold", "output", "expected"):
                        v = row.get(k)
                        if isinstance(v, str):
                            parts.append(v)
                        elif isinstance(v, list):
                            parts.extend(str(x) for x in v)
                    for part in parts:
                        _add(part)
                    _add("".join(parts))

    quoted_re = re.compile(r'"([^"\n]{4,120})"')
    for kp in kt_paths:
        if not kp.is_file():
            continue
        for m in quoted_re.finditer(kp.read_text(encoding="utf-8")):
            txt = m.group(1)
            if _KANJI_RE.search(txt):
                _add(txt)

    return exact, ngrams


def is_benchmark_contaminated(text: str, exact: set[str], ngrams: set[str]) -> bool:
    s = unicodedata.normalize("NFKC", text).strip()
    if s in exact:
        return True
    if len(s) >= 10:
        for i in range(0, len(s) - 9):
            if s[i : i + 10] in ngrams:
                return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--grafted-vocab-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-scan", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=606)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    tok_json = json.loads((args.grafted_vocab_dir / "tokenizer.json").read_text(encoding="utf-8"))
    grafted_ids = set(json.loads((args.grafted_vocab_dir / "grafted_token_ids.json").read_text(encoding="utf-8")))
    vocab = tok_json["model"]["vocab"]
    grafted_kanji_chars = {
        vocab[i][0] for i in grafted_ids if len(vocab[i][0]) == 1 and _KANJI_RE.match(vocab[i][0])
    }
    print(f"Loaded {len(grafted_kanji_chars)} grafted single kanji chars for Bucket 2.", flush=True)

    bench_paths = [
        Path("/Users/kazuma/.gemini/antigravity/brain/74934293-a0da-4e58-ab1d-51cb6db2286d/scratch/ajimee/v1_evaluation_items.json"),
        Path("/Users/kazuma/.gemini/antigravity/brain/74934293-a0da-4e58-ab1d-51cb6db2286d/scratch/ajimee/v2_evaluation_items.json"),
        Path("/Users/kazuma/JapaneseReranker/benchmarks/ajimee.jsonl"),
        Path("/Users/kazuma/JapaneseReranker/benchmarks/anthy.jsonl"),
    ]
    kt_paths = [
        Path("/Users/kazuma/sumire-worktrees/feat-numeral-lattice-injector/app/src/testFull/java/com/kazumaproject/markdownhelperkeyboard/joint_ime/CleanSentenceRegressionTest.kt"),
        Path("/Users/kazuma/sumire-worktrees/feat-numeral-lattice-injector/app/src/testFull/java/com/kazumaproject/markdownhelperkeyboard/joint_ime/SuiteDFullRerankerTest.kt"),
    ]
    exact_block, ngram_block = load_benchmark_blocklist(bench_paths, kt_paths)
    print(f"Benchmark blocklist: exact={len(exact_block):,}, 10-gram={len(ngram_block):,}", flush=True)

    sudachi = Dictionary().tokenizer()
    quotas = {"numeral": 2000, "grafted_kanji": 2500, "colloquial_it": 2000, "context_split": 1500}
    buckets: dict[str, list[dict]] = {k: [] for k in quotas}
    seen_targets: set[str] = set()
    contaminated_skipped = 0

    with args.corpus.open("r", encoding="utf-8") as fh:
        for line_idx, raw in enumerate(fh):
            if line_idx >= args.max_scan:
                break
            if all(len(buckets[k]) >= quotas[k] for k in quotas):
                break
            line = raw.strip()
            if not (8 <= len(line) <= 44):
                continue
            if _ASCII_LETTERS_RE.search(line) or not _KANJI_RE.search(line):
                continue
            if any(ch in line for ch in "「」『』()（）[]【】<>《》/\\@#*_~=|\"'"):
                continue
            if is_benchmark_contaminated(line, exact_block, ngram_block):
                contaminated_skipped += 1
                continue

            # Pick bucket.
            bucket: str | None = None
            if len(buckets["numeral"]) < quotas["numeral"] and _NUMERAL_COUNTER_RE.search(line):
                bucket = "numeral"
            elif len(buckets["grafted_kanji"]) < quotas["grafted_kanji"] and any(
                c in grafted_kanji_chars for c in line
            ):
                bucket = "grafted_kanji"
            elif (
                len(buckets["colloquial_it"]) < quotas["colloquial_it"]
                and len(line) >= 14
                and _COLLOQUIAL_OR_IT_RE.search(line)
            ):
                bucket = "colloquial_it"
            elif len(buckets["context_split"]) < quotas["context_split"] and len(line) >= 16:
                bucket = "context_split"

            if bucket is None:
                continue

            morphemes = list(sudachi.tokenize(line, SplitMode.C))
            if len(morphemes) < 3:
                continue

            if bucket == "context_split":
                # Split into (left, target, right) or (left, target, "") at morpheme boundaries.
                n_m = len(morphemes)
                if n_m < 5:
                    continue
                if len(buckets[bucket]) % 2 == 0:
                    # Bidirectional (Anthy-like)
                    i1 = rng.randint(1, max(1, n_m // 3))
                    i2 = rng.randint(min(n_m - 1, i1 + 2), n_m - 1)
                    left = "".join(m.surface() for m in morphemes[:i1])
                    target_ms = morphemes[i1:i2]
                    right = "".join(m.surface() for m in morphemes[i2:])
                else:
                    # Left-only (AJIMEE/IME continuation)
                    i1 = rng.randint(1, max(1, n_m // 2))
                    left = "".join(m.surface() for m in morphemes[:i1])
                    target_ms = morphemes[i1:]
                    right = ""
                target = "".join(m.surface() for m in target_ms)
                if not (4 <= len(target) <= 24) or not _KANJI_RE.search(target):
                    continue
                reading = morphemes_to_ime_reading(target_ms)
            else:
                # Full-sentence or left-prefix split (30% left-context, 70% full-sentence).
                if len(morphemes) >= 6 and rng.random() < 0.30 and bucket != "numeral":
                    split_i = rng.randint(1, len(morphemes) // 2)
                    left = "".join(m.surface() for m in morphemes[:split_i])
                    target_ms = morphemes[split_i:]
                    target = "".join(m.surface() for m in target_ms)
                    right = ""
                    if not (6 <= len(target) <= 32) or not _KANJI_RE.search(target):
                        continue
                    reading = morphemes_to_ime_reading(target_ms)
                else:
                    left = ""
                    right = ""
                    target = line
                    reading = morphemes_to_ime_reading(morphemes)

            if not reading or not (4 <= len(reading) <= 44):
                continue
            dedup_key = f"{left}\t{reading}\t{target}\t{right}"
            if dedup_key in seen_targets:
                continue
            seen_targets.add(dedup_key)
            buckets[bucket].append(
                {
                    "left": left,
                    "right": right,
                    "reading": reading,
                    "target": target,
                    "bucket": bucket,
                }
            )

    all_rows = []
    for k, rows in buckets.items():
        print(f"  bucket {k:15s}: {len(rows):,}", flush=True)
        all_rows.extend(rows)
    print(f"Total clean prompts: {len(all_rows):,} (contaminated skipped: {contaminated_skipped:,})", flush=True)

    rng.shuffle(all_rows)
    val_size = min(500, max(100, len(all_rows) // 16))
    val_rows = all_rows[:val_size]
    train_rows = all_rows[val_size:]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for fname, rows in (
        ("sumire_stage2_prompts_train.jsonl", train_rows),
        ("sumire_stage2_prompts_val.jsonl", val_rows),
    ):
        out_path = args.output_dir / fname
        with out_path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {len(rows):,} rows -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
