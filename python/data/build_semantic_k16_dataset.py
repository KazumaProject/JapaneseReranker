"""Build the Nazuna Semantic-K16 dataset (Part A Stage 1.5 + Part B Stage 2 K=16 + 6-slice Dev Val).

Outputs Parquet shards ready for direct upload to Hugging Face (e.g. ``KazumaNaka/nazuna-semantic-k16``):
  - ``stage1_5_semantic/shard_XXX.parquet``: Semantic definition, homophone contrast, synonym/hypernym,
    Wikipedia lead definitions, Zipf-balanced homophone usage, and 50% general Japanese prose replay.
  - ``stage2_k16_raw/shard_XXX.parquet``: 500,000 K=16 real-candidate training examples across 6 pillars
    (homophone Zipf, WordNet sense contrast, Sumire K=16 replay, hiragana/clean guard, omission/flick,
    orthography style + reinforced Style-Bait).
  - ``stage2_k16_val/*.parquet``: 12,000 reading-disjoint development validation examples split into 6
    diagnostic slices.
  - ``manifest.json``: SHA-256 checksums, counts, leak-filter audit, and train/val disjointness proof.

Strictly leak-filtered against AJIMEE v1, AJIMEE v2 ALL (628), and Anthy (1,747).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import random
import re
import sqlite3
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from python.data.converters.base import is_kana_only, is_valid_hiragana_reading, normalize_reading
from python.data.generate_fim import DEFAULT_MIN_LEAK_MATCH_CHARS, LeakFilter
from python.data.generate_v6_generalization import (
    DEFAULT_FLICK_TYPO_PENALTY_RANGE,
    DEFAULT_OMISSION_PENALTY,
    generate_flick_typo_reading,
    strip_kana_modifiers,
)
from python.train.style import (
    BUILTIN_STYLE_PREFIXES,
    STYLE_FORMAL,
    STYLE_KANA,
    STYLE_NONE,
    STYLE_STANDARD,
    find_canonical_orthography_group,
    find_style_bait_styles,
)

LOGGER = logging.getLogger(__name__)

_KANJI_RE = re.compile(r"[\u4e00-\u9fff々]")
_HIRAGANA_ONLY_RE = re.compile(r"^[\u3041-\u9306ー]+$")
_PURE_HIRAGANA_RE = re.compile(r"^[\u3041-\u3096ー]+$")
_PURE_KATAKANA_RE = re.compile(r"^[\u30a1-\u30f6ー]+$")
_BAD_SURFACE_RE = re.compile(r"[a-zA-Z0-9\s\u3000\[\]{}<>（）()「」『』、。！？!?,.:;/\\|_~`@#$%^&*+=]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?])\s*")
_WIKI_PAREN_RE = re.compile(r"（[^（）]{1,80}）|\([^()]{1,80}\)")
_MULTI_SPACE_RE = re.compile(r"\s+")

DEFAULT_OFFICIAL_AJIMEE_V1 = Path("/Users/kazuma/JapaneseReranker/benchmarks/ajimee.jsonl")
DEFAULT_OFFICIAL_ANTHY = Path("/Users/kazuma/JapaneseReranker/benchmarks/anthy.jsonl")
DEFAULT_OFFICIAL_AJIMEE_V2_JSON = Path(
    "/Users/kazuma/mixed-ime-eval-artifacts/20261222-raw-lattice/official_ajimee_v2/evaluation_items.json"
)
DEFAULT_WORDNET_DB = Path("/Users/kazuma/NazunaSandbox/cache/wnjpn.db")
DEFAULT_CORPUS_FILES: tuple[Path, ...] = (
    Path("/Users/kazuma/JapaneseReranker/data/bundle/stage1_lm_corpus_v5.txt"),
    Path("/Users/kazuma/JapaneseReranker/data/bundle/stage1_lm_corpus.txt"),
)
DEFAULT_SUMIRE_K16_FILE = Path(
    "/Users/kazuma/sumire-worktrees/nazuna-v2/artifacts_v4/phase06f/sumire_nbest_344k_k16.jsonl"
)
DEFAULT_KOTLIN_BATCH_SCRIPT = Path("/Users/kazuma/JapaneseReranker/scripts/kotlin_cli_batch.sh")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_strict_official_leak_filter(
    *,
    ajimee_v1_path: Path = DEFAULT_OFFICIAL_AJIMEE_V1,
    ajimee_v2_json_path: Path = DEFAULT_OFFICIAL_AJIMEE_V2_JSON,
    anthy_path: Path = DEFAULT_OFFICIAL_ANTHY,
    min_match_chars: int = DEFAULT_MIN_LEAK_MATCH_CHARS,
) -> tuple[LeakFilter, dict[str, int]]:
    """Collect every sentence/context/expected string from AJIMEE v1, v2 ALL, and Anthy."""
    texts: list[str] = []
    counts: dict[str, int] = {}

    if ajimee_v1_path.is_file():
        n = 0
        for line in ajimee_v1_path.read_text("utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            n += 1
            for k in ("sentence", "left", "right"):
                v = r.get(k)
                if isinstance(v, str) and v.strip():
                    texts.append(v.strip())
            for ans in r.get("acceptable_answers") or []:
                if isinstance(ans, str) and ans.strip():
                    texts.append(f"{r.get('left', '')}{ans}{r.get('right', '')}")
        counts["ajimee_v1_rows"] = n

    if ajimee_v2_json_path.is_file():
        items = json.loads(ajimee_v2_json_path.read_text("utf-8"))
        counts["ajimee_v2_all_rows"] = len(items)
        for item in items:
            ctx = str(item.get("context_text") or "")
            rctx = str(item.get("right_context_text") or "")
            orig = str(item.get("original_text") or "")
            if orig.strip():
                texts.append(orig.strip())
            if ctx.strip():
                texts.append(ctx.strip())
            for ans in item.get("expected_output") or []:
                if isinstance(ans, str) and ans.strip():
                    texts.append(f"{ctx}{ans}{rctx}")

    if anthy_path.is_file():
        n = 0
        for line in anthy_path.read_text("utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            n += 1
            for k in ("sentence", "left", "right"):
                v = r.get(k)
                if isinstance(v, str) and v.strip():
                    texts.append(v.strip())
            for ans in r.get("acceptable_answers") or []:
                if isinstance(ans, str) and ans.strip():
                    texts.append(f"{r.get('left', '')}{ans}{r.get('right', '')}")
        counts["anthy_rows"] = n

    counts["total_leak_strings"] = len(texts)
    if not texts:
        raise RuntimeError("Official benchmark leak filter has 0 reference texts; aborting.")
    return LeakFilter.from_texts(texts, min_match_chars=min_match_chars), counts


def _is_val_reading(reading: str) -> bool:
    digest = hashlib.sha256(reading.encode("utf-8")).digest()
    return (int.from_bytes(digest[:4], "big") % 25) == 0  # 4% held-out by reading


def _clean_text(s: str) -> str:
    return _MULTI_SPACE_RE.sub(" ", s).strip()


def _create_sudachi():
    from sudachipy import Dictionary, Tokenizer

    d = Dictionary(dict="core")
    tok = d.tokenizer() if hasattr(d, "tokenizer") else d.create()
    return tok, Tokenizer.SplitMode.C


def _morpheme_reading(m) -> str:
    try:
        r = m.reading_form()
    except Exception:
        return ""
    if not r:
        return ""
    return normalize_reading(r)


def extract_wordnet_semantic_resources(
    wn_db_path: Path,
    sudachi_tok: Any,
    split_mode: Any,
    leak_filter: LeakFilter,
) -> tuple[list[str], dict[str, list[tuple[str, str]]], dict[str, set[str]]]:
    """Extract Japanese definitions, examples, synonym/hypernym prose, and homophone groups from WordNet.

    Returns:
      - ``stage1_5_texts``: Clean Japanese prose sentences teaching lexical meaning & sense contrast.
      - ``homophone_groups``: ``reading -> [(surface, definition), ...]`` with >=2 distinct surfaces.
      - ``surface_to_synsets``: ``surface -> set[synset_id]`` for cross-sense hard negative detection.
    """
    if not wn_db_path.is_file():
        raise FileNotFoundError(f"WordNet DB not found: {wn_db_path}")

    conn = sqlite3.connect(str(wn_db_path))
    cur = conn.cursor()

    synset_defs: dict[str, str] = {}
    for synset, df in cur.execute("SELECT synset, def FROM synset_def WHERE lang='jpn'"):
        if df and df.strip():
            synset_defs[synset] = _clean_text(df)

    synset_examples: dict[str, list[str]] = defaultdict(list)
    for synset, ex in cur.execute("SELECT synset, def FROM synset_ex WHERE lang='jpn'"):
        if ex and ex.strip():
            synset_examples[synset].append(_clean_text(ex))

    synset_lemmas: dict[str, list[str]] = defaultdict(list)
    surface_to_synsets: dict[str, set[str]] = defaultdict(set)
    for synset, lemma in cur.execute(
        "SELECT s.synset, w.lemma FROM sense s JOIN word w ON s.wordid=w.wordid WHERE w.lang='jpn'"
    ):
        if not lemma:
            continue
        surf = lemma.strip()
        if not (1 <= len(surf) <= 12) or _BAD_SURFACE_RE.search(surf):
            continue
        if surf not in synset_lemmas[synset]:
            synset_lemmas[synset].append(surf)
        surface_to_synsets[surf].add(synset)

    hypernyms: dict[str, list[str]] = defaultdict(list)
    for s1, s2 in cur.execute("SELECT synset1, synset2 FROM synlink WHERE link='hype'"):
        hypernyms[s1].append(s2)
    conn.close()

    texts: list[str] = []
    # Map reading -> list of (surface, first_definition)
    reading_to_entries: dict[str, dict[str, str]] = defaultdict(dict)

    for synset, lemmas in synset_lemmas.items():
        defn = synset_defs.get(synset, "")
        exs = synset_examples.get(synset, [])
        hype_words: list[str] = []
        for h_syn in hypernyms.get(synset, [])[:2]:
            for hw in synset_lemmas.get(h_syn, [])[:2]:
                if hw not in hype_words and hw not in lemmas:
                    hype_words.append(hw)

        for lemma in lemmas[:4]:
            # 1. Definition + example prose
            if defn:
                if exs:
                    sent = f"「{lemma}」とは、{defn}。例：{exs[0]}。"
                else:
                    sent = f"「{lemma}」とは、{defn}。"
                if not leak_filter.is_leaked(sent):
                    texts.append(sent)

            # 2. Synonym / hypernym relational prose
            syns = [w for w in lemmas if w != lemma][:3]
            if syns and hype_words:
                rel = f"「{lemma}」は「{'」「'.join(syns)}」と近い意味で、「{hype_words[0]}」の一種である。"
                if not leak_filter.is_leaked(rel):
                    texts.append(rel)
            elif syns:
                rel = f"「{lemma}」は「{'」「'.join(syns)}」と同じ意味で使われる。"
                if not leak_filter.is_leaked(rel):
                    texts.append(rel)

            # 3. Index reading for homophone sense groups (1..10 chars, includes 1-kanji homophones)
            if defn and _KANJI_RE.search(lemma) and 1 <= len(lemma) <= 10:
                morphs = list(sudachi_tok.tokenize(lemma, split_mode))
                reading = "".join(_morpheme_reading(m) for m in morphs)
                if is_valid_hiragana_reading(reading) and 1 <= len(reading) <= 10:
                    if lemma not in reading_to_entries[reading]:
                        reading_to_entries[reading][lemma] = defn

    homophone_groups: dict[str, list[tuple[str, str]]] = {}
    for reading, surf_map in reading_to_entries.items():
        if len(surf_map) < 2:
            continue
        # Ensure at least two surfaces do not share any synset (true distinct senses)
        items = list(surf_map.items())
        distinct_pair = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if surface_to_synsets[items[i][0]].isdisjoint(surface_to_synsets[items[j][0]]):
                    distinct_pair = True
                    break
            if distinct_pair:
                break
        if not distinct_pair:
            continue
        homophone_groups[reading] = items
        # Direct homophone sense-contrast sentence for Stage 1.5
        for i in range(min(len(items), 4)):
            for j in range(i + 1, min(len(items), 4)):
                s_a, d_a = items[i]
                s_b, d_b = items[j]
                if not surface_to_synsets[s_a].isdisjoint(surface_to_synsets[s_b]):
                    continue
                contrast = f"「{s_a}」は{d_a}。「{s_b}」は{d_b}。"
                if not leak_filter.is_leaked(contrast):
                    texts.append(contrast)

    LOGGER.info(
        "[wordnet] Extracted %d semantic prose sentences and %d multi-sense homophone readings",
        len(texts),
        len(homophone_groups),
    )
    return texts, homophone_groups, dict(surface_to_synsets)


def stream_wikipedia_lead_definitions(
    max_articles: int,
    leak_filter: LeakFilter,
    *,
    seed: int = 606,
) -> list[str]:
    """Stream lead definition sentences from Japanese Wikipedia (wikimedia/wikipedia 20231101.ja)."""
    if max_articles <= 0:
        return []
    from datasets import load_dataset

    LOGGER.info("[wikipedia] Streaming up to %d Japanese Wikipedia lead definitions...", max_articles)
    ds = load_dataset("wikimedia/wikipedia", "20231101.ja", split="train", streaming=True)
    out: list[str] = []
    seen_titles: set[str] = set()
    for row in ds:
        title = str(row.get("title") or "").strip()
        text = str(row.get("text") or "").strip()
        if not title or not text or title in seen_titles:
            continue
        if ":" in title or "一覧" in title or "曖昧さ回避" in title:
            continue
        # Take first paragraph, strip phonetic parentheses, keep first 1-2 sentences
        first_para = text.split("\n", 1)[0].strip()
        first_para = _clean_text(_WIKI_PAREN_RE.sub("", first_para))
        sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(first_para) if s.strip()]
        if not sents:
            continue
        lead = sents[0]
        if len(sents) >= 2 and len(lead) + len(sents[1]) <= 180:
            lead = f"{lead}{sents[1]}"
        if not (20 <= len(lead) <= 200):
            continue
        if not _KANJI_RE.search(lead):
            continue
        if leak_filter.is_leaked(lead):
            continue
        seen_titles.add(title)
        out.append(lead)
        if len(out) >= max_articles:
            break
    LOGGER.info("[wikipedia] Collected %d clean lead definitions", len(out))
    return out


def _batch_convert_readings_k16(
    readings: Sequence[str],
    *,
    kotlin_batch_script: Path = DEFAULT_KOTLIN_BATCH_SCRIPT,
    category: str = "system",
    threads: int = 6,
) -> dict[str, tuple[list[str], list[float]]]:
    """Run Sumire-compatible KotlinBatchConverter (--top-k 16 --with-scores) on unique readings."""
    uniq = sorted({r.strip() for r in readings if r and r.strip()})
    if not uniq:
        return {}
    LOGGER.info("[kotlin-k16] Converting %d unique readings (top_k=16, category=%s)...", len(uniq), category)
    with tempfile.TemporaryDirectory(prefix="nazuna_k16_") as tmp:
        tmp_dir = Path(tmp)
        in_file = tmp_dir / "readings.txt"
        out_file = tmp_dir / "nbest_k16.jsonl"
        in_file.write_text("\n".join(uniq) + "\n", encoding="utf-8")
        env = dict(**__import__("os").environ, KOTLIN_DICT_CATEGORY=category)
        cmd = [
            str(kotlin_batch_script),
            "--input",
            str(in_file),
            "--output",
            str(out_file),
            "--top-k",
            "16",
            "--with-scores",
            "--threads",
            str(threads),
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"KotlinBatchConverter failed (rc={res.returncode}):\n{res.stderr[-2000:]}"
            )
        cache: dict[str, tuple[list[str], list[float]]] = {}
        for line in out_file.read_text("utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            rd = str(rec.get("reading", "")).strip()
            raw_cands = rec.get("candidates") or []
            raw_costs = rec.get("costs") or []
            seen: set[str] = set()
            surfs: list[str] = []
            costs: list[float] = []
            for i, c in enumerate(raw_cands):
                s = str(c)
                if not s or s in seen:
                    continue
                seen.add(s)
                surfs.append(s)
                costs.append(float(raw_costs[i]) if i < len(raw_costs) else float(i * 1000))
            if rd and len(surfs) >= 2:
                cache[rd] = (surfs[:16], costs[:16])
    LOGGER.info("[kotlin-k16] Obtained K=16 pools for %d / %d readings", len(cache), len(uniq))
    return cache


def _sample_style_for_semantic_row(rng: random.Random) -> str:
    u = rng.random()
    if u < 0.55:
        return STYLE_NONE
    if u < 0.85:
        return STYLE_STANDARD
    if u < 0.925:
        return STYLE_KANA
    return STYLE_FORMAL


def _clip_context_for_mode(
    left: str,
    right: str,
    rng: random.Random,
    *,
    weights: tuple[float, float, float, float] = (0.40, 0.35, 0.15, 0.10),
) -> tuple[str, str]:
    """Apply realistic IME context distribution: (left_only, bidir, right_only, zero_ctx)."""
    u = rng.random()
    w_left, w_bidir, w_right, _ = weights
    left_c = left[-64:] if left else ""
    right_c = right[:24] if right else ""
    if u < w_left:
        return left_c, ""
    if u < w_left + w_bidir:
        return left_c, right_c
    if u < w_left + w_bidir + w_right:
        return "", right_c
    return "", ""


def _write_parquet_shards(
    rows: Sequence[dict[str, Any]],
    out_dir: Path,
    *,
    prefix: str,
    shard_size: int,
) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta: list[dict[str, Any]] = []
    if not rows:
        return meta
    n_shards = max(1, math.ceil(len(rows) / shard_size))
    for i in range(n_shards):
        chunk = rows[i * shard_size : (i + 1) * shard_size]
        if not chunk:
            continue
        p = out_dir / f"{prefix}_{i:03d}.parquet"
        table = pa.Table.from_pylist(list(chunk))
        pq.write_table(table, p, compression="zstd")
        meta.append(
            {
                "file": str(p.relative_to(out_dir.parent)),
                "rows": len(chunk),
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
        )
    return meta


def build_semantic_k16_dataset(
    *,
    output_dir: Path,
    wn_db_path: Path = DEFAULT_WORDNET_DB,
    corpus_paths: Sequence[Path] = DEFAULT_CORPUS_FILES,
    sumire_k16_path: Path = DEFAULT_SUMIRE_K16_FILE,
    kotlin_batch_script: Path = DEFAULT_KOTLIN_BATCH_SCRIPT,
    wiki_lead_count: int = 200_000,
    stage1_5_general_replay: int = 800_000,
    stage1_5_homophone_usage: int = 350_000,
    target_train_total: int = 500_000,
    max_corpus_lines_scan: int = 1_600_000,
    seed: int = 606,
    smoke: bool = False,
) -> dict[str, Any]:
    t0 = time.monotonic()
    rng = random.Random(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if smoke:
        wiki_lead_count = 0
        stage1_5_general_replay = 200
        stage1_5_homophone_usage = 200
        target_train_total = 400
        max_corpus_lines_scan = 4_000

    leak_filter, leak_counts = build_strict_official_leak_filter()
    sudachi_tok, split_mode = _create_sudachi()

    # ------------------------------------------------------------------
    # 1. WordNet semantic extraction + Wikipedia lead definitions
    # ------------------------------------------------------------------
    wn_texts, homophone_groups, surface_to_synsets = extract_wordnet_semantic_resources(
        wn_db_path, sudachi_tok, split_mode, leak_filter
    )
    if smoke:
        wn_texts = wn_texts[:500]
    wiki_leads = stream_wikipedia_lead_definitions(wiki_lead_count, leak_filter, seed=seed)

    # Target surfaces from WordNet homophone groups for high-signal corpus mining
    homophone_surfaces: set[str] = set()
    surface_to_reading_wn: dict[str, str] = {}
    for rd, entries in homophone_groups.items():
        for surf, _ in entries:
            homophone_surfaces.add(surf)
            surface_to_reading_wn[surf] = rd

    # ------------------------------------------------------------------
    # 2. Scan local Japanese prose corpora (950MB) for:
    #    - Stage 1.5 general replay + Zipf-balanced homophone usage
    #    - Raw span candidates for Part B pillars (homophone, sense contrast,
    #      hiragana guard, omission/flick, style/bait)
    # ------------------------------------------------------------------
    general_sents: list[str] = []
    homophone_usage_sents: list[str] = []
    surface_sent_counts: Counter[str] = Counter()
    max_sents_per_homophone_surface = 30 if not smoke else 3

    # Span records before K=16 batch conversion: (left, right, reading, gold, bucket)
    raw_spans_homophone: list[tuple[str, str, str, str, str]] = []
    raw_spans_sense: list[tuple[str, str, str, str, str]] = []
    raw_spans_hiragana: list[tuple[str, str, str, str, str]] = []
    raw_spans_omission_src: list[tuple[str, str, str, str, str]] = []
    raw_spans_style_src: list[tuple[str, str, str, str, str]] = []

    scale = target_train_total / 500_000.0
    cap_homophone = int(260_000 * scale) + 400
    cap_sense = int(220_000 * scale) + 400
    cap_hiragana = int(140_000 * scale) + 400
    cap_omission = int(120_000 * scale) + 400
    cap_style = int(120_000 * scale) + 400

    # Seed sense_contrast with WordNet Japanese example sentences first
    conn = sqlite3.connect(str(wn_db_path))
    for lemma, ex in conn.execute(
        "SELECT w.lemma, e.def FROM sense s JOIN word w ON s.wordid=w.wordid "
        "JOIN synset_ex e ON s.synset=e.synset WHERE w.lang='jpn' AND e.lang='jpn'"
    ):
        if len(raw_spans_sense) >= cap_sense // 4:
            break
        if not lemma or not ex or lemma not in homophone_surfaces:
            continue
        ex_clean = _clean_text(ex)
        pos = ex_clean.find(lemma)
        if pos < 0 or leak_filter.is_leaked(ex_clean):
            continue
        rd = surface_to_reading_wn.get(lemma, "")
        if not rd:
            continue
        raw_spans_sense.append((ex_clean[:pos], ex_clean[pos + len(lemma) :], rd, lemma, "wn_example"))
    conn.close()

    # Mine corpus sentences (including wiki leads for richer definitional contexts)
    def _iter_corpus_lines() -> Iterable[str]:
        for s in wiki_leads:
            yield s
        scanned = 0
        for cp in corpus_paths:
            if not cp.is_file():
                continue
            with cp.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if scanned >= max_corpus_lines_scan:
                        return
                    s = line.strip()
                    if not (16 <= len(s) <= 220):
                        continue
                    scanned += 1
                    yield s

    per_reading_sense_cap = 120 if not smoke else 4
    per_reading_homo_cap = 60 if not smoke else 4
    per_reading_hira_cap = 80 if not smoke else 4
    sense_rd_counts: Counter[str] = Counter()
    homo_rd_counts: Counter[str] = Counter()
    hira_rd_counts: Counter[str] = Counter()
    skipped_leak_corpus = 0

    for idx_line, sent in enumerate(_iter_corpus_lines()):
        if leak_filter.is_leaked(sent):
            skipped_leak_corpus += 1
            continue

        # Reservoir / bounded collection for Stage 1.5 general replay
        if len(general_sents) < stage1_5_general_replay:
            general_sents.append(sent)

        # Only run Sudachi when we still need spans or homophone usage
        need_more_spans = (
            len(raw_spans_homophone) < cap_homophone
            or len(raw_spans_sense) < cap_sense
            or len(raw_spans_hiragana) < cap_hiragana
            or len(raw_spans_omission_src) < cap_omission
            or len(raw_spans_style_src) < cap_style
            or len(homophone_usage_sents) < stage1_5_homophone_usage
        )
        if not need_more_spans:
            if len(general_sents) >= stage1_5_general_replay:
                break
            continue

        morphs = list(sudachi_tok.tokenize(sent, split_mode))
        if len(morphs) < 3:
            continue

        # Build char offsets
        spans_info: list[tuple[int, int, str, str, str]] = []
        cursor = 0
        for m in morphs:
            surf = m.surface()
            pos = sent.find(surf, cursor)
            if pos < 0:
                pos = cursor
            end = pos + len(surf)
            cursor = end
            rd = _morpheme_reading(m)
            pos_tag = m.part_of_speech()[0] if m.part_of_speech() else ""
            spans_info.append((pos, end, surf, rd, pos_tag))

        sent_added_usage = False
        for m_i, (st, en, surf, rd, pos_tag) in enumerate(spans_info):
            if not rd or not is_valid_hiragana_reading(rd) or _BAD_SURFACE_RE.search(surf):
                continue
            left = sent[:st]
            right = sent[en:]

            # WordNet homophone sense-contrast mining (Zipf capped per surface & reading)
            if surf in homophone_surfaces:
                if (
                    not sent_added_usage
                    and len(homophone_usage_sents) < stage1_5_homophone_usage
                    and surface_sent_counts[surf] < max_sents_per_homophone_surface
                ):
                    homophone_usage_sents.append(sent)
                    surface_sent_counts[surf] += 1
                    sent_added_usage = True
                if len(raw_spans_sense) < cap_sense and sense_rd_counts[rd] < per_reading_sense_cap:
                    raw_spans_sense.append((left, right, rd, surf, "sense_word"))
                    sense_rd_counts[rd] += 1
                    continue

            # Hiragana / Katakana clean retention (Anti-Harm against over-kanjification!)
            if (
                len(raw_spans_hiragana) < cap_hiragana
                and 2 <= len(surf) <= 8
                and (_PURE_HIRAGANA_RE.match(surf) or _PURE_KATAKANA_RE.match(surf))
                and pos_tag in ("名詞", "動詞", "形容詞", "副詞", "接続詞", "感動詞", "連体詞")
                and hira_rd_counts[rd] < per_reading_hira_cap
            ):
                raw_spans_hiragana.append((left, right, rd, surf, "kana_guard"))
                hira_rd_counts[rd] += 1
                continue

            # Multi-morpheme bunsetsu / compound (2-3 morphemes) for homophone, omission, style
            if m_i + 1 < len(spans_info) and pos_tag in ("名詞", "動詞", "形容詞", "副詞"):
                span_len = 2 if (idx_line + m_i) % 2 == 0 else min(3, len(spans_info) - m_i)
                sub = spans_info[m_i : m_i + span_len]
                c_surf = "".join(x[2] for x in sub)
                c_rd = "".join(x[3] for x in sub)
                c_left = sent[: sub[0][0]]
                c_right = sent[sub[-1][1] :]
                if (
                    3 <= len(c_rd) <= 14
                    and is_valid_hiragana_reading(c_rd)
                    and not _BAD_SURFACE_RE.search(c_surf)
                    and _KANJI_RE.search(c_surf)
                ):
                    if len(raw_spans_homophone) < cap_homophone and homo_rd_counts[c_rd] < per_reading_homo_cap:
                        raw_spans_homophone.append((c_left, c_right, c_rd, c_surf, "homophone_clause"))
                        homo_rd_counts[c_rd] += 1
                    elif len(raw_spans_omission_src) < cap_omission:
                        raw_spans_omission_src.append((c_left, c_right, c_rd, c_surf, "omission_src"))
                    elif len(raw_spans_style_src) < cap_style:
                        raw_spans_style_src.append((c_left, c_right, c_rd, c_surf, "style_src"))

    LOGGER.info(
        "[mine] general=%d, usage=%d, spans: homo=%d, sense=%d, hira=%d, omis=%d, style=%d (leaks_skipped=%d)",
        len(general_sents),
        len(homophone_usage_sents),
        len(raw_spans_homophone),
        len(raw_spans_sense),
        len(raw_spans_hiragana),
        len(raw_spans_omission_src),
        len(raw_spans_style_src),
        skipped_leak_corpus,
    )

    # ------------------------------------------------------------------
    # 3. Write Part A (Stage 1.5 semantic pretraining Parquet shards)
    # ------------------------------------------------------------------
    stage1_5_all = []
    seen_s15: set[str] = set()
    for src_tag, pool in (
        ("wordnet_semantic", wn_texts),
        ("wiki_lead_def", wiki_leads),
        ("homophone_usage", homophone_usage_sents),
        ("general_replay", general_sents),
    ):
        for t in pool:
            if t not in seen_s15 and not leak_filter.is_leaked(t):
                seen_s15.add(t)
                stage1_5_all.append({"text": t, "source": src_tag})
    rng.shuffle(stage1_5_all)
    s15_shard_size = 100_000 if not smoke else 100
    s15_meta = _write_parquet_shards(
        stage1_5_all, output_dir / "stage1_5_semantic", prefix="shard", shard_size=s15_shard_size
    )
    LOGGER.info("[stage1_5] Wrote %d rows across %d Parquet shards", len(stage1_5_all), len(s15_meta))

    # ------------------------------------------------------------------
    # 4. Collect all unique readings (including omission & flick noisy variants)
    #    and run ONE batch K=16 Sumire conversion via KotlinBatchConverter
    # ------------------------------------------------------------------
    all_readings_needed: set[str] = set()
    for pool in (
        raw_spans_homophone,
        raw_spans_sense,
        raw_spans_hiragana,
        raw_spans_omission_src,
        raw_spans_style_src,
    ):
        for _, _, rd, _, _ in pool:
            all_readings_needed.add(rd)

    # Pre-generate omission / flick readings so they are converted in the same single batch!
    omission_jobs: list[tuple[str, str, str, str, str, int, bool]] = []
    for left, right, rd, gold, _ in raw_spans_omission_src:
        stripped, n_om = strip_kana_modifiers(rd)
        if n_om >= 1 and stripped != rd:
            all_readings_needed.add(stripped)
            omission_jobs.append((left, right, stripped, rd, gold, n_om, True))
        # Also prepare 1-edit flick typo variant
        typo = generate_flick_typo_reading(rd, rng, num_edits=1)
        if typo is not None and typo[0] != rd:
            t_rd, n_ed = typo
            all_readings_needed.add(t_rd)
            omission_jobs.append((left, right, t_rd, rd, gold, n_ed, False))

    k16_cache = _batch_convert_readings_k16(
        sorted(all_readings_needed),
        kotlin_batch_script=kotlin_batch_script,
        category="system",
        threads=6,
    )

    # ------------------------------------------------------------------
    # 5. Assemble Part B (6 Pillars, all K=16) with strict Train / Val reading split
    # ------------------------------------------------------------------
    train_by_pillar: dict[str, list[dict[str, Any]]] = defaultdict(list)
    val_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def _make_record(
        *,
        left: str,
        right: str,
        reading: str,
        candidates: list[str],
        costs: list[float],
        label: int,
        style: str,
        pillar: str,
        is_noisy: bool = False,
        style_alt_indices: list[int] | None = None,
    ) -> dict[str, Any]:
        return {
            "left": left,
            "right": right,
            "reading": reading,
            "candidates": candidates[:16],
            "viterbi_costs": [float(c) for c in costs[:16]],
            "label": int(label),
            "style": style,
            "pillar": pillar,
            "is_noisy": bool(is_noisy),
            "style_alt_indices": list(style_alt_indices or []),
        }

    # Pillar 1: homophone_zipf_k16
    t_p1 = int(140_000 * scale)
    for left, right, rd, gold, _ in raw_spans_homophone:
        hit = k16_cache.get(rd)
        if not hit:
            continue
        cands, costs = hit
        if gold not in cands or len(cands) < 2:
            continue
        lbl = cands.index(gold)
        lc, rc = _clip_context_for_mode(left, right, rng, weights=(0.40, 0.35, 0.15, 0.10))
        rec = _make_record(
            left=lc,
            right=rc,
            reading=rd,
            candidates=cands,
            costs=costs,
            label=lbl,
            style=_sample_style_for_semantic_row(rng),
            pillar="homophone_zipf_k16",
        )
        if _is_val_reading(rd):
            if not lc and not rc and 4 <= len(rd) <= 7:
                val_buckets["val_zero_ctx_short_k16"].append(rec)
            else:
                val_buckets["val_general_k16"].append(rec)
        elif len(train_by_pillar["homophone_zipf_k16"]) < t_p1:
            train_by_pillar["homophone_zipf_k16"].append(rec)

    # Pillar 2: sense_contrast_k16 (WordNet homophone sense competition inside K=16)
    t_p2 = int(100_000 * scale)
    for left, right, rd, gold, _ in raw_spans_sense:
        hit = k16_cache.get(rd)
        if not hit:
            continue
        cands, costs = hit
        if gold not in cands or len(cands) < 2:
            continue
        # Confirm at least one distinct-sense WordNet competitor exists in the K=16 pool
        gold_syns = surface_to_synsets.get(gold, set())
        has_distinct_comp = any(
            c != gold and c in surface_to_synsets and surface_to_synsets[c].isdisjoint(gold_syns)
            for c in cands
        )
        if not has_distinct_comp:
            continue
        lbl = cands.index(gold)
        lc, rc = _clip_context_for_mode(left, right, rng, weights=(0.35, 0.35, 0.15, 0.15))
        rec = _make_record(
            left=lc,
            right=rc,
            reading=rd,
            candidates=cands,
            costs=costs,
            label=lbl,
            style=_sample_style_for_semantic_row(rng),
            pillar="sense_contrast_k16",
        )
        if _is_val_reading(rd):
            val_buckets["val_homophone_sense_k16"].append(rec)
        elif len(train_by_pillar["sense_contrast_k16"]) < t_p2:
            train_by_pillar["sense_contrast_k16"].append(rec)

    # Pillar 3: sumire_k16_replay (existing verified Sumire K=16 mined dataset, leak-checked!)
    t_p3 = int(100_000 * scale)
    if sumire_k16_path.is_file():
        with sumire_k16_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if len(train_by_pillar["sumire_k16_replay"]) >= t_p3 and len(val_buckets["val_zero_ctx_short_k16"]) >= 2500:
                    break
                if not line.strip():
                    continue
                r = json.loads(line)
                cands = [str(c) for c in (r.get("candidates") or []) if c][:16]
                costs = [float(x) for x in (r.get("viterbi_costs") or [])][: len(cands)]
                lbl = int(r.get("label", -1))
                rd = str(r.get("reading", "")).strip()
                lc = str(r.get("left", ""))[-64:]
                rc = str(r.get("right", ""))[:24]
                if not rd or len(cands) < 2 or len(costs) != len(cands) or not (0 <= lbl < len(cands)):
                    continue
                gold = cands[lbl]
                if leak_filter.is_leaked(f"{lc}{gold}{rc}"):
                    continue
                rec = _make_record(
                    left=lc,
                    right=rc,
                    reading=rd,
                    candidates=cands,
                    costs=costs,
                    label=lbl,
                    style=_sample_style_for_semantic_row(rng),
                    pillar="sumire_k16_replay",
                )
                if _is_val_reading(rd):
                    if not lc and not rc and 4 <= len(rd) <= 7:
                        val_buckets["val_zero_ctx_short_k16"].append(rec)
                    else:
                        val_buckets["val_general_k16"].append(rec)
                elif len(train_by_pillar["sumire_k16_replay"]) < t_p3:
                    train_by_pillar["sumire_k16_replay"].append(rec)

    # Pillar 4: hiragana_guard_k16 (directly fixes Pure LM -11.4pt over-kanjification harm!)
    t_p4 = int(65_000 * scale)
    for left, right, rd, gold, _ in raw_spans_hiragana:
        hit = k16_cache.get(rd)
        if not hit:
            continue
        cands, costs = hit
        if gold not in cands or len(cands) < 2:
            continue
        # Only keep rows where at least one kanji/alternative competitor threatens the kana gold
        if not any(_KANJI_RE.search(c) for c in cands if c != gold):
            continue
        lbl = cands.index(gold)
        lc, rc = _clip_context_for_mode(left, right, rng, weights=(0.45, 0.30, 0.10, 0.15))
        # Use [表記:標準] or untagged so model learns kana retention in standard IME mode
        st = STYLE_STANDARD if rng.random() < 0.65 else STYLE_NONE
        rec = _make_record(
            left=lc,
            right=rc,
            reading=rd,
            candidates=cands,
            costs=costs,
            label=lbl,
            style=st,
            pillar="hiragana_guard_k16",
        )
        if _is_val_reading(rd):
            val_buckets["val_hiragana_guard_k16"].append(rec)
        elif len(train_by_pillar["hiragana_guard_k16"]) < t_p4:
            train_by_pillar["hiragana_guard_k16"].append(rec)

    # Pillar 5: omission_flick_k16 (55% noisy rescue + 45% clean anti-hijack guard, K=16)
    t_p5 = int(50_000 * scale)
    for left, right, noisy_rd, clean_rd, gold, n_edits, is_omission in omission_jobs:
        clean_hit = k16_cache.get(clean_rd)
        noisy_hit = k16_cache.get(noisy_rd)
        if not clean_hit or not noisy_hit:
            continue
        c_cands, c_costs = clean_hit
        n_cands, n_costs = noisy_hit
        if gold not in c_cands:
            continue
        gold_cost = c_costs[c_cands.index(gold)]
        penalty = (
            DEFAULT_OMISSION_PENALTY * n_edits
            if is_omission
            else rng.uniform(*DEFAULT_FLICK_TYPO_PENALTY_RANGE) * n_edits
        )
        # 55% noisy rescue: input is noisy_rd, gold enters with realistic omission/flick penalty
        if rng.random() < 0.55:
            merged: dict[str, float] = {}
            for s, co in zip(n_cands, n_costs, strict=True):
                merged[s] = min(merged.get(s, float("inf")), co)
            merged[gold] = min(merged.get(gold, float("inf")), gold_cost + penalty)
            ranked = sorted(merged.items(), key=lambda kv: kv[1])[:16]
            surfs = [k for k, _ in ranked]
            costs = [v for _, v in ranked]
            if gold not in surfs or len(surfs) < 2:
                continue
            lc, rc = _clip_context_for_mode(left, right, rng, weights=(0.45, 0.35, 0.20, 0.0))
            rec = _make_record(
                left=lc,
                right=rc,
                reading=noisy_rd,
                candidates=surfs,
                costs=costs,
                label=surfs.index(gold),
                style=_sample_style_for_semantic_row(rng),
                pillar="omission_flick_rescue_k16",
                is_noisy=True,
            )
            key_rd = clean_rd
        else:
            # 45% clean anti-hijack guard: input is clean_rd, noisy competitors enter with penalty
            merged = {}
            for s, co in zip(c_cands, c_costs, strict=True):
                merged[s] = min(merged.get(s, float("inf")), co)
            for s, co in zip(n_cands[:4], n_costs[:4], strict=True):
                if s not in merged:
                    merged[s] = co + penalty
            ranked = sorted(merged.items(), key=lambda kv: kv[1])[:16]
            surfs = [k for k, _ in ranked]
            costs = [v for _, v in ranked]
            if gold not in surfs or len(surfs) < 2:
                continue
            lc, rc = _clip_context_for_mode(left, right, rng, weights=(0.40, 0.25, 0.15, 0.20))
            rec = _make_record(
                left=lc,
                right=rc,
                reading=clean_rd,
                candidates=surfs,
                costs=costs,
                label=surfs.index(gold),
                style=_sample_style_for_semantic_row(rng),
                pillar="omission_flick_guard_k16",
                is_noisy=False,
            )
            key_rd = clean_rd

        if _is_val_reading(key_rd):
            val_buckets["val_omission_flick_k16"].append(rec)
        elif (
            len(train_by_pillar["omission_flick_rescue_k16"])
            + len(train_by_pillar["omission_flick_guard_k16"])
            < t_p5
        ):
            train_by_pillar[rec["pillar"]].append(rec)

    # Pillar 6: style_and_bait_k16 (orthography style + reinforced Style-Bait)
    t_p6_style = int(20_000 * scale)
    t_p6_bait = int(25_000 * scale)
    for left, right, rd, gold, _ in raw_spans_style_src + raw_spans_homophone[: cap_style]:
        hit = k16_cache.get(rd)
        if not hit:
            continue
        cands, costs = hit
        if gold not in cands or len(cands) < 2:
            continue
        gold_idx = cands.index(gold)
        lc, rc = _clip_context_for_mode(left, right, rng, weights=(0.40, 0.35, 0.15, 0.10))

        # 6a. Canonical orthography group
        grp = find_canonical_orthography_group(lc, rc, cands, gold_idx)
        if grp is not None:
            for st_prefix, target_idx in grp.style_to_cand_idx.items():
                alts = sorted(i for i in grp.all_variant_indices if i != target_idx)
                rec = _make_record(
                    left=lc,
                    right=rc,
                    reading=rd,
                    candidates=cands,
                    costs=costs,
                    label=target_idx,
                    style=st_prefix,
                    pillar="style_orthography_k16",
                    style_alt_indices=alts,
                )
                if _is_val_reading(rd):
                    val_buckets["val_style_and_bait"].append(rec)
                elif len(train_by_pillar["style_orthography_k16"]) < t_p6_style:
                    train_by_pillar["style_orthography_k16"].append(rec)

        # 6b. Style-Bait trap (semantics MUST beat style prefix!)
        bait_styles = find_style_bait_styles(lc, rc, cands, gold_idx)
        for bs in bait_styles:
            rec = _make_record(
                left=lc,
                right=rc,
                reading=rd,
                candidates=cands,
                costs=costs,
                label=gold_idx,
                style=bs,
                pillar="style_bait_k16",
            )
            if _is_val_reading(rd):
                val_buckets["val_style_and_bait"].append(rec)
            elif len(train_by_pillar["style_bait_k16"]) < t_p6_bait:
                train_by_pillar["style_bait_k16"].append(rec)

    # Combine & shuffle train rows
    train_rows: list[dict[str, Any]] = []
    pillar_counts: dict[str, int] = {}
    for pname, rows in sorted(train_by_pillar.items()):
        pillar_counts[pname] = len(rows)
        train_rows.extend(rows)
    rng.shuffle(train_rows)

    # Cap each held-out validation slice cleanly
    val_caps = {
        "val_general_k16": 3000 if not smoke else 30,
        "val_homophone_sense_k16": 3000 if not smoke else 30,
        "val_zero_ctx_short_k16": 2000 if not smoke else 20,
        "val_hiragana_guard_k16": 2000 if not smoke else 20,
        "val_omission_flick_k16": 1000 if not smoke else 15,
        "val_style_and_bait": 1000 if not smoke else 15,
    }
    val_dir = output_dir / "stage2_k16_val"
    val_dir.mkdir(parents=True, exist_ok=True)
    val_meta: dict[str, Any] = {}
    val_readings: set[str] = set()
    for vname, cap in val_caps.items():
        vrows = val_buckets.get(vname, [])
        rng.shuffle(vrows)
        vrows = vrows[:cap]
        for r in vrows:
            val_readings.add(r["reading"])
        if vrows:
            p = val_dir / f"{vname}.parquet"
            pq.write_table(pa.Table.from_pylist(vrows), p, compression="zstd")
            val_meta[vname] = {
                "file": str(p.relative_to(output_dir)),
                "rows": len(vrows),
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }

    # Final hard assertion: zero reading overlap between train and val (except noisy omission input readings)
    train_clean_readings = {
        r["reading"] for r in train_rows if not r["is_noisy"]
    }
    val_clean_readings = {
        r["reading"]
        for vname in val_caps
        for r in val_buckets.get(vname, [])[: val_caps[vname]]
        if not r["is_noisy"]
    }
    overlap = train_clean_readings & val_clean_readings
    if overlap:
        raise RuntimeError(f"Train/Val clean reading overlap detected: {len(overlap)} readings!")

    s2_shard_size = 25_000 if not smoke else 200
    s2_meta = _write_parquet_shards(
        train_rows, output_dir / "stage2_k16_raw", prefix="shard", shard_size=s2_shard_size
    )

    manifest = {
        "seed": seed,
        "smoke": smoke,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "leak_audit": {**leak_counts, "skipped_corpus_lines": skipped_leak_corpus},
        "wordnet_homophone_groups": len(homophone_groups),
        "stage1_5_semantic": {
            "total_rows": len(stage1_5_all),
            "shards": s15_meta,
        },
        "stage2_k16_raw": {
            "total_rows": len(train_rows),
            "pillar_counts": pillar_counts,
            "shards": s2_meta,
        },
        "stage2_k16_val": val_meta,
        "train_val_clean_reading_overlap": len(overlap),
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    LOGGER.info(
        "[done] stage1_5=%d rows | stage2_raw=%d rows (%d shards) | val=%d rows | elapsed=%.1fs",
        len(stage1_5_all),
        len(train_rows),
        len(s2_meta),
        sum(m["rows"] for m in val_meta.values()),
        manifest["elapsed_s"],
    )
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build Nazuna Semantic-K16 Parquet dataset.")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--wordnet-db", type=Path, default=DEFAULT_WORDNET_DB)
    ap.add_argument("--wiki-leads", type=int, default=200_000)
    ap.add_argument("--target-train", type=int, default=500_000)
    ap.add_argument("--max-corpus-lines", type=int, default=3_500_000)
    ap.add_argument("--seed", type=int, default=606)
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    build_semantic_k16_dataset(
        output_dir=args.output_dir,
        wn_db_path=args.wordnet_db,
        wiki_lead_count=args.wiki_leads,
        target_train_total=args.target_train,
        max_corpus_lines_scan=args.max_corpus_lines,
        seed=args.seed,
        smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
