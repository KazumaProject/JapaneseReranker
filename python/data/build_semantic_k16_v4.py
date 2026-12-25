"""Nazuna Semantic-K16 v4.1 Streaming 100% OSS Dataset Builder (2,000 CU Production Scale).

Implements all Round #3 (V4-C1, V4-C2) scale-safety guarantees for a 24 GB RAM / 38 GiB Disk host:
  - **FastAhoLeakFilter**: Rust ``ahocorasick_rs`` stride-8 8-char trigger + exact >=15-char
    expansion (mathematically 100% identical to ``LeakFilter``, <100 MB RAM, ~15s per 10 GB).
  - **Pass 0 (``--pass val``)**: Builds exact Dev Selection Val (14,000 rows) + Untouched Holdout
    Val (7,000 rows) from document-hash isolated pools, freezing ``pass0_leak_guard.json``
    (all 21,000 selected Val full source sentences + all Val clean & noisy readings + warm-up prior).
  - **Pass 1 (``--pass stage1_5``)**: Streams Wikipedia (15 shards, 1-by-1 download+unlink) +
    FineWeb2-HQ (up to 35 shards, 1-by-1 download+unlink) + Wiktionary + WordNet + Local OSS into
    coherent multi-sentence chunks (target 35,000,000 chunks ~= 4.0 Billion tokens, 6.7% style-verified),
    simultaneously batch-tokenizing into pre-tokenized ``uint16`` Parquet shards for BOTH XSmall (16k)
    and Small (32k) (V4-C2) with 64-bit hash dedup (<6 GB RAM). When ``--hf-upload-repo`` is set,
    batch-uploads every 10 shards in 1 commit and deletes local copies >= shard_002 (<8 GiB disk).
  - **Pass 2 (``--pass stage2``)**: Streams train-split sentences through 6-core multiprocess Sudachi
    mining + native C++ Sumire K=16 conversion (1,283 unique readings/s) to build 4,000,000 unique
    K=16 rows across all 7 pillars (Tier-1: 2.0M 14B+13B, Tier-2: 1.75M 7B+3.7B, Tier-3: 0.25M style)
    into 160 shuffled 25,000-row Parquet shards, batch-uploading every 16 shards to HF.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import json
import logging
import os
import random
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from python.data.build_semantic_k16_vnext import (
    AUX_FUNC_HIRAGANA,
    DEFAULT_CORPUS_FILES,
    DEFAULT_JMDICT_GZ,
    DEFAULT_KOTLIN_BATCH_SCRIPT,
    DEFAULT_SUMIRE_K16_FILE,
    DEFAULT_WIKTIONARY_GZ,
    DEFAULT_WORDNET_DB,
    _BAD_SURFACE_RE,
    _FURIGANA_LEFT_END_RE,
    _FURIGANA_RIGHT_START_RE,
    _KANJI_RE,
    _KATAKANA_RE,
    _PURE_HIRAGANA_RE,
    _SENTENCE_SPLIT_RE,
    _SPAM_KEYWORDS_RE,
    _WIKI_BIO_OR_MEDIA_RE,
    _WIKI_PAREN_RE,
    _batch_convert_readings_k16,
    _choose_safe_non_b7_style,
    _clean_text,
    _clip_non_empty_context,
    _iter_local_oss_sentences,
    _morpheme_reading,
    _split_bucket,
    build_strict_official_leak_filter,
    extract_filtered_wordnet_semantic,
    extract_wiktionary_semantic,
    is_high_purity_ja_sentence,
    load_jmdict_lexicon,
)
import re as _re

_SPACE_LIST_CHUNK_RE = _re.compile(r"(?:\S+\s+){4,}")
_PUNCT_SPACE_RE = _re.compile(r"[。、！？!?…・「」『』（）()\[\]【】《》〈〉,:;.\-\s　]+")


def _has_min_ctx(lc: str, rc: str, min_chars: int = 3) -> bool:
    return len(_PUNCT_SPACE_RE.sub("", lc + rc)) >= min_chars
from python.data.converters.base import is_valid_hiragana_reading
from python.data.generate_fim import DEFAULT_MIN_LEAK_MATCH_CHARS
from python.data.generate_v6_generalization import (
    DEFAULT_FLICK_TYPO_PENALTY_RANGE,
    DEFAULT_OMISSION_PENALTY,
    generate_flick_typo_reading,
    strip_kana_modifiers,
)
from python.train.style import (
    STYLE_FORMAL,
    STYLE_KANA,
    STYLE_NONE,
    STYLE_STANDARD,
    canonicalize_text_for_style,
    find_canonical_orthography_group,
    find_style_bait_styles,
)

LOGGER = logging.getLogger("build_semantic_k16_v4")

# Worker-local state for Pass 1 parallel article cleaning
_P1_LEAK_FILTER: Any = None
_P1_MODERN_WORDS: set[str] = set()
_P1_HOMO_AC: Any = None


def _init_pass1_worker(
    leak_texts: list[str],
    modern_words_list: list[str],
    homo_surfaces_list: list[str],
) -> None:
    global _P1_LEAK_FILTER, _P1_MODERN_WORDS, _P1_HOMO_AC
    import ahocorasick_rs

    _P1_LEAK_FILTER = FastAhoLeakFilter(leak_texts)
    _P1_MODERN_WORDS = set(modern_words_list)
    _P1_HOMO_AC = ahocorasick_rs.AhoCorasick(homo_surfaces_list)


def _clean_wiki_batch_worker(
    items: list[tuple[str, str]],
) -> list[tuple[str, str, bool]]:
    """Clean & pack Wikipedia articles into (kind, chunk, has_homo) tuples in parallel."""
    out: list[tuple[str, str, bool]] = []
    for raw_title, raw_text in items:
        title = _clean_text(str(raw_title or ""))
        text = str(raw_text or "").strip()
        if not title or not text:
            continue
        if (
            ":" in title
            or "一覧" in title
            or "曖昧さ回避" in title
            or "の登場人物" in title
            or title.endswith(("駅", "小学校", "中学校", "高等学校", "インターチェンジ"))
        ):
            continue
        if _split_bucket(title) != "train":
            continue
        paras = [p.strip() for p in text.split("\n") if p.strip()]
        if not paras:
            continue
        first_para = paras[0]
        cleaned_lead = _clean_text(_WIKI_PAREN_RE.sub("", first_para))
        is_bio_or_media = bool(
            _WIKI_BIO_OR_MEDIA_RE.search(first_para) or _WIKI_BIO_OR_MEDIA_RE.search(cleaned_lead)
        )
        if not is_bio_or_media:
            sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned_lead) if s.strip()]
            if sents:
                lead = sents[0]
                if len(sents) >= 2 and len(lead) + len(sents[1]) <= 220:
                    lead = f"{lead}{sents[1]}"
                if not _WIKI_BIO_OR_MEDIA_RE.search(lead):
                    is_conceptual = (
                        title in _P1_MODERN_WORDS
                        or "とは、" in lead
                        or "の一種" in lead
                        or "を指す" in lead
                        or "のこと" in lead
                        or "である。" in lead
                    )
                    if (
                        is_conceptual
                        and is_high_purity_ja_sentence(lead, min_chars=20, max_chars=240)
                        and not _SPACE_LIST_CHUNK_RE.search(lead)
                        and not _P1_LEAK_FILTER.is_leaked(lead)
                    ):
                        out.append(("wiki_def", lead, bool(_P1_HOMO_AC.find_matches_as_indexes(lead))))
        doc_clean_sents: list[str] = []
        for para in paras[1:16]:
            if para.startswith(("==", "*", "#", "|")):
                continue
            for s in _SENTENCE_SPLIT_RE.split(_clean_text(para)):
                ss = s.strip()
                if is_high_purity_ja_sentence(ss, min_chars=18, max_chars=190) and not _P1_LEAK_FILTER.is_leaked(ss):
                    doc_clean_sents.append(ss)
        if doc_clean_sents:
            for ch in _pack_coherent_chunks(doc_clean_sents):
                if not _P1_LEAK_FILTER.is_leaked(ch):
                    out.append(("wiki_para", ch, bool(_P1_HOMO_AC.find_matches_as_indexes(ch))))
    return out


def _clean_fw2_batch_worker(
    texts: list[str],
) -> list[tuple[str, bool]]:
    """Clean & pack FineWeb2-HQ articles into (chunk, has_homo) tuples in parallel."""
    out: list[tuple[str, bool]] = []
    for raw_text in texts:
        text = str(raw_text or "")
        if len(text) < 40 or _split_bucket(text[:120]) != "train":
            continue
        doc_clean_sents: list[str] = []
        for para in text.split("\n"):
            para = para.strip()
            if len(para) < 18:
                continue
            for s in _SENTENCE_SPLIT_RE.split(_clean_text(para)):
                ss = s.strip()
                if is_high_purity_ja_sentence(ss, min_chars=16, max_chars=190) and not _P1_LEAK_FILTER.is_leaked(ss):
                    doc_clean_sents.append(ss)
        if doc_clean_sents:
            for ch in _pack_coherent_chunks(doc_clean_sents):
                if not _P1_LEAK_FILTER.is_leaked(ch):
                    out.append((ch, bool(_P1_HOMO_AC.find_matches_as_indexes(ch))))
    return out


def _prefetch_shard_download(repo_id: str, rel_path: str, tmp_dir: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo_id, filename=rel_path, repo_type="dataset", local_dir=tmp_dir))


# Worker-local Sudachi tokenizer state for ProcessPoolExecutor
_W_SUDACHI: Any = None
_W_SPLIT_MODE: Any = None
_W_HOMO_READINGS: dict[str, set[str]] = {}
_W_UK_HIRA: set[str] = set()


def _init_span_worker(
    homo_readings_items: list[tuple[str, list[str]]],
    uk_hira_list: list[str],
) -> None:
    global _W_SUDACHI, _W_SPLIT_MODE, _W_HOMO_READINGS, _W_UK_HIRA
    from sudachipy import Dictionary, SplitMode

    _W_SUDACHI = Dictionary().tokenizer()
    _W_SPLIT_MODE = SplitMode.C
    _W_HOMO_READINGS = {k: set(v) for k, v in homo_readings_items}
    _W_UK_HIRA = set(uk_hira_list)


def _mine_sentence_batch_worker(
    args: tuple[list[str], int, bool],
) -> tuple[dict[str, list[tuple[str, str, str, str]]], dict[str, dict[str, int]]]:
    """Mine Stage 2 candidate spans + standalone corpus priors from a batch of sentences."""
    sents, seed, collect_priors = args
    rng = random.Random(seed)
    out: dict[str, list[tuple[str, str, str, str]]] = {
        "b1_sense": [],
        "b2_zipf": [],
        "b3_zero": [],
        "b4_hira": [],
        "b5_prose": [],
        "b6_omis": [],
        "b7_bait": [],
        "b7_ortho": [],
    }
    priors: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for sent in sents:
        morphs = list(_W_SUDACHI.tokenize(sent, _W_SPLIT_MODE))
        if len(morphs) < 3:
            continue
        offsets: list[tuple[int, int, str, str, str]] = []
        pos = 0
        for m in morphs:
            surf = m.surface()
            end = pos + len(surf)
            rd = _morpheme_reading(m)
            pos0 = m.part_of_speech()[0]
            offsets.append((pos, end, surf, rd, pos0))
            pos = end

        # 1-morpheme spans
        for st, en, surf, rd, pos0 in offsets:
            if not surf or _BAD_SURFACE_RE.search(surf) or not is_valid_hiragana_reading(rd):
                continue
            left = sent[:st]
            right = sent[en:]

            if (
                4 <= len(rd) <= 7
                and len(surf) <= 10
                and rd not in _W_UK_HIRA
                and pos0 in ("名詞", "動詞", "形容詞", "形状詞", "副詞")
                and (_KANJI_RE.search(surf) or _KATAKANA_RE.search(surf))
            ):
                if collect_priors:
                    priors[rd][surf] += 1
                out["b3_zero"].append(("", "", rd, surf))

            if rd in _W_HOMO_READINGS and surf in _W_HOMO_READINGS[rd] and (left or right):
                out["b1_sense"].append((left, right, rd, surf))

            if (
                _PURE_HIRAGANA_RE.match(surf)
                and 2 <= len(surf) <= 8
                and surf in _W_UK_HIRA
                and not _FURIGANA_LEFT_END_RE.search(left)
                and not _FURIGANA_RIGHT_START_RE.search(right)
                and (left or right)
            ):
                out["b4_hira"].append((left, right, rd, surf))

            if (left or right) and 2 <= len(rd) <= 8:
                _, r_k = canonicalize_text_for_style(surf, left, right, STYLE_KANA)
                _, r_f = canonicalize_text_for_style(surf, left, right, STYLE_FORMAL)
                _, r_s = canonicalize_text_for_style(surf, left, right, STYLE_STANDARD)
                if r_k or r_f or r_s:
                    out["b7_ortho"].append((left, right, rd, surf))
                elif _KANJI_RE.search(surf) and pos0 in ("動詞", "形容詞", "名詞") and rng.random() < 0.25:
                    out["b7_bait"].append((left, right, rd, surf))

        # 2-3 morpheme spans
        n_m = len(offsets)
        for idx in range(0, n_m - 1, 2):
            span_len = 2 if (idx + 2 >= n_m or rng.random() < 0.70) else 3
            st = offsets[idx][0]
            en = offsets[idx + span_len - 1][1]
            c_surf = sent[st:en]
            if not c_surf or _BAD_SURFACE_RE.search(c_surf) or len(c_surf) > 12:
                continue
            c_rd = "".join(offsets[j][3] for j in range(idx, idx + span_len))
            if not is_valid_hiragana_reading(c_rd) or not (3 <= len(c_rd) <= 12):
                continue
            c_left = sent[:st]
            c_right = sent[en:]
            first_pos0 = offsets[idx][4]
            last_pos0 = offsets[idx + span_len - 1][4]
            is_content_start = first_pos0 in ("名詞", "動詞", "形容詞", "形状詞", "副詞", "接頭辞")
            is_clean_phrase_start = first_pos0 in ("名詞", "動詞", "形容詞", "形状詞", "副詞", "接頭辞", "代名詞", "連体詞")
            is_content_end = last_pos0 in ("名詞", "動詞", "形容詞", "形状詞", "接尾辞")

            if (
                is_content_start
                and is_content_end
                and 4 <= len(c_rd) <= 7
                and c_rd not in _W_UK_HIRA
                and (_KANJI_RE.search(c_surf) or _KATAKANA_RE.search(c_surf))
            ):
                if collect_priors:
                    priors[c_rd][c_surf] += 1
                out["b3_zero"].append(("", "", c_rd, c_surf))

            if is_clean_phrase_start and _KANJI_RE.search(c_surf) and (c_left or c_right):
                r_draw = rng.random()
                if r_draw < 0.48:
                    out["b2_zipf"].append((c_left, c_right, c_rd, c_surf))
                elif r_draw < 0.78:
                    out["b5_prose"].append((c_left, c_right, c_rd, c_surf))
                elif r_draw < 0.90 and 3 <= len(c_rd) <= 9:
                    out["b6_omis"].append((c_left, c_right, c_rd, c_surf))
                elif 3 <= len(c_rd) <= 9:
                    _, rc_k = canonicalize_text_for_style(c_surf, c_left, c_right, STYLE_KANA)
                    _, rc_f = canonicalize_text_for_style(c_surf, c_left, c_right, STYLE_FORMAL)
                    if rc_k or rc_f:
                        out["b7_ortho"].append((c_left, c_right, c_rd, c_surf))
                    else:
                        out["b7_bait"].append((c_left, c_right, c_rd, c_surf))

    return out, {k: dict(v) for k, v in priors.items()}


class FastAhoLeakFilter:
    """Exact >=15-char substring leak detector backed by Rust Aho-Corasick stride-8 triggers (V4-C1).

    Proof of 100% recall for ``min_match_chars=15``:
      Any common substring of length >=15 at source offset ``b`` covers ``[b, b+15)``.
      The smallest multiple of 8 ``j >= b`` satisfies ``j <= b+7``, hence ``j+8 <= b+15``,
      so the stride-8 trigger ``src[j:j+8]`` is guaranteed to lie entirely inside the match!
      Expanding left/right from each hit verifies exact length >=15 with 0 false positives.
    """

    def __init__(self, texts: Iterable[str], *, min_match_chars: int = DEFAULT_MIN_LEAK_MATCH_CHARS) -> None:
        self.min_match_chars = int(min_match_chars)
        self._trigger_len = 8
        assert self.min_match_chars >= 2 * self._trigger_len - 1, "min_match_chars must be >= 15 for stride-8"
        self._sources: list[str] = []
        trig_map: dict[str, list[tuple[int, int]]] = defaultdict(list)

        for raw in texts:
            s = str(raw).strip()
            if len(s) < self.min_match_chars:
                continue
            sid = len(self._sources)
            self._sources.append(s)
            tlen = self._trigger_len
            for off in range(0, len(s) - tlen + 1, tlen):
                trig_map[s[off : off + tlen]].append((sid, off))

        self._patterns = list(trig_map.keys())
        self._postings = [trig_map[p] for p in self._patterns]
        self._ac: Any = None
        if self._patterns:
            import ahocorasick_rs

            self._ac = ahocorasick_rs.AhoCorasick(self._patterns)

    def __len__(self) -> int:
        return len(self._sources)

    def is_leaked(self, text: str) -> bool:
        if self._ac is None:
            return False
        s = text.strip()
        k = self.min_match_chars
        n = len(s)
        if n < k:
            return False
        tlen = self._trigger_len
        for pat_idx, start_pos, _end_pos in self._ac.find_matches_as_indexes(s, overlapping=True):
            for sid, src_off in self._postings[pat_idx]:
                src = self._sources[sid]
                sn = len(src)
                # Expand left
                l_ext = 0
                i1 = start_pos - 1
                i2 = src_off - 1
                while i1 >= 0 and i2 >= 0 and s[i1] == src[i2]:
                    l_ext += 1
                    i1 -= 1
                    i2 -= 1
                # Expand right
                r_ext = 0
                j1 = start_pos + tlen
                j2 = src_off + tlen
                while j1 < n and j2 < sn and s[j1] == src[j2]:
                    r_ext += 1
                    j1 += 1
                    j2 += 1
                if tlen + l_ext + r_ext >= k:
                    return True
        return False


def _hash64(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little")


def _b3_reading_bucket(reading: str) -> str:
    """Deterministic reading split ONLY for context-free B3 zero_ctx_short_k16 (85% train / 10% dev / 5% holdout)."""
    b = _hash64("b3rd:" + reading) % 100
    if b < 85:
        return "train"
    if b < 95:
        return "dev_val"
    return "holdout_val"


def _extract_official_benchmark_texts() -> tuple[list[str], dict[str, int]]:
    """Load ALL official benchmark texts with hard-asserted counts (identical to v3)."""
    from python.data.build_semantic_k16_vnext import (
        DEFAULT_OFFICIAL_AJIMEE_V1,
        DEFAULT_OFFICIAL_AJIMEE_V2_JSON,
        DEFAULT_OFFICIAL_ANTHY,
    )

    for label, p in (
        ("AJIMEE v1", DEFAULT_OFFICIAL_AJIMEE_V1),
        ("AJIMEE v2", DEFAULT_OFFICIAL_AJIMEE_V2_JSON),
        ("Anthy", DEFAULT_OFFICIAL_ANTHY),
    ):
        if not p.is_file():
            raise FileNotFoundError(f"Required official benchmark missing for leak exclusion: {label} ({p})")

    texts: list[str] = []
    counts: dict[str, int] = {}

    n_v1 = 0
    for line in DEFAULT_OFFICIAL_AJIMEE_V1.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        n_v1 += 1
        for k in ("sentence", "left", "right"):
            v = r.get(k)
            if isinstance(v, str) and v.strip():
                texts.append(v.strip())
        for ans in r.get("acceptable_answers") or []:
            if isinstance(ans, str) and ans.strip():
                texts.append(f"{r.get('left', '')}{ans}{r.get('right', '')}")
    assert n_v1 == 200, f"Expected 200 AJIMEE v1 rows, got {n_v1}"
    counts["ajimee_v1_rows"] = n_v1

    raw_v2 = json.loads(DEFAULT_OFFICIAL_AJIMEE_V2_JSON.read_text("utf-8"))
    items_v2 = raw_v2["items"] if isinstance(raw_v2, dict) and "items" in raw_v2 else raw_v2
    assert len(items_v2) == 628, f"Expected 628 AJIMEE v2 rows, got {len(items_v2)}"
    counts["ajimee_v2_all_rows"] = len(items_v2)
    for it in items_v2:
        lc = str(it.get("left_context") or "")
        rc = str(it.get("right_context") or "")
        if lc:
            texts.append(lc)
        if rc:
            texts.append(rc)
        for key in ("expected_output", "expected_outputs", "acceptable_outputs", "reference"):
            val = it.get(key)
            if isinstance(val, str) and val.strip():
                texts.append(f"{lc}{val.strip()}{rc}")
            elif isinstance(val, list):
                for sub in val:
                    if isinstance(sub, str) and sub.strip():
                        texts.append(f"{lc}{sub.strip()}{rc}")

    n_anthy = 0
    for line in DEFAULT_OFFICIAL_ANTHY.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        n_anthy += 1
        lc = str(r.get("left") or "")
        rc = str(r.get("right") or "")
        for k in ("sentence", "left", "right"):
            v = r.get(k)
            if isinstance(v, str) and v.strip():
                texts.append(v.strip())
        for ans in r.get("acceptable_answers") or []:
            if isinstance(ans, str) and ans.strip():
                texts.append(f"{lc}{ans}{rc}")
    assert n_anthy == 1747, f"Expected 1747 Anthy rows, got {n_anthy}"
    counts["anthy_rows"] = n_anthy
    return texts, counts


def _pack_coherent_chunks(
    clean_sents: Sequence[str],
    *,
    target_chunk_chars: int = 230,
    max_chunk_chars: int = 330,
) -> list[str]:
    """Pack consecutive clean sentences from the SAME document into coherent ~115-165 tok chunks (<=190 tok)."""
    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for s in clean_sents:
        sl = len(s)
        if buf and buf_len + sl > max_chunk_chars:
            ch = "".join(buf)
            if not _SPACE_LIST_CHUNK_RE.search(ch):
                chunks.append(ch)
            buf = [s]
            buf_len = sl
        else:
            buf.append(s)
            buf_len += sl
            if buf_len >= target_chunk_chars:
                ch = "".join(buf)
                if not _SPACE_LIST_CHUNK_RE.search(ch):
                    chunks.append(ch)
                buf = []
                buf_len = 0
    if buf:
        ch = "".join(buf)
        if not _SPACE_LIST_CHUNK_RE.search(ch):
            chunks.append(ch)
    return chunks


def _iter_wikipedia_shards_chunks(
    *,
    max_shards: int,
    modern_words: set[str],
    leak_filter: FastAhoLeakFilter,
    split_filter: set[str],
    multi_sentence: bool,
) -> Iterator[tuple[str, str]]:
    """Yield (kind, text) from Japanese Wikipedia 1 shard at a time (download -> scan -> unlink)."""
    from huggingface_hub import hf_hub_download

    with tempfile.TemporaryDirectory(prefix="nazuna_v4_wiki_") as tmp_dl:
        for shard_idx in range(min(15, max_shards)):
            rel = f"20231101.ja/train-{shard_idx:05d}-of-00015.parquet"
            local_pf = Path(
                hf_hub_download(
                    repo_id="wikimedia/wikipedia",
                    filename=rel,
                    repo_type="dataset",
                    local_dir=tmp_dl,
                )
            )
            try:
                pf = pq.ParquetFile(local_pf)
                for batch in pf.iter_batches(batch_size=2048, columns=["title", "text"]):
                    titles = batch.column("title").to_pylist()
                    texts_col = batch.column("text").to_pylist()
                    for raw_title, raw_text in zip(titles, texts_col):
                        title = _clean_text(str(raw_title or ""))
                        text = str(raw_text or "").strip()
                        if not title or not text:
                            continue
                        if (
                            ":" in title
                            or "一覧" in title
                            or "曖昧さ回避" in title
                            or "の登場人物" in title
                            or title.endswith(("駅", "小学校", "中学校", "高等学校", "インターチェンジ"))
                        ):
                            continue
                        # Document-level split by article title so an entire article stays in 1 split!
                        if _split_bucket(title) not in split_filter:
                            continue

                        paras = [p.strip() for p in text.split("\n") if p.strip()]
                        if not paras:
                            continue
                        first_para = paras[0]
                        cleaned_lead = _clean_text(_WIKI_PAREN_RE.sub("", first_para))
                        is_bio_or_media = bool(
                            _WIKI_BIO_OR_MEDIA_RE.search(first_para)
                            or _WIKI_BIO_OR_MEDIA_RE.search(cleaned_lead)
                        )
                        if not is_bio_or_media:
                            sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned_lead) if s.strip()]
                            if sents:
                                lead = sents[0]
                                if len(sents) >= 2 and len(lead) + len(sents[1]) <= 220:
                                    lead = f"{lead}{sents[1]}"
                                if not _WIKI_BIO_OR_MEDIA_RE.search(lead):
                                    is_conceptual = (
                                        title in modern_words
                                        or "とは、" in lead
                                        or "の一種" in lead
                                        or "を指す" in lead
                                        or "のこと" in lead
                                        or "である。" in lead
                                    )
                                    if (
                                        is_conceptual
                                        and is_high_purity_ja_sentence(lead, min_chars=20, max_chars=240)
                                        and not leak_filter.is_leaked(lead)
                                    ):
                                        yield ("wiki_def", lead)

                        doc_clean_sents: list[str] = []
                        for para in paras[1:16]:
                            if para.startswith(("==", "*", "#", "|")):
                                continue
                            for s in _SENTENCE_SPLIT_RE.split(_clean_text(para)):
                                ss = s.strip()
                                if is_high_purity_ja_sentence(ss, min_chars=18, max_chars=190) and not leak_filter.is_leaked(ss):
                                    doc_clean_sents.append(ss)
                        if doc_clean_sents:
                            if multi_sentence:
                                for ch in _pack_coherent_chunks(doc_clean_sents):
                                    if not leak_filter.is_leaked(ch):
                                        yield ("wiki_para", ch)
                            else:
                                for ss in doc_clean_sents:
                                    yield ("wiki_sent", ss)
            finally:
                local_pf.unlink(missing_ok=True)
            LOGGER.info("[wiki-stream] finished shard %d/%d", shard_idx + 1, min(15, max_shards))


def _iter_fineweb2_shards_chunks(
    *,
    start_shard: int,
    max_shards: int,
    leak_filter: FastAhoLeakFilter,
    split_filter: set[str],
    multi_sentence: bool,
) -> Iterator[str]:
    """Yield clean chunks or sentences from epfml/FineWeb2-HQ (jpn_Jpan) 1 shard at a time."""
    from huggingface_hub import hf_hub_download

    with tempfile.TemporaryDirectory(prefix="nazuna_v4_fw_") as tmp_dl:
        for shard_idx in range(start_shard, start_shard + max_shards):
            rel = f"jpn_Jpan/000_{shard_idx:05d}.parquet"
            local_pf = Path(
                hf_hub_download(
                    repo_id="epfml/FineWeb2-HQ",
                    filename=rel,
                    repo_type="dataset",
                    local_dir=tmp_dl,
                )
            )
            try:
                pf = pq.ParquetFile(local_pf)
                for batch in pf.iter_batches(batch_size=1024, columns=["text"]):
                    for raw_text in batch.column("text").to_pylist():
                        text = str(raw_text or "")
                        if len(text) < 40:
                            continue
                        # Document-first hash split using first 120 chars of article
                        if _split_bucket(text[:120]) not in split_filter:
                            continue
                        doc_clean_sents: list[str] = []
                        for para in text.split("\n"):
                            para = para.strip()
                            if len(para) < 18:
                                continue
                            for s in _SENTENCE_SPLIT_RE.split(_clean_text(para)):
                                ss = s.strip()
                                if is_high_purity_ja_sentence(ss, min_chars=16, max_chars=190) and not leak_filter.is_leaked(ss):
                                    doc_clean_sents.append(ss)
                        if doc_clean_sents:
                            if multi_sentence:
                                for ch in _pack_coherent_chunks(doc_clean_sents):
                                    if not leak_filter.is_leaked(ch):
                                        yield ch
                            else:
                                for ss in doc_clean_sents:
                                    yield ss
            finally:
                local_pf.unlink(missing_ok=True)
            LOGGER.info("[fw2-hq-stream] finished shard 000_%05d", shard_idx)


def _make_stage2_row(
    *,
    left: str,
    right: str,
    reading: str,
    candidates: list[str],
    costs: list[float],
    label: int,
    style: str,
    pillar: str,
    distill_tier: int,
    is_noisy: bool = False,
    style_alt_indices: list[int] | None = None,
    corpus_prior_prob: float = -1.0,
) -> dict[str, Any]:
    tier_weight = 1.0 if distill_tier == 1 else (0.75 if distill_tier == 2 else 0.0)
    return {
        "left": left,
        "right": right,
        "reading": reading,
        "candidates": candidates[:16],
        "viterbi_costs": [float(c) for c in costs[:16]],
        "label": int(label),
        "style": style,
        "pillar": pillar,
        "distill_tier": int(distill_tier),
        "teacher_tier_weight": float(tier_weight),
        "is_noisy": bool(is_noisy),
        "style_alt_indices": list(style_alt_indices or []),
        "corpus_prior_prob": float(corpus_prior_prob),
    }


def _upload_and_maybe_prune(
    api: Any,
    hf_repo: str | None,
    local_dir: Path,
    repo_subdir: str,
    filenames: list[str],
    commit_msg: str,
    *,
    prune_after_upload: bool,
    keep_local_names: set[str],
) -> None:
    if not hf_repo or not filenames:
        return
    LOGGER.info("[hf-batch] Uploading %d files -> %s/%s...", len(filenames), hf_repo, repo_subdir)
    api.upload_folder(
        folder_path=str(local_dir),
        path_in_repo=repo_subdir,
        repo_id=hf_repo,
        repo_type="dataset",
        allow_patterns=filenames,
        commit_message=commit_msg,
    )
    if prune_after_upload:
        for fname in filenames:
            if fname not in keep_local_names:
                (local_dir / fname).unlink(missing_ok=True)


def _batch_tokenize_to_uint16_parquet(
    texts: Sequence[str],
    tokenizer: Any,
    out_path: Path,
    *,
    seq_len: int = 192,
) -> int:
    """Batch-tokenize texts with Rust PreTrainedTokenizerFast into Zstd Parquet (ids: list<uint16>)."""
    bos_id = int(tokenizer.bos_token_id) if tokenizer.bos_token_id is not None else 1
    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else 2
    max_body = seq_len - 2
    all_seqs: list[list[int]] = []
    total_tokens = 0
    for i in range(0, len(texts), 8192):
        enc = tokenizer(list(texts[i : i + 8192]), add_special_tokens=False)["input_ids"]
        for ids in enc:
            if not ids:
                continue
            seq = [bos_id, *ids[:max_body], eos_id]
            all_seqs.append(seq)
            total_tokens += len(seq)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".parquet.tmp")
    pq.write_table(
        pa.table({"ids": pa.array(all_seqs, type=pa.list_(pa.uint16()))}),
        tmp,
        compression="zstd",
    )
    tmp.replace(out_path)
    return total_tokens


def _load_or_cache_nazuna_tokenizers(cache_dir: Path) -> tuple[Any, Any]:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    tok_root = cache_dir / "nazuna_tokenizers"
    toks = []
    for tier in ("xsmall", "small"):
        tdir = tok_root / tier
        if not (tdir / "tokenizer.json").is_file():
            snapshot_download(
                repo_id="KazumaNaka/nazuna",
                repo_type="model",
                allow_patterns=[f"{tier}/tokenizer*", f"{tier}/special_tokens_map.json"],
                local_dir=str(tok_root),
            )
        toks.append(AutoTokenizer.from_pretrained(str(tdir), use_fast=True))
    return toks[0], toks[1]


# ==============================================================================
# PASS 0: Freeze Independent Dev (14,000) & Holdout (7,000) Val + Leak Guard
# ==============================================================================
def run_pass0_val(
    *,
    output_dir: Path,
    scale: float,
    seed: int,
    jmdict_gz: Path,
    wiktionary_gz: Path,
    wordnet_db: Path,
    corpus_files: Sequence[Path],
    kotlin_batch_script: Path,
    skip_hf_streaming: bool,
    hf_upload_repo: str | None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    bench_texts, bench_counts = _extract_official_benchmark_texts()
    official_leak = FastAhoLeakFilter(bench_texts)
    LOGGER.info("[pass0] Loaded official benchmarks: %s (%d strings)", bench_counts, len(official_leak))

    from sudachipy import Dictionary, SplitMode

    sudachi_tok = Dictionary().tokenizer()
    split_mode = SplitMode.C

    modern_words, jmdict_homophones, _, jmdict_uk_readings = load_jmdict_lexicon(jmdict_gz)
    all_uk_hira = jmdict_uk_readings | AUX_FUNC_HIRAGANA
    _, wikt_homo_defs = extract_wiktionary_semantic(
        wiktionary_gz, modern_words, official_leak, sudachi_tok, split_mode, max_texts=2000
    )
    _, wn_surface_synsets = extract_filtered_wordnet_semantic(
        wordnet_db, modern_words, official_leak, sudachi_tok, split_mode, max_texts=2000
    )
    unified_homo: dict[str, set[str]] = defaultdict(set)
    for r, ks in jmdict_homophones.items():
        unified_homo[r].update(ks)
    for r, dm in wikt_homo_defs.items():
        if len(dm) >= 2:
            unified_homo[r].update(dm.keys())

    # Collect Val-split sentences (dev_val / holdout_val) + a 250k train warm-up sample for B3 priors
    dev_sents: list[str] = []
    holdout_sents: list[str] = []
    warmup_train_sents: list[str] = []
    seen_dg: set[int] = set()

    max_dev_sents = max(4000, int(180_000 * scale))
    max_hold_sents = max(2500, int(100_000 * scale))
    max_warmup = max(20_000, int(600_000 * min(scale * 2, 1.0)))

    def _absorb(s: str) -> None:
        dg = _hash64(s)
        if dg in seen_dg:
            return
        seen_dg.add(dg)
        b = _split_bucket(s)
        if b == "dev_val" and len(dev_sents) < max_dev_sents:
            dev_sents.append(s)
        elif b == "holdout_val" and len(holdout_sents) < max_hold_sents:
            holdout_sents.append(s)
        elif b == "train" and len(warmup_train_sents) < max_warmup:
            warmup_train_sents.append(s)

    # Local OSS first (fast, zero download)
    for s in _iter_local_oss_sentences(corpus_files, official_leak, max_lines=max(80_000, int(2_500_000 * scale))):
        _absorb(s)
        if len(dev_sents) >= max_dev_sents and len(holdout_sents) >= max_hold_sents and len(warmup_train_sents) >= max_warmup:
            break

    # Supplement from Wikipedia + FineWeb2-HQ shards for domain diversity in Val
    if not skip_hf_streaming:
        n_wiki = 2 if scale < 0.25 else 5
        for kind, txt in _iter_wikipedia_shards_chunks(
            max_shards=n_wiki,
            modern_words=modern_words,
            leak_filter=official_leak,
            split_filter={"dev_val", "holdout_val"},
            multi_sentence=False,
        ):
            if kind == "wiki_sent":
                _absorb(txt)
            if len(dev_sents) >= max_dev_sents and len(holdout_sents) >= max_hold_sents:
                break

        n_fw = 1 if scale < 0.25 else 3
        for s in _iter_fineweb2_shards_chunks(
            start_shard=0,
            max_shards=n_fw,
            leak_filter=official_leak,
            split_filter={"dev_val", "holdout_val"},
            multi_sentence=False,
        ):
            _absorb(s)
            if len(dev_sents) >= max_dev_sents and len(holdout_sents) >= max_hold_sents:
                break

    LOGGER.info(
        "[pass0] Collected dev_sents=%d, holdout_sents=%d, warmup_train=%d",
        len(dev_sents),
        len(holdout_sents),
        len(warmup_train_sents),
    )

    # Mine spans + warm-up corpus prior in parallel across 6 workers
    homo_items = [(k, list(v)) for k, v in unified_homo.items()]
    uk_list = list(all_uk_hira)

    def _run_pool(sents: list[str], collect_priors: bool) -> tuple[dict[str, list[tuple[str, str, str, str]]], Counter[str]]:
        chunk_sz = max(500, len(sents) // 12)
        tasks = [
            (sents[i : i + chunk_sz], seed + i, collect_priors)
            for i in range(0, len(sents), chunk_sz)
        ]
        merged: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
        prior_acc: dict[str, Counter[str]] = defaultdict(Counter)
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(6, os.cpu_count() or 4),
            initializer=_init_span_worker,
            initargs=(homo_items, uk_list),
        ) as ex:
            for sp, pr in ex.map(_mine_sentence_batch_worker, tasks):
                for k, v in sp.items():
                    merged[k].extend(v)
                if collect_priors:
                    for rd, cnts in pr.items():
                        for sf, c in cnts.items():
                            prior_acc[rd][sf] += c
        return merged, prior_acc  # type: ignore[return-value]

    _, corpus_prior = _run_pool(warmup_train_sents, collect_priors=True)
    dev_spans, _ = _run_pool(dev_sents, collect_priors=False)
    holdout_spans, _ = _run_pool(holdout_sents, collect_priors=False)

    # Context-dependent pillars (B1/B2/B4/B5/B6/B7) are strictly DOCUMENT/SENTENCE-DISJOINT
    # (>=15-char Aho-Corasick zero substring leak), NOT reading-banned — otherwise banning the top
    # 907 JMdict `uk` words & common homophones from Train/Dev would starve hiragana_guard & IME vocab!
    # Context-free B3 (zero_ctx_short_k16) enforces STRICT deterministic reading-disjointness via
    # _b3_reading_bucket(rd) (85% train / 10% dev / 5% holdout) so zero-ctx memorization is 0%.
    dev_spans["b3_zero"] = [x for x in dev_spans["b3_zero"] if _b3_reading_bucket(x[2]) == "dev_val"]
    holdout_spans["b3_zero"] = [x for x in holdout_spans["b3_zero"] if _b3_reading_bucket(x[2]) == "holdout_val"]

    def _noisy_jobs(src: Sequence[tuple[str, str, str, str]]) -> list[tuple[str, str, str, str, str, int, bool]]:
        jobs = []
        for left, right, rd, gold in src:
            stripped, n_om = strip_kana_modifiers(rd)
            if n_om >= 1 and stripped != rd:
                jobs.append((left, right, stripped, rd, gold, n_om, True))
            typo = generate_flick_typo_reading(rd, rng, num_edits=1)
            if typo is not None and typo[0] != rd:
                jobs.append((left, right, typo[0], rd, gold, typo[1], False))
        return jobs

    hold_noisy = _noisy_jobs(holdout_spans["b6_omis"])
    dev_noisy = _noisy_jobs(dev_spans["b6_omis"])

    all_rds = set()
    for sp in (dev_spans, holdout_spans):
        for lst in sp.values():
            for _, _, rd, _ in lst:
                all_rds.add(rd)
    for jobs in (dev_noisy, hold_noisy):
        for _, _, nrd, _, _, _, _ in jobs:
            all_rds.add(nrd)

    k16_cache = _batch_convert_readings_k16(
        sorted(all_rds), kotlin_batch_script=kotlin_batch_script, category="system", threads=6
    )

    def _build_val_split(
        spans: dict[str, list[tuple[str, str, str, str]]],
        noisy_jobs: list[tuple[str, str, str, str, str, int, bool]],
        targets: dict[str, int],
    ) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
        slices: dict[str, list[dict[str, Any]]] = {}
        selected_sources: list[str] = []

        # 1. val_homophone_sense_k16
        rows_hs: list[dict[str, Any]] = []
        for left, right, rd, gold in spans["b1_sense"]:
            if len(rows_hs) >= targets["val_homophone_sense_k16"]:
                break
            hit = k16_cache.get(rd)
            if not hit or gold not in hit[0] or len(hit[0]) < 2:
                continue
            cands, costs = hit
            dict_alts = unified_homo.get(rd, set())
            gold_syns = wn_surface_synsets.get(gold, set())
            if not any(
                c != gold and (c in dict_alts or (gold_syns and c in wn_surface_synsets and wn_surface_synsets[c].isdisjoint(gold_syns)))
                for c in cands
            ):
                continue
            lc, rc = _clip_non_empty_context(left, right, rng, w_left=0.40, w_bidir=0.40)
            if not _has_min_ctx(lc, rc):
                continue
            rows_hs.append(_make_stage2_row(left=lc, right=rc, reading=rd, candidates=cands, costs=costs, label=cands.index(gold), style=_choose_safe_non_b7_style(gold, lc, rc, rng), pillar="sense_contrast_k16", distill_tier=1))
            selected_sources.append(f"{left}{gold}{right}")
        slices["val_homophone_sense_k16"] = rows_hs

        # 2. val_general_k16
        rows_gen: list[dict[str, Any]] = []
        for left, right, rd, gold in spans["b2_zipf"] + spans["b5_prose"]:
            if len(rows_gen) >= targets["val_general_k16"]:
                break
            hit = k16_cache.get(rd)
            if not hit or gold not in hit[0] or len(hit[0]) < 2:
                continue
            cands, costs = hit
            lc, rc = _clip_non_empty_context(left, right, rng, w_left=0.45, w_bidir=0.40)
            if not _has_min_ctx(lc, rc):
                continue
            rows_gen.append(_make_stage2_row(left=lc, right=rc, reading=rd, candidates=cands, costs=costs, label=cands.index(gold), style=_choose_safe_non_b7_style(gold, lc, rc, rng), pillar="homophone_zipf_k16", distill_tier=1))
            selected_sources.append(f"{left}{gold}{right}")
        slices["val_general_k16"] = rows_gen

        # 3. val_right_ctx_only_k16
        rows_rc: list[dict[str, Any]] = []
        for left, right, rd, gold in spans["b5_prose"] + spans["b2_zipf"]:
            if len(rows_rc) >= targets["val_right_ctx_only_k16"]:
                break
            if not right:
                continue
            hit = k16_cache.get(rd)
            if not hit or gold not in hit[0] or len(hit[0]) < 2:
                continue
            cands, costs = hit
            rc = right[:24]
            rows_rc.append(_make_stage2_row(left="", right=rc, reading=rd, candidates=cands, costs=costs, label=cands.index(gold), style=_choose_safe_non_b7_style(gold, "", rc, rng), pillar="val_right_ctx_only_k16", distill_tier=1))
            selected_sources.append(f"{left}{gold}{right}")
        slices["val_right_ctx_only_k16"] = rows_rc

        # 4. val_zero_ctx_short_k16 (teacher-free prior gated)
        t_z = targets["val_zero_ctx_short_k16"]
        z_res, z_pro = [], []
        seen_z: Counter[str] = Counter()
        min_tot = 15 if scale >= 0.25 else 2
        for _, _, rd, gold in spans["b3_zero"]:
            if len(z_res) >= t_z // 2 and len(z_pro) >= t_z - t_z // 2:
                break
            if seen_z[rd] >= 2:
                continue
            hit = k16_cache.get(rd)
            if not hit or gold not in hit[0] or len(hit[0]) < 2:
                continue
            cands, costs = hit
            lbl = cands.index(gold)
            pri = corpus_prior.get(rd)
            if not pri:
                continue
            tot = sum(pri.values())
            g_cnt = pri.get(gold, 0)
            if tot < min_tot or g_cnt <= 0:
                continue
            pg = g_cnt / tot
            if lbl >= 1:
                if len(z_res) < t_z // 2 and pg >= 0.80 and g_cnt >= max(4 * pri.get(cands[0], 0), 4):
                    z_res.append(_make_stage2_row(left="", right="", reading=rd, candidates=cands, costs=costs, label=lbl, style=_choose_safe_non_b7_style(gold, "", "", rng), pillar="zero_ctx_short_k16", distill_tier=1, corpus_prior_prob=pg))
                    seen_z[rd] += 1
            elif len(z_pro) < t_z - t_z // 2 and pg >= 0.65:
                z_pro.append(_make_stage2_row(left="", right="", reading=rd, candidates=cands, costs=costs, label=0, style=_choose_safe_non_b7_style(gold, "", "", rng), pillar="zero_ctx_short_k16", distill_tier=1, corpus_prior_prob=pg))
                seen_z[rd] += 1
        slices["val_zero_ctx_short_k16"] = z_res + z_pro

        # 5. val_hiragana_guard_k16
        rows_hi: list[dict[str, Any]] = []
        for left, right, rd, gold in spans["b4_hira"]:
            if len(rows_hi) >= targets["val_hiragana_guard_k16"]:
                break
            if _FURIGANA_LEFT_END_RE.search(left) or _FURIGANA_RIGHT_START_RE.search(right):
                continue
            hit = k16_cache.get(rd)
            if not hit or gold not in hit[0] or len(hit[0]) < 2:
                continue
            cands, costs = hit
            if not any(_KANJI_RE.search(c) for c in cands if c != gold):
                continue
            lc, rc = _clip_non_empty_context(left, right, rng, w_left=0.45, w_bidir=0.40)
            if not _has_min_ctx(lc, rc):
                continue
            rows_hi.append(_make_stage2_row(left=lc, right=rc, reading=rd, candidates=cands, costs=costs, label=cands.index(gold), style=_choose_safe_non_b7_style(gold, lc, rc, rng), pillar="hiragana_guard_k16", distill_tier=1))
            selected_sources.append(f"{left}{gold}{right}")
        slices["val_hiragana_guard_k16"] = rows_hi

        # 6. val_omission_flick_k16
        t_om = targets["val_omission_flick_k16"]
        rows_om: list[dict[str, Any]] = []
        for left, right, nrd, _ord, gold, ned, is_om in noisy_jobs:
            if len(rows_om) >= t_om // 2:
                break
            hit = k16_cache.get(nrd)
            if not hit or len(hit[0]) < 2:
                continue
            cands, costs = list(hit[0]), list(hit[1])
            if gold not in cands:
                pen = DEFAULT_OMISSION_PENALTY * ned if is_om else rng.uniform(*DEFAULT_FLICK_TYPO_PENALTY_RANGE)
                if len(cands) >= 16:
                    cands[-1], costs[-1] = gold, float(costs[0] + pen)
                else:
                    cands.append(gold)
                    costs.append(float(costs[0] + pen))
            lc, rc = _clip_non_empty_context(left, right, rng, w_left=0.50, w_bidir=0.40)
            if not _has_min_ctx(lc, rc):
                continue
            rows_om.append(_make_stage2_row(left=lc, right=rc, reading=nrd, candidates=cands, costs=costs, label=cands.index(gold), style=_choose_safe_non_b7_style(gold, lc, rc, rng), pillar="omission_flick_rescue_k16", distill_tier=1, is_noisy=True))
            selected_sources.append(f"{left}{gold}{right}")
        for left, right, rd, gold in spans["b6_omis"]:
            if len(rows_om) >= t_om:
                break
            hit = k16_cache.get(rd)
            if not hit or gold not in hit[0] or len(hit[0]) < 2:
                continue
            cands, costs = hit
            lc, rc = _clip_non_empty_context(left, right, rng, w_left=0.50, w_bidir=0.40)
            if not _has_min_ctx(lc, rc):
                continue
            rows_om.append(_make_stage2_row(left=lc, right=rc, reading=rd, candidates=cands, costs=costs, label=cands.index(gold), style=_choose_safe_non_b7_style(gold, lc, rc, rng), pillar="omission_flick_guard_k16", distill_tier=2, is_noisy=False))
            selected_sources.append(f"{left}{gold}{right}")
        slices["val_omission_flick_k16"] = rows_om

        # 7. val_style_and_bait
        t_st = targets["val_style_and_bait"]
        rows_st: list[dict[str, Any]] = []
        for left, right, rd, gold in spans["b7_bait"]:
            if len(rows_st) >= t_st // 2:
                break
            hit = k16_cache.get(rd)
            if not hit or gold not in hit[0] or len(hit[0]) < 2:
                continue
            cands, costs = hit
            lc, rc = _clip_non_empty_context(left, right, rng, w_left=0.45, w_bidir=0.45)
            if not _has_min_ctx(lc, rc):
                continue
            lbl = cands.index(gold)
            baits = [s for s in find_style_bait_styles(lc, rc, cands, lbl) if s in (STYLE_KANA, STYLE_FORMAL)]
            if baits:
                rows_st.append(_make_stage2_row(left=lc, right=rc, reading=rd, candidates=cands, costs=costs, label=lbl, style=rng.choice(baits), pillar="style_bait_k16", distill_tier=1))
                selected_sources.append(f"{left}{gold}{right}")
        for left, right, rd, gold in spans["b7_ortho"]:
            if len(rows_st) >= t_st:
                break
            hit = k16_cache.get(rd)
            if not hit or gold not in hit[0] or len(hit[0]) < 2:
                continue
            cands, costs = hit
            lc, rc = _clip_non_empty_context(left, right, rng, w_left=0.45, w_bidir=0.45)
            if not _has_min_ctx(lc, rc):
                continue
            grp = find_canonical_orthography_group(lc, rc, cands, cands.index(gold))
            if grp is not None:
                choices = list(grp.style_to_cand_idx.items())
                rng.shuffle(choices)
                for st_tag, target_idx in choices:
                    if len(rows_st) >= t_st:
                        break
                    alts = sorted(i for i in grp.all_variant_indices if i != target_idx)
                    if not alts:
                        continue
                    rows_st.append(_make_stage2_row(left=lc, right=rc, reading=rd, candidates=cands, costs=costs, label=target_idx, style=st_tag, pillar="style_orthography_k16", distill_tier=3, style_alt_indices=alts))
                selected_sources.append(f"{left}{gold}{right}")
        slices["val_style_and_bait"] = rows_st
        return slices, selected_sources

    dev_targets = {
        "val_general_k16": max(40, int(3_500 * scale)),
        "val_homophone_sense_k16": max(40, int(3_500 * scale)),
        "val_zero_ctx_short_k16": max(20, int(2_000 * scale)),
        "val_hiragana_guard_k16": max(20, int(2_000 * scale)),
        "val_right_ctx_only_k16": max(20, int(1_250 * scale)),
        "val_omission_flick_k16": max(20, int(1_000 * scale)),
        "val_style_and_bait": max(20, int(750 * scale)),
    }
    hold_targets = {
        "val_general_k16": max(20, int(1_500 * scale)),
        "val_homophone_sense_k16": max(20, int(1_500 * scale)),
        "val_zero_ctx_short_k16": max(10, int(1_000 * scale)),
        "val_hiragana_guard_k16": max(10, int(1_000 * scale)),
        "val_right_ctx_only_k16": max(10, int(750 * scale)),
        "val_omission_flick_k16": max(10, int(750 * scale)),
        "val_style_and_bait": max(10, int(500 * scale)),
    }

    dev_slices, dev_srcs = _build_val_split(dev_spans, dev_noisy, dev_targets)
    hold_slices, hold_srcs = _build_val_split(holdout_spans, hold_noisy, hold_targets)

    # Write Parquet slices
    val_dir = output_dir / "stage2_k16_val"
    hold_dir = output_dir / "stage2_k16_holdout"
    val_dir.mkdir(parents=True, exist_ok=True)
    hold_dir.mkdir(parents=True, exist_ok=True)

    dev_b3_rds: set[str] = set()
    hold_b3_rds: set[str] = set()
    dev_counts: dict[str, int] = {}
    hold_counts: dict[str, int] = {}

    for sname, rows in dev_slices.items():
        if rows:
            pq.write_table(pa.Table.from_pylist(rows), val_dir / f"{sname}.parquet", compression="zstd")
            if sname == "val_zero_ctx_short_k16":
                for r in rows:
                    dev_b3_rds.add(r["reading"])
        dev_counts[sname] = len(rows)

    for sname, rows in hold_slices.items():
        if rows:
            pq.write_table(pa.Table.from_pylist(rows), hold_dir / f"{sname}.parquet", compression="zstd")
            if sname == "val_zero_ctx_short_k16":
                for r in rows:
                    hold_b3_rds.add(r["reading"])
        hold_counts[sname] = len(rows)

    assert dev_b3_rds.isdisjoint(hold_b3_rds), "Dev and Holdout B3 zero-ctx readings overlapped!"

    # Save frozen Pass 0 leak guard (21k selected Val source sentences + B3 zero-ctx Val readings + warm-up prior)
    guard_payload = {
        "official_benchmarks": bench_counts,
        "dev_counts": dev_counts,
        "holdout_counts": hold_counts,
        "val_source_sentences": list(dict.fromkeys(dev_srcs + hold_srcs)),
        "val_b3_readings": sorted(dev_b3_rds | hold_b3_rds),
        "warmup_prior": {rd: dict(cnt) for rd, cnt in corpus_prior.items() if sum(cnt.values()) >= 4},
    }
    guard_path = output_dir / "pass0_leak_guard.json"
    guard_path.write_text(json.dumps(guard_payload, ensure_ascii=False), encoding="utf-8")

    if hf_upload_repo:
        from huggingface_hub import HfApi

        api = HfApi()
        api.upload_folder(
            folder_path=str(val_dir),
            path_in_repo="stage2_k16_val",
            repo_id=hf_upload_repo,
            repo_type="dataset",
            commit_message=f"Upload v4.1 Dev Selection Val ({sum(dev_counts.values())} rows)",
        )
        api.upload_folder(
            folder_path=str(hold_dir),
            path_in_repo="stage2_k16_holdout",
            repo_id=hf_upload_repo,
            repo_type="dataset",
            commit_message=f"Upload v4.1 Untouched Holdout Val ({sum(hold_counts.values())} rows)",
        )

    elapsed = time.monotonic() - t0
    LOGGER.info(
        "[pass0] COMPLETE in %.1fs | dev=%d %s | holdout=%d %s | frozen_val_sources=%d | frozen_val_b3_rds=%d",
        elapsed,
        sum(dev_counts.values()),
        dev_counts,
        sum(hold_counts.values()),
        hold_counts,
        len(guard_payload["val_source_sentences"]),
        len(guard_payload["val_b3_readings"]),
    )
    return guard_payload


# ==============================================================================
# PASS 1: Streaming Stage 1.5 (35M Chunks / ~4.0B Tokens + uint16 Pre-Tokenization)
# ==============================================================================
def run_pass1_stage1_5(
    *,
    output_dir: Path,
    scale: float,
    seed: int,
    jmdict_gz: Path,
    wiktionary_gz: Path,
    wordnet_db: Path,
    corpus_files: Sequence[Path],
    skip_hf_streaming: bool,
    hf_upload_repo: str | None,
    upload_every_shards: int = 10,
    prune_after_upload: bool = True,
) -> dict[str, Any]:
    t0 = time.monotonic()
    rng = random.Random(seed + 101)
    guard_path = output_dir / "pass0_leak_guard.json"
    if not guard_path.is_file():
        raise FileNotFoundError(f"Run --pass val first! Missing {guard_path}")
    guard = json.loads(guard_path.read_text(encoding="utf-8"))

    bench_texts, _ = _extract_official_benchmark_texts()
    leak_filter = FastAhoLeakFilter(bench_texts + guard["val_source_sentences"])
    LOGGER.info("[pass1] FastAhoLeakFilter ready over %d strings", len(leak_filter))

    from sudachipy import Dictionary, SplitMode

    sudachi_tok = Dictionary().tokenizer()
    split_mode = SplitMode.C

    modern_words, jmdict_homophones, _, _ = load_jmdict_lexicon(jmdict_gz)
    a1_target = max(100, int(220_000 * scale))
    a2_target = max(50, int(80_000 * scale))
    a3_target = max(200, int(4_500_000 * scale))
    a4_target = max(400, int(10_500_000 * scale))
    a5_target = max(600, int(17_350_000 * scale))
    a6_target = max(150, int(2_350_000 * scale))
    shard_size = 200_000 if scale >= 0.25 else max(1000, int(200_000 * scale))

    wikt_texts, wikt_homo_defs = extract_wiktionary_semantic(
        wiktionary_gz, modern_words, leak_filter, sudachi_tok, split_mode, max_texts=a1_target
    )
    wn_texts, _ = extract_filtered_wordnet_semantic(
        wordnet_db, modern_words, leak_filter, sudachi_tok, split_mode, max_texts=a2_target
    )

    # Fast Rust Aho-Corasick homophone detector for A4 (500k chunks/sec!)
    import ahocorasick_rs

    homo_surfaces = sorted(
        {
            s
            for ks in jmdict_homophones.values()
            for s in ks
            if len(s) >= 2 and _KANJI_RE.search(s)
        }
        | {
            s
            for dm in wikt_homo_defs.values()
            if len(dm) >= 2
            for s in dm
            if len(s) >= 2 and _KANJI_RE.search(s)
        }
    )
    homo_ac = ahocorasick_rs.AhoCorasick(homo_surfaces)
    LOGGER.info("[pass1] Homophone Aho-Corasick matcher ready: %d surfaces", len(homo_surfaces))

    # Load XSmall (16k) & Small (32k) Nazuna tokenizers for uint16 pre-tokenization (V4-C2)
    tok_xsmall, tok_small = _load_or_cache_nazuna_tokenizers(output_dir / "_tok_cache")

    s15_txt_dir = output_dir / "stage1_5_semantic"
    s15_xs_dir = output_dir / "stage1_5_tokens_xsmall"
    s15_sm_dir = output_dir / "stage1_5_tokens_small"
    for d in (s15_txt_dir, s15_xs_dir, s15_sm_dir):
        d.mkdir(parents=True, exist_ok=True)

    api = None
    if hf_upload_repo:
        from huggingface_hub import HfApi

        api = HfApi()

    seen_hashes: set[int] = set()
    counts: Counter[str] = Counter()
    buf_rows: list[dict[str, str]] = []
    shard_idx = 0
    total_docs = 0
    total_toks_xs = 0
    total_toks_sm = 0
    staged_upload: list[str] = []
    staged_text_upload: list[str] = []
    keep_local = {"shard_000.parquet", "shard_001.parquet"}
    # Upload first 5 raw text shards (1.0M docs for inspection & imatrix_calib) + ALL 175 uint16 shards
    # for XSmall & Small! Avoids ~9.5 GB redundant text upload on home uplink while keeping 100% of 4.0B tokens.
    max_text_upload_shards = 5 if scale >= 0.25 else 9999
    upload_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    pending_upload_fut: concurrent.futures.Future[None] | None = None

    def _submit_upload_batch(tok_batch: list[str], txt_batch: list[str]) -> None:
        nonlocal pending_upload_fut
        if not hf_upload_repo or (not tok_batch and not txt_batch):
            return
        if pending_upload_fut is not None:
            pending_upload_fut.result()

        def _do_upload() -> None:
            if txt_batch:
                _upload_and_maybe_prune(
                    api,
                    hf_upload_repo,
                    s15_txt_dir,
                    "stage1_5_semantic",
                    txt_batch,
                    f"Upload v4.1 stage1_5_semantic sample/calib shards ({txt_batch[0]}..{txt_batch[-1]})",
                    prune_after_upload=prune_after_upload,
                    keep_local_names=keep_local,
                )
            for d_loc, sub in (
                (s15_xs_dir, "stage1_5_tokens_xsmall"),
                (s15_sm_dir, "stage1_5_tokens_small"),
            ):
                _upload_and_maybe_prune(
                    api,
                    hf_upload_repo,
                    d_loc,
                    sub,
                    tok_batch,
                    f"Upload v4.1 {sub} batch ({tok_batch[0]}..{tok_batch[-1]})",
                    prune_after_upload=prune_after_upload,
                    keep_local_names=keep_local,
                )

        pending_upload_fut = upload_executor.submit(_do_upload)

    def _flush_shard(force: bool = False) -> None:
        nonlocal shard_idx, total_docs, total_toks_xs, total_toks_sm
        if not buf_rows or (not force and len(buf_rows) < shard_size):
            return
        rng.shuffle(buf_rows)
        sname = f"shard_{shard_idx:03d}.parquet"
        if shard_idx < max_text_upload_shards or not hf_upload_repo:
            txt_path = s15_txt_dir / sname
            tmp = txt_path.with_suffix(".parquet.tmp")
            pq.write_table(pa.Table.from_pylist(buf_rows), tmp, compression="zstd")
            tmp.replace(txt_path)
            if shard_idx < max_text_upload_shards:
                staged_text_upload.append(sname)

        texts_only = [r["text"] for r in buf_rows]
        t_xs = _batch_tokenize_to_uint16_parquet(texts_only, tok_xsmall, s15_xs_dir / sname, seq_len=192)
        t_sm = _batch_tokenize_to_uint16_parquet(texts_only, tok_small, s15_sm_dir / sname, seq_len=192)
        total_docs += len(buf_rows)
        total_toks_xs += t_xs
        total_toks_sm += t_sm
        shard_idx += 1
        buf_rows.clear()
        staged_upload.append(sname)

        LOGGER.info(
            "[pass1] Flushed %s | docs=%d | xsmall_toks=%.3fB | small_toks=%.3fB | breakdown=%s",
            sname,
            total_docs,
            total_toks_xs / 1e9,
            total_toks_sm / 1e9,
            dict(counts),
        )
        if hf_upload_repo and len(staged_upload) >= upload_every_shards:
            _submit_upload_batch(list(staged_upload), list(staged_text_upload))
            staged_upload.clear()
            staged_text_upload.clear()

    def _add_doc(text: str, source: str) -> bool:
        if source not in ("wiktionary_semantic", "wordnet_clean") and _SPACE_LIST_CHUNK_RE.search(text):
            return False
        if leak_filter.is_leaked(text):
            return False
        h = _hash64(text)
        if h in seen_hashes:
            return False
        seen_hashes.add(h)
        counts[source] += 1
        buf_rows.append({"text": text, "source": source})
        if len(buf_rows) >= shard_size:
            _flush_shard()
        return True

    def _try_style_tag(chunk: str) -> str | None:
        # Cycle through [表記:かな], [表記:硬め], [表記:標準] for balanced A6 coverage
        for st_tag in (STYLE_KANA, STYLE_FORMAL, STYLE_STANDARD):
            canon, rules = canonicalize_text_for_style(chunk, "", "", st_tag)
            if rules and canon == chunk:
                return f"{st_tag}{chunk}"
        canon_std, _ = canonicalize_text_for_style(chunk, "", "", STYLE_STANDARD)
        if canon_std == chunk:
            return f"{STYLE_STANDARD}{chunk}"
        return None

    def _route_prose_chunk(chunk: str, *, allow_a3: bool = False, has_homo: bool | None = None) -> None:
        # Route chunk into A3 / A4 / A6 / A5 respecting exact quotas
        if counts["style_verified_prose"] < a6_target and rng.random() < 0.09:
            tagged = _try_style_tag(chunk)
            if tagged:
                _add_doc(tagged, "style_verified_prose")
                return
        if allow_a3 and counts["wiki_concept_and_para"] < a3_target:
            _add_doc(chunk, "wiki_concept_and_para")
            return
        if counts["homophone_usage"] < a4_target:
            hit_h = has_homo if has_homo is not None else bool(homo_ac.find_matches_as_indexes(chunk))
            if hit_h:
                _add_doc(chunk, "homophone_usage")
                return
        if counts["general_prose_hq"] < a5_target:
            _add_doc(chunk, "general_prose_hq")

    def _s15_all_full() -> bool:
        return (
            counts["wiki_concept_and_para"] >= a3_target
            and counts["homophone_usage"] >= a4_target
            and counts["general_prose_hq"] >= a5_target
            and counts["style_verified_prose"] >= a6_target
        )

    # 1. A1 Wiktionary + A2 WordNet
    for t in wikt_texts:
        _add_doc(t, "wiktionary_semantic")
    for t in wn_texts:
        _add_doc(t, "wordnet_clean")
    del wikt_texts, wn_texts

    # 2. Local OSS single sentences ONLY (lines are shuffled across docs -> NEVER pack together! Zero cross-doc leak)
    local_limit = max(3_000, int(1_500_000 * scale))
    for s in _iter_local_oss_sentences(corpus_files, leak_filter, max_lines=local_limit):
        if _split_bucket(s) != "train":
            continue
        _route_prose_chunk(s)
        if _s15_all_full():
            break

    # 3 & 4. Parallel 6-core Wikipedia + FineWeb2-HQ streaming with 1-shard background prefetch!
    if not skip_hf_streaming and not _s15_all_full():
        leak_all_texts = bench_texts + guard["val_source_sentences"]
        n_workers = min(6, os.cpu_count() or 4)
        with (
            concurrent.futures.ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=_init_pass1_worker,
                initargs=(leak_all_texts, list(modern_words), homo_surfaces),
            ) as cpu_pool,
            concurrent.futures.ThreadPoolExecutor(max_workers=1) as dl_pool,
            tempfile.TemporaryDirectory(prefix="nazuna_v4_p1_dl_") as tmp_dl,
        ):
            # 3. Wikipedia (all 15 shards at full scale, 1 shard at pilot scale)
            n_wiki = 15 if scale >= 0.25 else 1
            wiki_rels = [f"20231101.ja/train-{i:05d}-of-00015.parquet" for i in range(n_wiki)]
            next_fut = dl_pool.submit(_prefetch_shard_download, "wikimedia/wikipedia", wiki_rels[0], tmp_dl)
            for idx_w, rel in enumerate(wiki_rels):
                local_pf = next_fut.result()
                if idx_w + 1 < len(wiki_rels):
                    next_fut = dl_pool.submit(_prefetch_shard_download, "wikimedia/wikipedia", wiki_rels[idx_w + 1], tmp_dl)
                else:
                    next_fut = None
                try:
                    pf = pq.ParquetFile(local_pf)
                    article_batches: list[list[tuple[str, str]]] = []
                    for batch in pf.iter_batches(batch_size=1024, columns=["title", "text"]):
                        article_batches.append(
                            list(zip(batch.column("title").to_pylist(), batch.column("text").to_pylist()))
                        )
                        if len(article_batches) >= n_workers * 2:
                            for res_list in cpu_pool.map(_clean_wiki_batch_worker, article_batches):
                                for kind, ch, has_h in res_list:
                                    if kind == "wiki_def" and counts["wiki_concept_and_para"] < a3_target:
                                        _add_doc(ch, "wiki_concept_and_para")
                                    else:
                                        _route_prose_chunk(ch, allow_a3=True, has_homo=has_h)
                                    if _s15_all_full():
                                        break
                                if _s15_all_full():
                                    break
                            article_batches.clear()
                            if _s15_all_full():
                                break
                    if article_batches and not _s15_all_full():
                        for res_list in cpu_pool.map(_clean_wiki_batch_worker, article_batches):
                            for kind, ch, has_h in res_list:
                                if kind == "wiki_def" and counts["wiki_concept_and_para"] < a3_target:
                                    _add_doc(ch, "wiki_concept_and_para")
                                else:
                                    _route_prose_chunk(ch, allow_a3=True, has_homo=has_h)
                                if _s15_all_full():
                                    break
                            if _s15_all_full():
                                break
                        article_batches.clear()
                finally:
                    local_pf.unlink(missing_ok=True)
                LOGGER.info("[pass1-wiki] finished shard %d/%d | docs=%d", idx_w + 1, n_wiki, total_docs + len(buf_rows))
                if _s15_all_full():
                    if next_fut is not None:
                        try:
                            next_fut.result().unlink(missing_ok=True)
                        except Exception:
                            pass
                    break

            # 4. FineWeb2-HQ (up to 65 shards at full scale, 2 shards at pilot scale; 1-shard background prefetch!)
            if not _s15_all_full():
                n_fw = 65 if scale >= 0.25 else 2
                fw_rels = [f"jpn_Jpan/000_{i:05d}.parquet" for i in range(n_fw)]
                next_fut = dl_pool.submit(_prefetch_shard_download, "epfml/FineWeb2-HQ", fw_rels[0], tmp_dl)
                for idx_f, rel in enumerate(fw_rels):
                    local_pf = next_fut.result()
                    if idx_f + 1 < len(fw_rels):
                        next_fut = dl_pool.submit(_prefetch_shard_download, "epfml/FineWeb2-HQ", fw_rels[idx_f + 1], tmp_dl)
                    else:
                        next_fut = None
                    try:
                        pf = pq.ParquetFile(local_pf)
                        doc_batches: list[list[str]] = []
                        for batch in pf.iter_batches(batch_size=1024, columns=["text"]):
                            doc_batches.append(batch.column("text").to_pylist())
                            if len(doc_batches) >= n_workers * 2:
                                for res_list in cpu_pool.map(_clean_fw2_batch_worker, doc_batches):
                                    for ch, has_h in res_list:
                                        _route_prose_chunk(ch, has_homo=has_h)
                                        if _s15_all_full():
                                            break
                                    if _s15_all_full():
                                        break
                                doc_batches.clear()
                                if _s15_all_full():
                                    break
                        if doc_batches and not _s15_all_full():
                            for res_list in cpu_pool.map(_clean_fw2_batch_worker, doc_batches):
                                for ch, has_h in res_list:
                                    _route_prose_chunk(ch, has_homo=has_h)
                                    if _s15_all_full():
                                        break
                                if _s15_all_full():
                                    break
                            doc_batches.clear()
                    finally:
                        local_pf.unlink(missing_ok=True)
                    LOGGER.info("[pass1-fw2] finished shard %d/%d | docs=%d", idx_f + 1, n_fw, total_docs + len(buf_rows))
                    if _s15_all_full():
                        if next_fut is not None:
                            try:
                                next_fut.result().unlink(missing_ok=True)
                            except Exception:
                                pass
                        break

    _flush_shard(force=True)
    if hf_upload_repo and (staged_upload or staged_text_upload):
        _submit_upload_batch(list(staged_upload), list(staged_text_upload))
        staged_upload.clear()
        staged_text_upload.clear()
    if pending_upload_fut is not None:
        pending_upload_fut.result()
    upload_executor.shutdown(wait=True)

    summary = {
        "total_chunks": total_docs,
        "num_shards": shard_idx,
        "xsmall_total_tokens": total_toks_xs,
        "small_total_tokens": total_toks_sm,
        "avg_xsmall_tokens_per_chunk": round(total_toks_xs / max(1, total_docs), 2),
        "avg_small_tokens_per_chunk": round(total_toks_sm / max(1, total_docs), 2),
        "breakdown": dict(counts),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (output_dir / "pass1_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    LOGGER.info("[pass1] COMPLETE: %s", json.dumps(summary, ensure_ascii=False))
    return summary


# ==============================================================================
# PASS 2: Streaming Stage 2 K=16 (4,000,000 Unique Rows / 160 Shards)
# ==============================================================================
def run_pass2_stage2(
    *,
    output_dir: Path,
    scale: float,
    seed: int,
    jmdict_gz: Path,
    wiktionary_gz: Path,
    wordnet_db: Path,
    corpus_files: Sequence[Path],
    sumire_k16_path: Path,
    kotlin_batch_script: Path,
    skip_hf_streaming: bool,
    hf_upload_repo: str | None,
    upload_every_shards: int = 16,
    prune_after_upload: bool = False,
) -> dict[str, Any]:
    t0 = time.monotonic()
    rng = random.Random(seed + 202)
    guard_path = output_dir / "pass0_leak_guard.json"
    if not guard_path.is_file():
        raise FileNotFoundError(f"Run --pass val first! Missing {guard_path}")
    guard = json.loads(guard_path.read_text(encoding="utf-8"))

    bench_texts, _ = _extract_official_benchmark_texts()
    leak_filter = FastAhoLeakFilter(bench_texts + guard["val_source_sentences"])
    val_b3_rds_forbidden: set[str] = set(guard.get("val_b3_readings", []))
    corpus_prior: dict[str, Counter[str]] = defaultdict(Counter)
    for rd, mp in guard.get("warmup_prior", {}).items():
        corpus_prior[rd].update(mp)

    from sudachipy import Dictionary, SplitMode

    sudachi_tok = Dictionary().tokenizer()
    split_mode = SplitMode.C

    modern_words, jmdict_homophones, _, jmdict_uk_readings = load_jmdict_lexicon(jmdict_gz)
    all_uk_hira = jmdict_uk_readings | AUX_FUNC_HIRAGANA
    _, wikt_homo_defs = extract_wiktionary_semantic(
        wiktionary_gz, modern_words, leak_filter, sudachi_tok, split_mode, max_texts=2000
    )
    _, wn_surface_synsets = extract_filtered_wordnet_semantic(
        wordnet_db, modern_words, leak_filter, sudachi_tok, split_mode, max_texts=2000
    )
    unified_homo: dict[str, set[str]] = defaultdict(set)
    for r, ks in jmdict_homophones.items():
        unified_homo[r].update(ks)
    for r, dm in wikt_homo_defs.items():
        if len(dm) >= 2:
            unified_homo[r].update(dm.keys())

    # Exact v4.1 targets (4,000,000 total at scale=1.0)
    targets = {
        "sense_contrast_k16": max(200, int(1_000_000 * scale)),
        "homophone_zipf_k16": max(200, int(1_000_000 * scale)),
        "zero_ctx_short_k16": max(80, int(200_000 * scale)),
        "hiragana_guard_k16": max(100, int(450_000 * scale)),
        "general_prose_fresh_k16": max(100, int(500_000 * scale)),
        "sumire_k16_replay": max(100, int(250_000 * scale)),
        "omission_flick_rescue_k16": max(40, int(100_000 * scale)),
        "omission_flick_guard_k16": max(60, int(150_000 * scale)),
        "style_bait_k16": max(40, int(100_000 * scale)),
        "style_orthography_k16": max(80, int(250_000 * scale)),
    }
    tier1_caps = {
        "sense_contrast_k16": int(targets["sense_contrast_k16"] * 0.90),  # 900k / 1.0M
        "homophone_zipf_k16": int(targets["homophone_zipf_k16"] * 0.50),  # 500k / 1.0M
        "zero_ctx_short_k16": targets["zero_ctx_short_k16"],              # 200k / 200k
        "hiragana_guard_k16": int(targets["hiragana_guard_k16"] * (250.0 / 450.0)),  # 250k / 450k
        "omission_flick_rescue_k16": int(targets["omission_flick_rescue_k16"] * 0.50),  # 50k / 100k
        "style_bait_k16": targets["style_bait_k16"],                      # 100k / 100k
    }

    counts: Counter[str] = Counter()
    tier_counts: Counter[int] = Counter()
    rd_cap_b1 = max(20, int(800 * max(scale, 0.05)))
    rd_cap_b2 = max(10, int(120 * max(scale, 0.05)))
    rd_cap_b4 = max(15, int(400 * max(scale, 0.05)))
    rd_counts_b1: Counter[str] = Counter()
    rd_counts_b2: Counter[str] = Counter()
    rd_counts_b4: Counter[str] = Counter()
    seen_b3_rd: Counter[str] = Counter()

    s2_raw_dir = output_dir / "stage2_k16_raw"
    s2_raw_dir.mkdir(parents=True, exist_ok=True)
    shard_size = 25_000 if scale >= 0.25 else max(500, int(25_000 * scale))
    super_flush_size = shard_size * 4
    row_buf: list[dict[str, Any]] = []
    shard_idx = 0
    total_rows = 0
    staged_upload: list[str] = []
    keep_local = {"shard_000.parquet", "shard_001.parquet"}

    api = None
    if hf_upload_repo:
        from huggingface_hub import HfApi

        api = HfApi()

    def _flush_stage2(force: bool = False) -> None:
        nonlocal shard_idx, total_rows
        if not row_buf:
            return
        if not force and len(row_buf) < super_flush_size:
            return
        rng.shuffle(row_buf)
        while len(row_buf) >= shard_size or (force and row_buf):
            take = row_buf[:shard_size]
            del row_buf[:shard_size]
            sname = f"shard_{shard_idx:03d}.parquet"
            out_fp = s2_raw_dir / sname
            tmp = out_fp.with_suffix(".parquet.tmp")
            pq.write_table(pa.Table.from_pylist(take), tmp, compression="zstd")
            tmp.replace(out_fp)
            shard_idx += 1
            total_rows += len(take)
            staged_upload.append(sname)
            if hf_upload_repo and len(staged_upload) >= upload_every_shards:
                _upload_and_maybe_prune(
                    api,
                    hf_upload_repo,
                    s2_raw_dir,
                    "stage2_k16_raw",
                    list(staged_upload),
                    f"Upload v4.1 stage2_k16_raw batch ({staged_upload[0]}..{staged_upload[-1]})",
                    prune_after_upload=prune_after_upload,
                    keep_local_names=keep_local,
                )
                staged_upload.clear()
        LOGGER.info(
            "[pass2] Shards=%d | total_rows=%d | tiers=%s | pillars=%s",
            shard_idx,
            total_rows,
            dict(tier_counts),
            dict(counts),
        )

    def _emit_row(row: dict[str, Any], pillar_key: str) -> None:
        counts[pillar_key] += 1
        tier_counts[int(row["distill_tier"])] += 1
        row_buf.append(row)

    # 1. Load cleansed sumire_k16_replay (up to 250k Tier-2, zero Val/Benchmark leak, zero Val reading overlap)
    if sumire_k16_path.is_file():
        with sumire_k16_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if counts["sumire_k16_replay"] >= targets["sumire_k16_replay"]:
                    break
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                lbl = int(rec.get("label", -1))
                cands = [str(c) for c in rec.get("candidates", [])]
                costs = [float(x) for x in rec.get("viterbi_costs", rec.get("costs", []))]
                rd = str(rec.get("reading", ""))
                left = str(rec.get("left", ""))
                right = str(rec.get("right", ""))
                if lbl < 0 or lbl >= len(cands) or len(cands) < 2 or len(costs) < len(cands):
                    continue
                full_str = f"{left}{cands[lbl]}{right}"
                if _SPAM_KEYWORDS_RE.search(full_str) or leak_filter.is_leaked(full_str):
                    continue
                _emit_row(
                    _make_stage2_row(
                        left=left[:64],
                        right=right[:24],
                        reading=rd,
                        candidates=cands,
                        costs=costs,
                        label=lbl,
                        style=_choose_safe_non_b7_style(cands[lbl], left[:64], right[:24], rng),
                        pillar="sumire_k16_replay",
                        distill_tier=2,
                        is_noisy=bool(rec.get("is_noisy", False)),
                    ),
                    "sumire_k16_replay",
                )
        LOGGER.info("[pass2] Absorbed %d cleansed sumire_k16_replay rows", counts["sumire_k16_replay"])

    # 2. Stream fresh train-split sentences in super-batches of 250,000 sentences
    def _all_fresh_done() -> bool:
        return all(counts[k] >= targets[k] for k in targets if k != "sumire_k16_replay")

    homo_items = [(k, list(v)) for k, v in unified_homo.items()]
    uk_list = list(all_uk_hira)
    k16_lru: dict[str, tuple[list[str], list[float]]] = {}
    b3_rescue_cnt = 0
    b3_protect_cnt = 0
    b3_rescue_target = targets["zero_ctx_short_k16"] // 2
    b3_protect_target = targets["zero_ctx_short_k16"] - b3_rescue_target
    min_prior_total = 20 if scale >= 0.25 else 2

    def _process_sentence_superbatch(
        pool: concurrent.futures.ProcessPoolExecutor,
        sents: list[str],
        batch_id: int,
    ) -> None:
        nonlocal b3_rescue_cnt, b3_protect_cnt
        if not sents:
            return
        chunk_sz = max(500, len(sents) // 12)
        tasks = [(sents[i : i + chunk_sz], seed + batch_id * 997 + i, True) for i in range(0, len(sents), chunk_sz)]
        merged: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
        for sp, pr in pool.map(_mine_sentence_batch_worker, tasks):
            for k, v in sp.items():
                merged[k].extend(v)
            for rd, cnts in pr.items():
                for sf, c in cnts.items():
                    corpus_prior[rd][sf] += c

        # Enforce strict reading disjointness ONLY on context-free B3 zero_ctx_short_k16!
        # Context-dependent pillars use full Japanese vocabulary (all 907 uk + 42.9k homophones)
        # with 100% document/sentence & >=15-char substring isolation from Val!
        merged["b3_zero"] = [
            item for item in merged["b3_zero"]
            if _b3_reading_bucket(item[2]) == "train" and item[2] not in val_b3_rds_forbidden
        ]

        # Prepare noisy jobs for B6 rescue
        noisy_jobs: list[tuple[str, str, str, str, str, int, bool]] = []
        if counts["omission_flick_rescue_k16"] < targets["omission_flick_rescue_k16"]:
            for left, right, rd, gold in merged["b6_omis"]:
                stripped, n_om = strip_kana_modifiers(rd)
                if n_om >= 1 and stripped != rd:
                    noisy_jobs.append((left, right, stripped, rd, gold, n_om, True))
                typo = generate_flick_typo_reading(rd, rng, num_edits=1)
                if typo is not None and typo[0] != rd:
                    noisy_jobs.append((left, right, typo[0], rd, gold, typo[1], False))

        # Batch-convert only missing unique readings via native C++ Sumire K=16
        need_rds: set[str] = set()
        for k, lst in merged.items():
            # Skip already-full pillars to avoid wasted conversions
            if k == "b1_sense" and counts["sense_contrast_k16"] >= targets["sense_contrast_k16"]:
                continue
            if k == "b2_zipf" and counts["homophone_zipf_k16"] >= targets["homophone_zipf_k16"]:
                continue
            if k == "b3_zero" and counts["zero_ctx_short_k16"] >= targets["zero_ctx_short_k16"]:
                continue
            if k == "b4_hira" and counts["hiragana_guard_k16"] >= targets["hiragana_guard_k16"]:
                continue
            if k == "b5_prose" and counts["general_prose_fresh_k16"] >= targets["general_prose_fresh_k16"]:
                continue
            if k == "b6_omis" and counts["omission_flick_guard_k16"] >= targets["omission_flick_guard_k16"]:
                continue
            if k == "b7_bait" and counts["style_bait_k16"] >= targets["style_bait_k16"]:
                continue
            if k == "b7_ortho" and counts["style_orthography_k16"] >= targets["style_orthography_k16"]:
                continue
            for _, _, rd, _ in lst:
                if rd not in k16_lru:
                    need_rds.add(rd)
        for _, _, nrd, _, _, _, _ in noisy_jobs:
            if nrd not in k16_lru:
                need_rds.add(nrd)

        if need_rds:
            conv = _batch_convert_readings_k16(
                sorted(need_rds), kotlin_batch_script=kotlin_batch_script, category="system", threads=6
            )
            if len(k16_lru) > 400_000:
                k16_lru.clear()
            k16_lru.update(conv)

        # Assemble B1 sense_contrast_k16
        for left, right, rd, gold in merged["b1_sense"]:
            if counts["sense_contrast_k16"] >= targets["sense_contrast_k16"]:
                break
            if rd_counts_b1[rd] >= rd_cap_b1:
                continue
            hit = k16_lru.get(rd)
            if not hit or gold not in hit[0] or len(hit[0]) < 2:
                continue
            cands, costs = hit
            dict_alts = unified_homo.get(rd, set())
            gold_syns = wn_surface_synsets.get(gold, set())
            if not any(
                c != gold and (c in dict_alts or (gold_syns and c in wn_surface_synsets and wn_surface_synsets[c].isdisjoint(gold_syns)))
                for c in cands
            ):
                continue
            lc, rc = _clip_non_empty_context(left, right, rng, w_left=0.40, w_bidir=0.40)
            if not _has_min_ctx(lc, rc):
                continue
            dt = 1 if counts["sense_contrast_k16"] < tier1_caps["sense_contrast_k16"] else 2
            _emit_row(_make_stage2_row(left=lc, right=rc, reading=rd, candidates=cands, costs=costs, label=cands.index(gold), style=_choose_safe_non_b7_style(gold, lc, rc, rng), pillar="sense_contrast_k16", distill_tier=dt), "sense_contrast_k16")
            rd_counts_b1[rd] += 1

        # Assemble B2 homophone_zipf_k16
        for left, right, rd, gold in merged["b2_zipf"]:
            if counts["homophone_zipf_k16"] >= targets["homophone_zipf_k16"]:
                break
            if rd_counts_b2[rd] >= rd_cap_b2:
                continue
            hit = k16_lru.get(rd)
            if not hit or gold not in hit[0] or len(hit[0]) < 2:
                continue
            cands, costs = hit
            lc, rc = _clip_non_empty_context(left, right, rng, w_left=0.40, w_bidir=0.40)
            if not _has_min_ctx(lc, rc):
                continue
            dt = 1 if counts["homophone_zipf_k16"] < tier1_caps["homophone_zipf_k16"] else 2
            _emit_row(_make_stage2_row(left=lc, right=rc, reading=rd, candidates=cands, costs=costs, label=cands.index(gold), style=_choose_safe_non_b7_style(gold, lc, rc, rng), pillar="homophone_zipf_k16", distill_tier=dt), "homophone_zipf_k16")
            rd_counts_b2[rd] += 1

        # Assemble B3 zero_ctx_short_k16 (strictly 1 unique row per reading: zero duplicates!)
        for _, _, rd, gold in merged["b3_zero"]:
            if b3_rescue_cnt >= b3_rescue_target and b3_protect_cnt >= b3_protect_target:
                break
            if seen_b3_rd[rd] >= 1:
                continue
            hit = k16_lru.get(rd)
            if not hit or gold not in hit[0] or len(hit[0]) < 2:
                continue
            cands, costs = hit
            lbl = cands.index(gold)
            pri = corpus_prior.get(rd)
            if not pri:
                continue
            tot = sum(pri.values())
            g_cnt = pri.get(gold, 0)
            if tot < min_prior_total or g_cnt <= 0:
                continue
            pg = g_cnt / tot
            if lbl >= 1:
                if b3_rescue_cnt < b3_rescue_target and pg >= 0.80 and g_cnt >= max(4 * pri.get(cands[0], 0), 8):
                    _emit_row(_make_stage2_row(left="", right="", reading=rd, candidates=cands, costs=costs, label=lbl, style=_choose_safe_non_b7_style(gold, "", "", rng), pillar="zero_ctx_short_k16", distill_tier=1, corpus_prior_prob=pg), "zero_ctx_short_k16")
                    b3_rescue_cnt += 1
                    seen_b3_rd[rd] += 1
            elif b3_protect_cnt < b3_protect_target and pg >= 0.65:
                _emit_row(_make_stage2_row(left="", right="", reading=rd, candidates=cands, costs=costs, label=0, style=_choose_safe_non_b7_style(gold, "", "", rng), pillar="zero_ctx_short_k16", distill_tier=1, corpus_prior_prob=pg), "zero_ctx_short_k16")
                b3_protect_cnt += 1
                seen_b3_rd[rd] += 1

        # Assemble B4 hiragana_guard_k16
        for left, right, rd, gold in merged["b4_hira"]:
            if counts["hiragana_guard_k16"] >= targets["hiragana_guard_k16"]:
                break
            if rd_counts_b4[rd] >= rd_cap_b4:
                continue
            if _FURIGANA_LEFT_END_RE.search(left) or _FURIGANA_RIGHT_START_RE.search(right):
                continue
            hit = k16_lru.get(rd)
            if not hit or gold not in hit[0] or len(hit[0]) < 2:
                continue
            cands, costs = hit
            if not any(_KANJI_RE.search(c) for c in cands if c != gold):
                continue
            lc, rc = _clip_non_empty_context(left, right, rng, w_left=0.45, w_bidir=0.40)
            if not _has_min_ctx(lc, rc):
                continue
            dt = 1 if counts["hiragana_guard_k16"] < tier1_caps["hiragana_guard_k16"] else 2
            _emit_row(_make_stage2_row(left=lc, right=rc, reading=rd, candidates=cands, costs=costs, label=cands.index(gold), style=_choose_safe_non_b7_style(gold, lc, rc, rng), pillar="hiragana_guard_k16", distill_tier=dt), "hiragana_guard_k16")
            rd_counts_b4[rd] += 1

        # Assemble B5 fresh general_prose_k16 (Tier-2 7B+3.7B)
        for left, right, rd, gold in merged["b5_prose"]:
            if counts["general_prose_fresh_k16"] >= targets["general_prose_fresh_k16"]:
                break
            hit = k16_lru.get(rd)
            if not hit or gold not in hit[0] or len(hit[0]) < 2:
                continue
            cands, costs = hit
            lc, rc = _clip_non_empty_context(left, right, rng, w_left=0.45, w_bidir=0.40)
            if not _has_min_ctx(lc, rc):
                continue
            _emit_row(_make_stage2_row(left=lc, right=rc, reading=rd, candidates=cands, costs=costs, label=cands.index(gold), style=_choose_safe_non_b7_style(gold, lc, rc, rng), pillar="general_prose_k16", distill_tier=2), "general_prose_fresh_k16")

        # Assemble B6 omission_flick (rescue + guard)
        for left, right, nrd, _ord, gold, ned, is_om in noisy_jobs:
            if counts["omission_flick_rescue_k16"] >= targets["omission_flick_rescue_k16"]:
                break
            hit = k16_lru.get(nrd)
            if not hit or len(hit[0]) < 2:
                continue
            cands, costs = list(hit[0]), list(hit[1])
            if gold not in cands:
                pen = DEFAULT_OMISSION_PENALTY * ned if is_om else rng.uniform(*DEFAULT_FLICK_TYPO_PENALTY_RANGE)
                if len(cands) >= 16:
                    cands[-1], costs[-1] = gold, float(costs[0] + pen)
                else:
                    cands.append(gold)
                    costs.append(float(costs[0] + pen))
            lc, rc = _clip_non_empty_context(left, right, rng, w_left=0.50, w_bidir=0.40)
            if not _has_min_ctx(lc, rc):
                continue
            dt = 1 if counts["omission_flick_rescue_k16"] < tier1_caps["omission_flick_rescue_k16"] else 2
            _emit_row(_make_stage2_row(left=lc, right=rc, reading=nrd, candidates=cands, costs=costs, label=cands.index(gold), style=_choose_safe_non_b7_style(gold, lc, rc, rng), pillar="omission_flick_rescue_k16", distill_tier=dt, is_noisy=True), "omission_flick_rescue_k16")

        for left, right, rd, gold in merged["b6_omis"]:
            if counts["omission_flick_guard_k16"] >= targets["omission_flick_guard_k16"]:
                break
            hit = k16_lru.get(rd)
            if not hit or gold not in hit[0] or len(hit[0]) < 2:
                continue
            cands, costs = hit
            lc, rc = _clip_non_empty_context(left, right, rng, w_left=0.50, w_bidir=0.40)
            if not _has_min_ctx(lc, rc):
                continue
            _emit_row(_make_stage2_row(left=lc, right=rc, reading=rd, candidates=cands, costs=costs, label=cands.index(gold), style=_choose_safe_non_b7_style(gold, lc, rc, rng), pillar="omission_flick_guard_k16", distill_tier=2, is_noisy=False), "omission_flick_guard_k16")

        # Assemble B7 style_bait (Tier-1) + style_orthography (Tier-3, 0 CU)
        for left, right, rd, gold in merged["b7_bait"]:
            if counts["style_bait_k16"] >= targets["style_bait_k16"]:
                break
            hit = k16_lru.get(rd)
            if not hit or gold not in hit[0] or len(hit[0]) < 2:
                continue
            cands, costs = hit
            lc, rc = _clip_non_empty_context(left, right, rng, w_left=0.45, w_bidir=0.45)
            if not _has_min_ctx(lc, rc):
                continue
            lbl = cands.index(gold)
            baits = [s for s in find_style_bait_styles(lc, rc, cands, lbl) if s in (STYLE_KANA, STYLE_FORMAL)]
            if baits:
                _emit_row(_make_stage2_row(left=lc, right=rc, reading=rd, candidates=cands, costs=costs, label=lbl, style=rng.choice(baits), pillar="style_bait_k16", distill_tier=1), "style_bait_k16")

        for left, right, rd, gold in merged["b7_ortho"]:
            if counts["style_orthography_k16"] >= targets["style_orthography_k16"]:
                break
            hit = k16_lru.get(rd)
            if not hit or gold not in hit[0] or len(hit[0]) < 2:
                continue
            cands, costs = hit
            lc, rc = _clip_non_empty_context(left, right, rng, w_left=0.45, w_bidir=0.45)
            if not _has_min_ctx(lc, rc):
                continue
            grp = find_canonical_orthography_group(lc, rc, cands, cands.index(gold))
            if grp is not None:
                choices = list(grp.style_to_cand_idx.items())
                rng.shuffle(choices)
                for st_tag, target_idx in choices:
                    if counts["style_orthography_k16"] >= targets["style_orthography_k16"]:
                        break
                    alts = sorted(i for i in grp.all_variant_indices if i != target_idx)
                    if not alts:
                        continue
                    _emit_row(_make_stage2_row(left=lc, right=rc, reading=rd, candidates=cands, costs=costs, label=target_idx, style=st_tag, pillar="style_orthography_k16", distill_tier=3, style_alt_indices=alts), "style_orthography_k16")

        _flush_stage2()

    super_batch_sz = 180_000 if scale >= 0.25 else max(2_000, int(180_000 * scale))
    sent_buf: list[str] = []
    seen_s2_sents: set[int] = set()
    batch_id = 0

    def _feed_sentence(pool: concurrent.futures.ProcessPoolExecutor, s: str) -> None:
        nonlocal batch_id
        h = _hash64(s)
        if h in seen_s2_sents:
            return
        seen_s2_sents.add(h)
        sent_buf.append(s)
        if len(sent_buf) >= super_batch_sz:
            _process_sentence_superbatch(pool, sent_buf, batch_id)
            sent_buf.clear()
            batch_id += 1
            gc.collect()

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=min(6, os.cpu_count() or 4),
        initializer=_init_span_worker,
        initargs=(homo_items, uk_list),
    ) as pool:
        # 1. Local OSS train sentences (fast)
        for s in _iter_local_oss_sentences(corpus_files, leak_filter, max_lines=max(40_000, int(6_000_000 * scale))):
            if _split_bucket(s) != "train":
                continue
            _feed_sentence(pool, s)
            if _all_fresh_done():
                break

        # 2. Wikipedia train sentences
        if not skip_hf_streaming and not _all_fresh_done():
            n_wiki = 15 if scale >= 0.25 else 1
            for kind, s in _iter_wikipedia_shards_chunks(
                max_shards=n_wiki,
                modern_words=modern_words,
                leak_filter=leak_filter,
                split_filter={"train"},
                multi_sentence=False,
            ):
                if kind == "wiki_sent":
                    _feed_sentence(pool, s)
                if _all_fresh_done():
                    break

        # 3. FineWeb2-HQ train sentences (start at shard 20 to maximize fresh diversity!)
        if not skip_hf_streaming and not _all_fresh_done():
            n_fw = 25 if scale >= 0.25 else 1
            for s in _iter_fineweb2_shards_chunks(
                start_shard=20 if scale >= 0.25 else 0,
                max_shards=n_fw,
                leak_filter=leak_filter,
                split_filter={"train"},
                multi_sentence=False,
            ):
                _feed_sentence(pool, s)
                if _all_fresh_done():
                    break

        if sent_buf and not _all_fresh_done():
            _process_sentence_superbatch(pool, sent_buf, batch_id)
            sent_buf.clear()

    _flush_stage2(force=True)
    if hf_upload_repo and staged_upload:
        _upload_and_maybe_prune(
            api,
            hf_upload_repo,
            s2_raw_dir,
            "stage2_k16_raw",
            list(staged_upload),
            f"Upload final v4.1 stage2_k16_raw batch ({staged_upload[0]}..{staged_upload[-1]})",
            prune_after_upload=prune_after_upload,
            keep_local_names=keep_local,
        )
        staged_upload.clear()

    summary = {
        "total_rows": total_rows,
        "num_shards": shard_idx,
        "tier_counts": {str(k): v for k, v in sorted(tier_counts.items())},
        "pillar_counts": dict(counts),
        "b3_rescue": b3_rescue_cnt,
        "b3_protect": b3_protect_cnt,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (output_dir / "pass2_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    LOGGER.info("[pass2] COMPLETE: %s", json.dumps(summary, ensure_ascii=False))
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Nazuna Semantic-K16 v4.1 streaming 2,000 CU dataset builder.")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--pass", dest="run_pass", choices=("val", "stage1_5", "stage2", "all"), default="all")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=606)
    ap.add_argument("--jmdict-gz", type=Path, default=DEFAULT_JMDICT_GZ)
    ap.add_argument("--wiktionary-gz", type=Path, default=DEFAULT_WIKTIONARY_GZ)
    ap.add_argument("--wordnet-db", type=Path, default=DEFAULT_WORDNET_DB)
    ap.add_argument("--sumire-k16-path", type=Path, default=DEFAULT_SUMIRE_K16_FILE)
    ap.add_argument("--kotlin-batch-script", type=Path, default=DEFAULT_KOTLIN_BATCH_SCRIPT)
    ap.add_argument("--skip-hf-streaming", action="store_true")
    ap.add_argument("--hf-upload-repo", type=str, default=None)
    ap.add_argument("--no-prune-after-upload", action="store_true")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    if args.run_pass in ("val", "all"):
        run_pass0_val(
            output_dir=args.output_dir,
            scale=args.scale,
            seed=args.seed,
            jmdict_gz=args.jmdict_gz,
            wiktionary_gz=args.wiktionary_gz,
            wordnet_db=args.wordnet_db,
            corpus_files=DEFAULT_CORPUS_FILES,
            kotlin_batch_script=args.kotlin_batch_script,
            skip_hf_streaming=args.skip_hf_streaming,
            hf_upload_repo=args.hf_upload_repo,
        )
    if args.run_pass in ("stage1_5", "all"):
        run_pass1_stage1_5(
            output_dir=args.output_dir,
            scale=args.scale,
            seed=args.seed,
            jmdict_gz=args.jmdict_gz,
            wiktionary_gz=args.wiktionary_gz,
            wordnet_db=args.wordnet_db,
            corpus_files=DEFAULT_CORPUS_FILES,
            skip_hf_streaming=args.skip_hf_streaming,
            hf_upload_repo=args.hf_upload_repo,
            prune_after_upload=not args.no_prune_after_upload,
        )
    if args.run_pass in ("stage2", "all"):
        run_pass2_stage2(
            output_dir=args.output_dir,
            scale=args.scale,
            seed=args.seed,
            jmdict_gz=args.jmdict_gz,
            wiktionary_gz=args.wiktionary_gz,
            wordnet_db=args.wordnet_db,
            corpus_files=DEFAULT_CORPUS_FILES,
            sumire_k16_path=args.sumire_k16_path,
            kotlin_batch_script=args.kotlin_batch_script,
            skip_hf_streaming=args.skip_hf_streaming,
            hf_upload_repo=args.hf_upload_repo,
            prune_after_upload=not args.no_prune_after_upload,
        )


if __name__ == "__main__":
    main()
