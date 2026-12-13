"""Phase 1 leak-free benchmark exclusion filter and 150k Sumire hard-negative miner for Nazuna v3.

Implements Draft v4 §4.3 Stage 2 Item 1:
  1. ``StrictBenchmarkExclusionFilter``: NFKC + punctuation-stripped exact match, dense step-1
     8-gram surface & reading match, plus length-indexed 5..7-char short-benchmark substring
     matching across ALL real benchmark schemas (AJIMEE v1/v2 JSON & JSONL, Anthy JSONL,
     Suite D JSONL, CleanSentenceRegressionTest & SuiteDFullRerankerTest Kotlin sources).
  2. ``extract_phase1_prompts``: Single-pass Sudachi prompt extraction with boundary-anchored
     English acronym / ``英字+助数詞`` / ``[A-Z]\\d{1,2}`` reading synthesis and quota-weighted
     bucket sampling across 6 Nazuna v3 strata with zero benchmark leakage.
  3. ``select_hard_negative_150k``: Deduplicates candidate surfaces, supports both positive
     ``viterbi_costs`` and Sumire's negative ``viterbi_scores``, groups by canonical sentence
     to prevent train/val leakage, stratifies both splits at 65% hard / 35% clean, and runs a
     mandatory post-write 0-leak audit.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from python.data.extract_sumire_stage2_prompts import (
    _COLLOQUIAL_OR_IT_RE,
    _KANJI_RE,
    _NUMERAL_COUNTER_RE,
    _PURE_JA_READING_RE,
    int_to_japanese_reading,
    kata_to_hira,
)

_STRIP_PUNCT_RE = re.compile(r"[\s、。・！？「」『』()（）\[\]【】<>《》―—…,\.!?\-\"']+")
_QUOTED_KT_RE = re.compile(r'"([^"\n]{4,160})"')
_HIRA_ONLY_RE = re.compile(r"^[ぁ-んー]+$")
_JA_SCRIPT_RE = re.compile(r"[\u3040-\u30FF\u4E00-\u9FFF]")
_ASCII_RE = re.compile(r"[A-Za-z]")

DEFAULT_ABBREV_TO_READING: dict[str, str] = {
    "AI": "えーあい",
    "IT": "あいてぃー",
    "IP": "あいぴー",
    "IQ": "あいきゅう",
    "PC": "ぴーしー",
    "FC": "えふしー",
    "SNS": "えすえぬえす",
    "API": "えーぴーあい",
    "CPU": "しーぴーゆー",
    "GPU": "じーぴーゆー",
    "URL": "ゆーあーるえる",
    "USB": "ゆーえすびー",
    "HTML": "えいちてぃーえむえる",
    "PDF": "ぴーでぃーえふ",
    "Wi-Fi": "わいふぁい",
    "FOMA": "ふぉーま",
    "MI6": "えむあいしっくす",
    "GPS": "じーぴーえす",
    "DNA": "でぃーえぬえー",
    "RPG": "あーるぴーじー",
    "NHK": "えぬえいちけー",
    "JR": "じぇーあーる",
    "CD": "しーでぃー",
    "DVD": "でぃーぶいでぃー",
    "BGM": "びーじーえむ",
    "NG": "えぬじー",
    "OK": "おーけー",
    "VR": "ぶいあーる",
    "AR": "えーあーる",
    "QR": "きゅーあーる",
    "SD": "えすでぃー",
    "LTE": "えるてぃーいー",
    "5G": "ふぁいぶじー",
    "4K": "ふぉーけー",
    "8K": "えいとけー",
    "HD": "えいちでぃー",
    "FM": "えふえむ",
    "AM": "えーえむ",
    "PR": "ぴーあーる",
    "CM": "しーえむ",
    "SF": "えすえふ",
    "TV": "てぃーびー",
    "Tシャツ": "てぃーしゃつ",
    "AB型": "えーびーがた",
    "PS4": "ぴーえすふぉー",
    "PS5": "ぴーえすふぁいぶ",
    "P波": "ぴーは",
    "S波": "えすは",
}

_LETTER_TO_READING: dict[str, str] = {
    "A": "えー", "B": "びー", "C": "しー", "D": "でぃー", "E": "いー",
    "F": "えふ", "G": "じー", "H": "えいち", "I": "あい", "J": "じぇー",
    "K": "けー", "L": "える", "M": "えむ", "N": "えぬ", "O": "おー",
    "P": "ぴー", "Q": "きゅー", "R": "あーる", "S": "えす", "T": "てぃー",
    "U": "ゆー", "V": "ぶい", "W": "だぶりゅー", "X": "えっくす", "Y": "わい", "Z": "ぜっと",
}
_CLASSIFIER_TO_READING: dict[str, str] = {
    "型": "がた", "級": "きゅう", "線": "せん", "戦": "せん", "杯": "はい", "版": "ばん", "波": "は",
}
_ENGLISH_DIGIT_TO_READING: dict[str, str] = {
    "1": "わん", "2": "つー", "3": "すりー", "4": "ふぉー", "5": "ふぁいぶ",
    "6": "しっくす", "7": "せぶん", "8": "えいと", "9": "ないん", "20": "とぅえんてぃー",
}

_CURATED_ASCII_END = "|".join(
    re.escape(k)
    for k in sorted(DEFAULT_ABBREV_TO_READING, key=len, reverse=True)
    if k[-1].isascii() and k[-1].isalnum()
)
_CURATED_JA_END = "|".join(
    re.escape(k)
    for k in sorted(DEFAULT_ABBREV_TO_READING, key=len, reverse=True)
    if not (k[-1].isascii() and k[-1].isalnum())
)
# Strictly anchored at ASCII alphanumeric boundaries ONLY on ASCII ends so `18K`/`ARAI`/`HTML5`
# are rejected while Japanese-ending compounds (`V型8気筒`, `Tシャツ3枚`, `AB型2人`) match cleanly.
_SAFE_ABBREV_SURFACE_RE = re.compile(
    rf"(?<![A-Za-z0-9])(?:(?:{_CURATED_ASCII_END}|[A-Z](?:20|[1-9]))(?![A-Za-z0-9])|(?:{_CURATED_JA_END}|[A-Z](?:型|級|線|戦|杯|版|波)))"
)


def normalize_for_leak_check(text: str) -> str:
    """NFKC-normalize, lowercase ASCII, and strip whitespace & Japanese/ASCII punctuation."""
    s = unicodedata.normalize("NFKC", text or "").lower()
    return _STRIP_PUNCT_RE.sub("", s)


class StrictBenchmarkExclusionFilter:
    """Zero-leakage exclusion filter using exact, 5..7-char substring, and dense 8-gram matching."""

    def __init__(self, *, ngram_len: int = 8) -> None:
        if ngram_len < 4:
            raise ValueError(f"ngram_len must be >= 4, got {ngram_len}")
        self.ngram_len = ngram_len
        self.exact_surfaces: set[str] = set()
        self.surface_ngrams: set[str] = set()
        self.short_surfaces_by_len: dict[int, set[str]] = defaultdict(set)
        self.exact_readings: set[str] = set()
        self.reading_ngrams: set[str] = set()
        self.short_readings_by_len: dict[int, set[str]] = defaultdict(set)
        self.sources_loaded: list[str] = []

    def add_surface(
        self,
        text: str,
        *,
        allow_short_substring: bool = True,
        allow_exact: bool = True,
    ) -> None:
        norm = normalize_for_leak_check(text)
        if len(norm) < 4:
            return
        if allow_exact:
            self.exact_surfaces.add(norm)
        if len(norm) >= self.ngram_len:
            n = self.ngram_len
            for i in range(len(norm) - n + 1):
                self.surface_ngrams.add(norm[i : i + n])
        elif allow_short_substring and len(norm) >= 5:
            self.short_surfaces_by_len[len(norm)].add(norm)

    def add_reading(
        self,
        reading: str,
        *,
        allow_short_substring: bool = True,
        allow_exact: bool = True,
    ) -> None:
        norm = kata_to_hira(normalize_for_leak_check(reading))
        if len(norm) < 4:
            return
        if allow_exact:
            self.exact_readings.add(norm)
        if len(norm) >= self.ngram_len:
            n = self.ngram_len
            for i in range(len(norm) - n + 1):
                self.reading_ngrams.add(norm[i : i + n])
        elif allow_short_substring and len(norm) >= 5:
            self.short_readings_by_len[len(norm)].add(norm)

    def _entry_count(self) -> int:
        return (
            len(self.exact_surfaces)
            + len(self.surface_ngrams)
            + len(self.exact_readings)
            + len(self.reading_ngrams)
        )

    def load_file(self, path: Path) -> None:
        if not path.is_file():
            return
        file_size = path.stat().st_size
        before = self._entry_count()
        self.sources_loaded.append(str(path))
        suffix = path.suffix.lower()
        if suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                rows = data
            elif isinstance(data, dict):
                rows = (
                    data.get("items")
                    or data.get("evaluation_items")
                    or data.get("data")
                    or data.get("records")
                    or []
                )
            else:
                rows = []
            for row in rows:
                if isinstance(row, dict):
                    self._ingest_record(row)
        elif suffix == ".jsonl":
            with path.open("r", encoding="utf-8") as fh:
                for raw in fh:
                    s = raw.strip()
                    if not s:
                        continue
                    row = json.loads(s)
                    if isinstance(row, dict):
                        self._ingest_record(row)
        elif suffix in (".kt", ".java", ".txt"):
            content = path.read_text(encoding="utf-8")
            if suffix == ".txt":
                for line in content.splitlines():
                    self.add_surface(line)
            else:
                for m in _QUOTED_KT_RE.finditer(content):
                    txt = m.group(1)
                    if _HIRA_ONLY_RE.match(txt):
                        self.add_reading(txt)
                        self.add_surface(txt)
                    elif _JA_SCRIPT_RE.search(txt):
                        self.add_surface(txt)

        if file_size > 0 and self._entry_count() == before:
            raise ValueError(
                f"Benchmark file {path} ({file_size} B) ingested 0 surfaces/readings; "
                "check its schema before proceeding to avoid silent benchmark leakage."
            )

    def _ingest_record(self, row: dict[str, Any]) -> None:
        left = ""
        for lk in ("left", "context_text", "left_context"):
            val = row.get(lk)
            if isinstance(val, str) and val:
                left = val
                # Context fragments only contribute 8-grams (never 5-char wildcard bans like `パソコンの`).
                self.add_surface(val, allow_short_substring=False, allow_exact=False)
                break

        right = ""
        for rk in ("right", "right_context_text", "right_context"):
            val = row.get(rk)
            if isinstance(val, str) and val:
                right = val
                self.add_surface(val, allow_short_substring=False, allow_exact=False)
                break

        is_standalone = not (left or right)

        # Ingest ALL reading fields present (AJIMEE, Anthy, Suite D clean/noisy/target readings).
        # Contextual single-word readings only contribute exact + 8-grams (avoiding 5-char bans like `ありがとう`).
        for rkey in (
            "reading",
            "input_reading",
            "input",
            "raw_input",
            "clean_prefix_reading",
            "target_reading",
            "splitted_input_for_limited_input_length",
        ):
            val = row.get(rkey)
            if isinstance(val, str) and val:
                self.add_reading(val, allow_short_substring=is_standalone)
            elif isinstance(val, list):
                joined = "".join(str(x) for x in val if isinstance(x, str))
                if joined:
                    self.add_reading(joined, allow_short_substring=is_standalone)
                for item in val:
                    if isinstance(item, str) and item:
                        self.add_reading(item, allow_short_substring=False)

        # Full-sentence fields always allow short-substring matching.
        for full_key in ("sentence", "original_text"):
            val = row.get(full_key)
            if isinstance(val, str) and val:
                self.add_surface(val, allow_short_substring=True)

        # Target/surface fields allow short-substring matching on standalone items and full composed sentences.
        targets: list[str] = []
        for skey in (
            "target",
            "gold",
            "output",
            "expected",
            "expected_output",
            "acceptable_answers",
            "expected_surfaces",
            "acceptable_surfaces",
            "homophone_traps",
        ):
            val = row.get(skey)
            if isinstance(val, str) and val:
                targets.append(val)
            elif isinstance(val, list):
                targets.extend(str(x) for x in val if isinstance(x, str) and x)

        cands = row.get("candidates")
        if isinstance(cands, list) and cands:
            lbl = row.get("label")
            if isinstance(lbl, int) and not isinstance(lbl, bool) and 0 <= lbl < len(cands):
                targets.append(str(cands[lbl]))

        for t in targets:
            self.add_surface(t, allow_short_substring=is_standalone)
            if left or right:
                self.add_surface(f"{left}{t}{right}", allow_short_substring=True)

    @classmethod
    def from_paths(
        cls,
        paths: Sequence[Path],
        *,
        ngram_len: int = 8,
    ) -> StrictBenchmarkExclusionFilter:
        flt = cls(ngram_len=ngram_len)
        for p in paths:
            flt.load_file(Path(p))
        return flt

    def is_contaminated(self, surface: str, reading: str = "") -> bool:
        norm_s = normalize_for_leak_check(surface)
        if norm_s:
            if norm_s in self.exact_surfaces:
                return True
            if len(norm_s) >= self.ngram_len:
                n = self.ngram_len
                for i in range(len(norm_s) - n + 1):
                    if norm_s[i : i + n] in self.surface_ngrams:
                        return True
            for slen, short_set in self.short_surfaces_by_len.items():
                if len(norm_s) >= slen:
                    for i in range(len(norm_s) - slen + 1):
                        if norm_s[i : i + slen] in short_set:
                            return True

        if reading:
            norm_r = kata_to_hira(normalize_for_leak_check(reading))
            if norm_r:
                if norm_r in self.exact_readings:
                    return True
                if len(norm_r) >= self.ngram_len:
                    n = self.ngram_len
                    for i in range(len(norm_r) - n + 1):
                        if norm_r[i : i + n] in self.reading_ngrams:
                            return True
                for slen, short_set in self.short_readings_by_len.items():
                    if len(norm_r) >= slen:
                        for i in range(len(norm_r) - slen + 1):
                            if norm_r[i : i + slen] in short_set:
                                return True
        return False

    def is_record_contaminated(self, rec: dict[str, Any]) -> bool:
        left = str(rec.get("left") or "")
        right = str(rec.get("right") or "")
        reading = str(rec.get("reading") or "")
        target = str(rec.get("target") or "")
        cands = rec.get("candidates")
        if not target and isinstance(cands, list):
            lbl = rec.get("label")
            if isinstance(lbl, int) and not isinstance(lbl, bool) and 0 <= lbl < len(cands):
                target = str(cands[lbl] or "")
        full = f"{left}{target}{right}"
        if self.is_contaminated(full, reading):
            return True
        for seg in (target, left, right):
            if seg and self.is_contaminated(seg, ""):
                return True
        if isinstance(cands, list):
            for c in cands:
                cs = str(c or "")
                if cs and self.is_contaminated(cs, ""):
                    return True
                if cs and (left or right) and self.is_contaminated(f"{left}{cs}{right}", ""):
                    return True
        return False

    def audit_jsonl(self, jsonl_path: Path) -> dict[str, Any]:
        total = 0
        leaks = 0
        samples: list[str] = []
        with jsonl_path.open("r", encoding="utf-8") as fh:
            for raw in fh:
                s = raw.strip()
                if not s:
                    continue
                total += 1
                rec = json.loads(s)
                if self.is_record_contaminated(rec):
                    leaks += 1
                    if len(samples) < 5:
                        cands = rec.get("candidates")
                        lbl = rec.get("label")
                        tgt = rec.get("target") or (
                            cands[lbl]
                            if isinstance(cands, list)
                            and isinstance(lbl, int)
                            and not isinstance(lbl, bool)
                            and 0 <= lbl < len(cands)
                            else ""
                        )
                        samples.append(f"{rec.get('left', '')}|{tgt}|{rec.get('right', '')}")
        return {"path": str(jsonl_path), "total": total, "leak_count": leaks, "leak_samples": samples}

    def stats(self) -> dict[str, int]:
        return {
            "sources_loaded": len(self.sources_loaded),
            "exact_surfaces": len(self.exact_surfaces),
            "surface_ngrams": len(self.surface_ngrams),
            "short_surfaces": sum(len(v) for v in self.short_surfaces_by_len.values()),
            "exact_readings": len(self.exact_readings),
            "reading_ngrams": len(self.reading_ngrams),
            "short_readings": sum(len(v) for v in self.short_readings_by_len.values()),
        }


def _abbrev_token_to_reading(token: str) -> str | None:
    """Translate an exact bounded acronym, ``[A-Z]+classifier``, or ``[A-Z]+digit`` into IME hiragana."""
    if token in DEFAULT_ABBREV_TO_READING:
        return DEFAULT_ABBREV_TO_READING[token]
    if len(token) == 2 and token[0] in _LETTER_TO_READING and token[1] in _CLASSIFIER_TO_READING:
        return _LETTER_TO_READING[token[0]] + _CLASSIFIER_TO_READING[token[1]]
    if len(token) >= 2 and token[0] in _LETTER_TO_READING and token[1:] in _ENGLISH_DIGIT_TO_READING:
        return _LETTER_TO_READING[token[0]] + _ENGLISH_DIGIT_TO_READING[token[1:]]
    return None


def morphemes_to_ime_reading_with_abbrevs(morphemes: Sequence[Any]) -> str | None:
    """Convert Sudachi morphemes directly to IME hiragana (single-pass, preserving noun+suffix POS).

    Handles curated acronyms (``AI``, ``SNS``, ``Wi-Fi``, ``5G``, ``MI6``, ``Tシャツ``),
    ``[A-Z](型|級|線|戦|杯|版|波)`` (``V型``, ``T級``, ``X線``), and ``[A-Z]\\d{1,2}`` (``F1``, ``A4``,
    ``V8``, ``G20``) directly on morpheme spans without splicing hiragana into raw text.
    """
    out: list[str] = []
    n = len(morphemes)
    i = 0
    day_map = {
        1: "ついたち", 2: "ふつか", 3: "みっか", 4: "よっか", 5: "いつか",
        6: "むいか", 7: "なのか", 8: "ようか", 9: "ここのか", 10: "とおか",
    }

    while i < n:
        surf = morphemes[i].surface()

        # Check multi-morpheme bounded acronym spans first (e.g., `Wi` + `-` + `Fi`, `V` + `型`,
        # `5` + `G`, `T` + `シャツ`, `MI` + `6`, `AB` + `型`, `PS` + `5`).
        prev_surf = morphemes[i - 1].surface() if i > 0 else ""
        prev_is_alnum = bool(prev_surf and prev_surf[-1].isascii() and prev_surf[-1].isalnum())
        if _ASCII_RE.search(surf) or (surf.isascii() and surf.isdigit()):
            matched = False
            if not prev_is_alnum:
                for span_len in (3, 2, 1):
                    if i + span_len > n:
                        continue
                    cand_text = "".join(morphemes[j].surface() for j in range(i, i + span_len))
                    rdg = _abbrev_token_to_reading(cand_text)
                    if rdg is None:
                        continue
                    # Enforce trailing ASCII boundary ONLY when the matched abbreviation itself ends
                    # in an ASCII alphanumeric char (so `V型8気筒`, `Tシャツ3枚`, `AB型2人` match cleanly).
                    if cand_text[-1].isascii() and cand_text[-1].isalnum():
                        next_surf = morphemes[i + span_len].surface() if i + span_len < n else ""
                        if next_surf and next_surf[0].isascii() and next_surf[0].isalnum():
                            continue
                    out.append(rdg)
                    i += span_len
                    matched = True
                    break
            if matched:
                continue

        # Pure ASCII digits (non-acronym) -> natural Japanese numeral reading.
        if surf.isascii() and surf.isdigit():
            val = int(surf)
            if i + 1 < n and morphemes[i + 1].surface() == "日" and 1 <= val <= 10:
                out.append(day_map[val])
                i += 2
                continue
            next_r = kata_to_hira(morphemes[i + 1].reading_form()) if i + 1 < n else ""
            r = int_to_japanese_reading(val, next_r)
            if not r:
                return None
            out.append(r)
            i += 1
            continue

        # Handle Sudachi SplitMode.C compound-merged abbreviations (`QRコード`, `IPアドレス`,
        # `USBメモリ`, `JR九州`, `X線写真`) by splitting into SplitMode.A sub-morphemes.
        if _ASCII_RE.search(surf):
            if not prev_is_alnum and hasattr(morphemes[i], "split"):
                from sudachipy import SplitMode

                sub_ms = list(morphemes[i].split(SplitMode.A))
                if len(sub_ms) > 1:
                    last_sub = sub_ms[-1].surface()
                    next_surf = morphemes[i + 1].surface() if i + 1 < n else ""
                    trailing_alnum_clash = (
                        bool(last_sub and last_sub[-1].isascii() and last_sub[-1].isalnum())
                        and bool(next_surf and next_surf[0].isascii() and next_surf[0].isalnum())
                    )
                    if not trailing_alnum_clash:
                        sub_rdg = morphemes_to_ime_reading_with_abbrevs(sub_ms)
                        if sub_rdg is not None:
                            out.append(sub_rdg)
                            i += 1
                            continue
            return None

        rf = morphemes[i].reading_form()
        if not rf:
            return None
        if surf in ("、", "。", "？", "！", "・"):
            out.append(surf)
        else:
            out.append(kata_to_hira(rf))
        i += 1

    joined = "".join(out)
    if not _PURE_JA_READING_RE.match(joined):
        return None
    return joined


def _is_safe_morpheme_cut(morphemes: Sequence[Any], cut: int) -> bool:
    """Reject cuts that slice inside multi-morpheme tokens (`HTML|5`, `5|G`, `V|型`, `1|日`)."""
    if cut <= 0 or cut >= len(morphemes):
        return False
    prev = morphemes[cut - 1].surface()
    nxt = morphemes[cut].surface()
    if not prev or not nxt:
        return False
    if prev[-1].isascii() and prev[-1].isalnum() and nxt[0].isascii() and nxt[0].isalnum():
        return False
    if prev in _LETTER_TO_READING and nxt in _CLASSIFIER_TO_READING:
        return False
    if prev.isascii() and prev.isdigit() and nxt == "日":
        return False
    return True


def _pick_safe_cut(morphemes: Sequence[Any], lo: int, hi: int, rng: random.Random) -> int | None:
    valid = [k for k in range(lo, hi + 1) if _is_safe_morpheme_cut(morphemes, k)]
    return rng.choice(valid) if valid else None


def _create_sudachi_tokenizer():
    from sudachipy import Dictionary

    dic = Dictionary()
    return dic.tokenizer() if hasattr(dic, "tokenizer") else dic.create()


def extract_phase1_prompts(
    corpus_paths: Sequence[Path],
    exclusion_filter: StrictBenchmarkExclusionFilter,
    output_path: Path,
    *,
    target_total: int = 400_000,
    max_scan_lines: int = 2_000_000,
    seed: int = 606,
) -> dict[str, Any]:
    """Extract stratified, benchmark-clean Japanese IME prompts across 6 Nazuna v3 buckets."""
    from sudachipy import SplitMode

    rng = random.Random(seed)
    sudachi = _create_sudachi_tokenizer()

    quotas = {
        "prose_left_ctx": int(target_total * 0.28),
        "prose_zero_ctx": int(target_total * 0.20),
        "spm_fim_bidir": int(target_total * 0.16),
        "spm_fim_zero_left": int(target_total * 0.08),
        "numeral_abbrev": int(target_total * 0.12),
        "colloquial_business_it": target_total
        - (
            int(target_total * 0.28)
            + int(target_total * 0.20)
            + int(target_total * 0.16)
            + int(target_total * 0.08)
            + int(target_total * 0.12)
        ),
    }
    buckets: dict[str, list[dict[str, str]]] = {k: [] for k in quotas}
    seen_keys: set[str] = set()
    contaminated_skipped = 0
    scanned = 0

    for corpus_path in corpus_paths:
        if not corpus_path.is_file():
            continue
        with corpus_path.open("r", encoding="utf-8") as fh:
            for raw in fh:
                if scanned >= max_scan_lines or all(len(buckets[k]) >= quotas[k] for k in quotas):
                    break
                scanned += 1
                line = raw.strip()
                if not (8 <= len(line) <= 48):
                    continue
                if not _KANJI_RE.search(line):
                    continue
                if any(ch in line for ch in "「」『』()（）[]【】<>《》/\\@#*_~=|\"'"):
                    continue
                if exclusion_filter.is_contaminated(line):
                    contaminated_skipped += 1
                    continue

                has_safe_abbr = bool(_SAFE_ABBREV_SURFACE_RE.search(line))
                has_num_or_abbr = bool(_NUMERAL_COUNTER_RE.search(line) or has_safe_abbr)
                if _ASCII_RE.search(line) and not has_safe_abbr:
                    continue

                # Prioritize rare high-leverage buckets, otherwise sample proportionally to remaining quota.
                bucket: str | None = None
                if len(buckets["numeral_abbrev"]) < quotas["numeral_abbrev"] and has_num_or_abbr:
                    bucket = "numeral_abbrev"
                elif (
                    len(buckets["colloquial_business_it"]) < quotas["colloquial_business_it"]
                    and len(line) >= 12
                    and _COLLOQUIAL_OR_IT_RE.search(line)
                ):
                    bucket = "colloquial_business_it"
                else:
                    eligible: list[tuple[str, int]] = []
                    for bname, min_len in (
                        ("spm_fim_zero_left", 14),
                        ("spm_fim_bidir", 16),
                        ("prose_left_ctx", 14),
                        ("prose_zero_ctx", 8),
                    ):
                        rem = quotas[bname] - len(buckets[bname])
                        if rem > 0 and len(line) >= min_len:
                            eligible.append((bname, rem))
                    if eligible:
                        total_w = sum(w for _, w in eligible)
                        pick = rng.randrange(total_w)
                        acc = 0
                        for bname, w in eligible:
                            acc += w
                            if pick < acc:
                                bucket = bname
                                break

                if bucket is None:
                    continue

                # Single Sudachi pass over `line`; slice morphemes directly for target reading.
                morphemes = list(sudachi.tokenize(line, SplitMode.C))
                if len(morphemes) < 3:
                    continue

                left = ""
                right = ""
                target_ms = morphemes
                if bucket == "spm_fim_zero_left":
                    cut = _pick_safe_cut(morphemes, 1, max(1, min(len(morphemes) - 1, len(morphemes) // 2 + 1)), rng)
                    if cut is None:
                        continue
                    target_ms = morphemes[:cut]
                    right = "".join(m.surface() for m in morphemes[cut:])
                elif bucket == "spm_fim_bidir":
                    if len(morphemes) < 5:
                        continue
                    i1 = _pick_safe_cut(morphemes, 1, max(1, len(morphemes) // 3), rng)
                    if i1 is None:
                        continue
                    i2 = _pick_safe_cut(morphemes, min(len(morphemes) - 1, i1 + 2), len(morphemes) - 1, rng)
                    if i2 is None or i2 <= i1:
                        continue
                    left = "".join(m.surface() for m in morphemes[:i1])
                    target_ms = morphemes[i1:i2]
                    right = "".join(m.surface() for m in morphemes[i2:])
                elif bucket == "prose_left_ctx":
                    i1 = _pick_safe_cut(morphemes, 1, max(1, len(morphemes) // 2), rng)
                    if i1 is None:
                        continue
                    left = "".join(m.surface() for m in morphemes[:i1])
                    target_ms = morphemes[i1:]
                elif bucket == "colloquial_business_it" and len(morphemes) >= 6 and rng.random() < 0.35:
                    i1 = _pick_safe_cut(morphemes, 1, max(1, len(morphemes) // 2), rng)
                    if i1 is not None:
                        left = "".join(m.surface() for m in morphemes[:i1])
                        target_ms = morphemes[i1:]

                target = "".join(m.surface() for m in target_ms)
                if not (4 <= len(target) <= 36) or not _KANJI_RE.search(target):
                    continue
                reading = morphemes_to_ime_reading_with_abbrevs(target_ms)
                if not reading or not (4 <= len(reading) <= 44):
                    continue

                rec = {
                    "left": left,
                    "right": right,
                    "reading": reading,
                    "target": target,
                    "bucket": bucket,
                }
                if exclusion_filter.is_record_contaminated(rec):
                    contaminated_skipped += 1
                    continue

                key = f"{left}\t{reading}\t{target}\t{right}"
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                buckets[bucket].append(rec)

    all_rows: list[dict[str, str]] = []
    for rows in buckets.values():
        all_rows.extend(rows)
    rng.shuffle(all_rows)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "output_path": str(output_path),
        "scanned_lines": scanned,
        "contaminated_skipped": contaminated_skipped,
        "total_extracted": len(all_rows),
        "bucket_counts": {k: len(v) for k, v in buckets.items()},
        "filter_stats": exclusion_filter.stats(),
    }


@dataclass(frozen=True)
class HardNegativeConfig:
    """Selection targets for Phase 1 active hard-negative mining (Draft v4 §4.3)."""

    target_train_records: int = 150_000
    target_val_records: int = 2_000
    hard_ratio: float = 0.65
    hard_viterbi_margin: int = 1800
    max_candidates: int = 10
    seed: int = 606


def _extract_viterbi_costs(rec: dict[str, Any], n: int) -> list[float] | None:
    """Return positive Viterbi costs (lower = better) from either ``viterbi_costs`` or ``viterbi_scores``."""
    for key, negate in (
        ("viterbi_costs", False),
        ("candidate_costs", False),
        ("costs", False),
        ("viterbi_scores", True),
    ):
        raw = rec.get(key)
        if not isinstance(raw, list) or len(raw) != n:
            continue
        out: list[float] = []
        valid = True
        for x in raw:
            if isinstance(x, bool) or not isinstance(x, (int, float)):
                valid = False
                break
            fv = float(x)
            if not math.isfinite(fv):
                valid = False
                break
            out.append(-fv if negate else fv)
        if valid:
            return out
    return None


def is_hard_negative_record(
    rec: dict[str, Any],
    *,
    hard_viterbi_margin: int = 1800,
) -> bool:
    """Return True if Sumire Rank #1 missed gold OR competing Viterbi margin is tight."""
    cands = rec.get("candidates") or []
    lbl = rec.get("label")
    if (
        not isinstance(cands, list)
        or len(cands) < 2
        or not isinstance(lbl, int)
        or isinstance(lbl, bool)
        or not (0 <= lbl < len(cands))
    ):
        return False
    if lbl != 0:
        return True
    vits = _extract_viterbi_costs(rec, len(cands))
    if vits is not None:
        gold_vit = vits[lbl]
        competing = [v for i, v in enumerate(vits) if i != lbl]
        if competing and (min(competing) - gold_vit) <= float(hard_viterbi_margin):
            return True
    return False


def _normalize_candidate_record(rec: dict[str, Any], max_candidates: int) -> dict[str, Any] | None:
    """Strip empty/duplicate candidates, validate gold identity, and preserve both costs & scores."""
    if max_candidates < 2:
        raise ValueError(f"max_candidates must be >= 2, got {max_candidates}")
    raw_cands = rec.get("candidates")
    if not isinstance(raw_cands, list) or len(raw_cands) < 2:
        return None
    lbl = rec.get("label")
    target = str(rec.get("target") or "").strip()
    if isinstance(lbl, bool):
        return None
    if isinstance(lbl, int) and 0 <= lbl < len(raw_cands):
        gold_surface = str(raw_cands[lbl] or "").strip()
        if not gold_surface:
            return None
        if target and target != gold_surface:
            return None
    elif target:
        gold_surface = target
    else:
        return None

    raw_costs = _extract_viterbi_costs(rec, len(raw_cands))

    # Deduplicate surfaces keeping first occurrence (or lowest cost if costs exist); drop blanks.
    best_by_surf: dict[str, tuple[int, float | None]] = {}
    order: list[str] = []
    for idx, c in enumerate(raw_cands):
        surf = str(c or "").strip()
        if not surf:
            continue
        cost_i = raw_costs[idx] if raw_costs is not None else None
        if surf not in best_by_surf:
            best_by_surf[surf] = (idx, cost_i)
            order.append(surf)
        elif cost_i is not None:
            prev_idx, prev_cost = best_by_surf[surf]
            if prev_cost is None or cost_i < prev_cost:
                best_by_surf[surf] = (prev_idx, cost_i)

    if gold_surface not in best_by_surf or len(order) < 2:
        return None

    gold_idx = order.index(gold_surface)
    selected_surfs = order[:max_candidates]
    if gold_idx >= max_candidates:
        selected_surfs[-1] = gold_surface
    new_lbl = selected_surfs.index(gold_surface)

    cleaned: dict[str, Any] = {
        "left": str(rec.get("left") or ""),
        "right": str(rec.get("right") or ""),
        "reading": str(rec.get("reading") or ""),
        "candidates": selected_surfs,
        "label": new_lbl,
        "bucket": str(rec.get("bucket") or "sumire_nbest"),
    }
    if raw_costs is not None:
        costs = [float(best_by_surf[s][1]) for s in selected_surfs]
        cleaned["viterbi_costs"] = costs
        cleaned["viterbi_scores"] = [-c for c in costs]
    return cleaned


def _sample_stratified(
    hard_items: list[dict[str, Any]],
    clean_items: list[dict[str, Any]],
    target_n: int,
    hard_ratio: float,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], int, int]:
    """Sample ``target_n`` records targeting ``hard_ratio`` and return ``(rows, hard_shortfall, clean_shortfall)``."""
    if target_n <= 0:
        return [], 0, 0
    hard_quota = int(round(target_n * hard_ratio))
    clean_quota = target_n - hard_quota

    chosen_hard = list(hard_items[:hard_quota])
    chosen_clean = list(clean_items[:clean_quota])
    hard_shortfall = max(0, hard_quota - len(chosen_hard))
    clean_shortfall = max(0, clean_quota - len(chosen_clean))

    shortfall = target_n - (len(chosen_hard) + len(chosen_clean))
    if shortfall > 0:
        if len(hard_items) > len(chosen_hard):
            extra = hard_items[len(chosen_hard) : len(chosen_hard) + shortfall]
            chosen_hard.extend(extra)
            shortfall -= len(extra)
        if shortfall > 0 and len(clean_items) > len(chosen_clean):
            chosen_clean.extend(clean_items[len(chosen_clean) : len(chosen_clean) + shortfall])

    out = chosen_hard + chosen_clean
    rng.shuffle(out)
    return out, hard_shortfall, clean_shortfall


def select_hard_negative_150k(
    nbest_paths: Sequence[Path],
    exclusion_filter: StrictBenchmarkExclusionFilter,
    output_dir: Path,
    *,
    cfg: HardNegativeConfig = HardNegativeConfig(),
) -> dict[str, Any]:
    """Build leak-audited, sentence-grouped, stratified 65% hard / 35% clean train & val JSONLs."""
    rng = random.Random(cfg.seed)
    sentence_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_keys: set[str] = set()
    leaks_blocked = 0
    invalid_skipped = 0

    for p in nbest_paths:
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for raw in fh:
                s = raw.strip()
                if not s:
                    continue
                rec = json.loads(s)
                cleaned = _normalize_candidate_record(rec, cfg.max_candidates)
                if cleaned is None:
                    invalid_skipped += 1
                    continue
                if exclusion_filter.is_record_contaminated(cleaned):
                    leaks_blocked += 1
                    continue
                gold = cleaned["candidates"][cleaned["label"]]
                key = f"{cleaned['left']}\t{cleaned['reading']}\t{gold}\t{cleaned['right']}"
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                cleaned["is_hard_negative"] = is_hard_negative_record(
                    cleaned, hard_viterbi_margin=cfg.hard_viterbi_margin
                )
                sent_key = normalize_for_leak_check(f"{cleaned['left']}{gold}{cleaned['right']}")
                sentence_groups[sent_key].append(cleaned)

    # Split sentence groups BEFORE stratifying so the same underlying sentence NEVER spans train & val.
    group_keys = list(sentence_groups.keys())
    rng.shuffle(group_keys)

    total_records = sum(len(sentence_groups[k]) for k in group_keys)
    total_needed = cfg.target_train_records + cfg.target_val_records
    if cfg.target_val_records <= 0 or len(group_keys) < 2:
        val_target = 0
    elif total_records >= total_needed:
        val_target = cfg.target_val_records
    else:
        val_target = min(cfg.target_val_records, max(1, total_records // 10))

    # Partition sentence groups into val vs train: cap each val stratum to half of its available
    # groups so train is never starved, then backfill val to val_target from remaining train groups
    # while keeping >= 1 group in train.
    total_hard_groups = sum(1 for gk in group_keys if any(r["is_hard_negative"] for r in sentence_groups[gk]))
    total_clean_groups = len(group_keys) - total_hard_groups

    val_hard_cap = int(round(val_target * cfg.hard_ratio))
    val_clean_cap = val_target - val_hard_cap
    if len(group_keys) > val_target:
        val_hard_cap = min(val_hard_cap, max(0, total_hard_groups // 2))
        val_clean_cap = min(val_clean_cap, max(0, total_clean_groups // 2))

    val_group_keys: list[str] = []
    train_group_keys: list[str] = []
    val_hard_count = 0
    val_clean_count = 0

    for gk in group_keys:
        grp = sentence_groups[gk]
        grp_has_hard = any(r["is_hard_negative"] for r in grp)
        if (
            val_target > 0
            and len(val_group_keys) < len(group_keys) - 1
            and (
                (grp_has_hard and val_hard_count < val_hard_cap)
                or (not grp_has_hard and val_clean_count < val_clean_cap)
            )
        ):
            val_group_keys.append(gk)
            if grp_has_hard:
                val_hard_count += sum(1 for r in grp if r["is_hard_negative"])
            else:
                val_clean_count += len(grp)
        else:
            train_group_keys.append(gk)

    # Backfill val from train groups if one stratum fell short, keeping >= 1 group for train.
    val_total_rows = sum(len(sentence_groups[gk]) for gk in val_group_keys)
    while val_total_rows < val_target and len(train_group_keys) > 1:
        moved = train_group_keys.pop()
        val_group_keys.append(moved)
        val_total_rows += len(sentence_groups[moved])

    val_hard: list[dict[str, Any]] = []
    val_clean: list[dict[str, Any]] = []
    for gk in val_group_keys:
        for r in sentence_groups[gk]:
            (val_hard if r["is_hard_negative"] else val_clean).append(r)

    train_hard: list[dict[str, Any]] = []
    train_clean: list[dict[str, Any]] = []
    for gk in train_group_keys:
        for r in sentence_groups[gk]:
            (train_hard if r["is_hard_negative"] else train_clean).append(r)

    rng.shuffle(val_hard)
    rng.shuffle(val_clean)
    rng.shuffle(train_hard)
    rng.shuffle(train_clean)

    val_rows, val_hard_sf, val_clean_sf = _sample_stratified(
        val_hard, val_clean, val_target, cfg.hard_ratio, rng
    )
    train_rows, train_hard_sf, train_clean_sf = _sample_stratified(
        train_hard, train_clean, cfg.target_train_records, cfg.hard_ratio, rng
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "phase1_sumire_train_150k.jsonl"
    val_path = output_dir / "phase1_sumire_val_2k.jsonl"

    for path, rows in ((train_path, train_rows), (val_path, val_rows)):
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Independent post-write benchmark leak audit (MUST be strictly 0 leaks!).
    train_audit = exclusion_filter.audit_jsonl(train_path)
    val_audit = exclusion_filter.audit_jsonl(val_path)
    if train_audit["leak_count"] != 0 or val_audit["leak_count"] != 0:
        raise AssertionError(
            f"Benchmark leak detected after mining! train={train_audit}, val={val_audit}"
        )

    # Verify zero canonical-sentence overlap between train and val.
    train_sents = {
        normalize_for_leak_check(f"{r['left']}{r['candidates'][r['label']]}{r['right']}")
        for r in train_rows
    }
    val_sents = {
        normalize_for_leak_check(f"{r['left']}{r['candidates'][r['label']]}{r['right']}")
        for r in val_rows
    }
    train_val_overlap = len(train_sents & val_sents)
    if train_val_overlap != 0:
        raise AssertionError(f"Train/val sentence overlap detected: {train_val_overlap}")

    def _summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        hard_n = sum(1 for r in rows if r.get("is_hard_negative"))
        right_rows = [r for r in rows if r.get("right")]
        l0_r1_n = sum(1 for r in right_rows if not r.get("left"))
        return {
            "count": n,
            "hard_count": hard_n,
            "hard_ratio": round(hard_n / max(1, n), 4),
            "right_context_count": len(right_rows),
            "l0_r1_count": l0_r1_n,
            "l0_r1_share_of_right": round(l0_r1_n / max(1, len(right_rows)), 4),
            "buckets": dict(Counter(str(r.get("bucket", "")) for r in rows)),
        }

    report = {
        "config": asdict(cfg),
        "leaks_blocked": leaks_blocked,
        "invalid_skipped": invalid_skipped,
        "train_val_sentence_overlap": train_val_overlap,
        "available_hard": len(train_hard) + len(val_hard),
        "available_clean": len(train_clean) + len(val_clean),
        "train_hard_shortfall": train_hard_sf,
        "train_clean_shortfall": train_clean_sf,
        "val_hard_shortfall": val_hard_sf,
        "val_clean_shortfall": val_clean_sf,
        "train_path": str(train_path),
        "val_path": str(val_path),
        "train_summary": _summarize(train_rows),
        "val_summary": _summarize(val_rows),
        "train_audit": train_audit,
        "val_audit": val_audit,
        "filter_stats": exclusion_filter.stats(),
    }
    (output_dir / "phase1_mining_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Nazuna v3 Phase 1 leak-free prompt extraction & 150k hard-negative mining."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ext = sub.add_parser(
        "extract-prompts", help="Extract benchmark-clean stratified prompts from Japanese corpora."
    )
    p_ext.add_argument("--corpora", type=Path, nargs="+", required=True)
    p_ext.add_argument("--benchmarks", type=Path, nargs="+", required=True)
    p_ext.add_argument("--output", type=Path, required=True)
    p_ext.add_argument("--target-total", type=int, default=400_000)
    p_ext.add_argument("--max-scan-lines", type=int, default=2_000_000)
    p_ext.add_argument("--seed", type=int, default=606)

    p_mine = sub.add_parser(
        "mine-150k", help="Select 65% hard / 35% clean 150k dataset from Sumire N-best outputs."
    )
    p_mine.add_argument("--nbest-jsonl", type=Path, nargs="+", required=True)
    p_mine.add_argument("--benchmarks", type=Path, nargs="+", required=True)
    p_mine.add_argument("--output-dir", type=Path, required=True)
    p_mine.add_argument("--target-train", type=int, default=150_000)
    p_mine.add_argument("--target-val", type=int, default=2_000)
    p_mine.add_argument("--hard-ratio", type=float, default=0.65)
    p_mine.add_argument("--hard-viterbi-margin", type=int, default=1800)
    p_mine.add_argument("--max-candidates", type=int, default=10)
    p_mine.add_argument("--seed", type=int, default=606)

    args = parser.parse_args(argv)
    flt = StrictBenchmarkExclusionFilter.from_paths(args.benchmarks)
    if args.command == "extract-prompts":
        res = extract_phase1_prompts(
            args.corpora,
            flt,
            args.output,
            target_total=args.target_total,
            max_scan_lines=args.max_scan_lines,
            seed=args.seed,
        )
    else:
        res = select_hard_negative_150k(
            args.nbest_jsonl,
            flt,
            args.output_dir,
            cfg=HardNegativeConfig(
                target_train_records=args.target_train,
                target_val_records=args.target_val,
                hard_ratio=args.hard_ratio,
                hard_viterbi_margin=args.hard_viterbi_margin,
                max_candidates=args.max_candidates,
                seed=args.seed,
            ),
        )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
