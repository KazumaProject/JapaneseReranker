"""Stage 1 FIM data generator with Sudachi (SplitMode.C) and benchmark leak filtering."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sudachipy import Tokenizer

from python.data.converters.base import (
    is_kana_only,
    is_valid_hiragana_reading,
    normalize_reading,
)

MAX_LEFT_CHARS = 64
MAX_RIGHT_CHARS = 32
DEFAULT_MIN_LEAK_MATCH_CHARS = 15

GRANULARITY_SINGLE = "single_morpheme"
GRANULARITY_MULTI = "multi_morpheme"
GRANULARITY_LONG_MULTI = "long_multi_morpheme"
GRANULARITY_KANA = "kana_only"

DEFAULT_GRANULARITY_WEIGHTS: dict[str, float] = {
    GRANULARITY_SINGLE: 0.50,
    GRANULARITY_MULTI: 0.35,
    GRANULARITY_KANA: 0.15,
}

V2_GRANULARITY_WEIGHTS: dict[str, float] = {
    GRANULARITY_SINGLE: 0.35,
    GRANULARITY_MULTI: 0.32,
    GRANULARITY_LONG_MULTI: 0.23,
    GRANULARITY_KANA: 0.10,
}

CONTEXT_BOTH = "both"
CONTEXT_LEFT_ONLY = "left_only"
CONTEXT_NONE = "none"

DEFAULT_CONTEXT_WEIGHTS: dict[str, float] = {
    CONTEXT_BOTH: 0.40,
    CONTEXT_LEFT_ONLY: 0.45,
    CONTEXT_NONE: 0.15,
}

_SKIP_POS_TOP = frozenset({"補助記号", "記号", "空白"})
_CONTENT_POS_TOP = frozenset({"名詞", "動詞", "形容詞", "形状詞", "副詞", "連体詞", "接頭辞"})
_FUNCTION_POS_TOP = frozenset({"助詞", "助動詞"})
_KANJI_RE = re.compile(r"[\u4e00-\u9fff\u3005]")
_KATAKANA_RE = re.compile(r"[\u30a1-\u30f6]")


def format_fim_prefix(left: str, right: str, reading: str) -> str:
    """Format the shared FIM prompt prefix: ``<PRE>{left}<SUF>{right}<READ>{reading}<MID>``."""
    return f"<PRE>{left}<SUF>{right}<READ>{reading}<MID>"


def format_fim_sample(left: str, right: str, reading: str, target: str) -> str:
    """Format a complete FIM training sequence: ``<PRE>{left}<SUF>{right}<READ>{reading}<MID>{target}<END>``."""
    return f"{format_fim_prefix(left, right, reading)}{target}<END>"


class LeakFilter:
    """Exact n-gram shingle filter excluding texts sharing >= ``min_match_chars`` characters
    with any benchmark sentence (e.g., AJIMEE-Bench / Anthy evaluation corpora).
    """

    def __init__(self, min_match_chars: int = DEFAULT_MIN_LEAK_MATCH_CHARS) -> None:
        if min_match_chars <= 0:
            raise ValueError(f"min_match_chars must be positive, got {min_match_chars}.")
        self.min_match_chars = min_match_chars
        self._shingles: set[str] = set()
        self._num_benchmark_texts = 0

    @property
    def num_shingles(self) -> int:
        return len(self._shingles)

    @property
    def num_benchmark_texts(self) -> int:
        return self._num_benchmark_texts

    def add_text(self, text: str) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        self._num_benchmark_texts += 1
        k = self.min_match_chars
        if len(cleaned) < k:
            return
        for idx in range(len(cleaned) - k + 1):
            self._shingles.add(cleaned[idx : idx + k])

    def add_texts(self, texts: Iterable[str]) -> None:
        for text in texts:
            self.add_text(text)

    @classmethod
    def from_texts(
        cls,
        texts: Iterable[str],
        *,
        min_match_chars: int = DEFAULT_MIN_LEAK_MATCH_CHARS,
    ) -> LeakFilter:
        filt = cls(min_match_chars=min_match_chars)
        filt.add_texts(texts)
        return filt

    @classmethod
    def from_files(
        cls,
        paths: Sequence[str | Path],
        *,
        min_match_chars: int = DEFAULT_MIN_LEAK_MATCH_CHARS,
    ) -> LeakFilter:
        """Build a LeakFilter from plain-text (``.txt``) or JSONL (``.jsonl``) benchmark files."""
        filt = cls(min_match_chars=min_match_chars)
        for raw_path in paths:
            path = Path(raw_path)
            if not path.is_file():
                raise FileNotFoundError(f"Benchmark file not found: {path}")
            if path.suffix.lower() == ".jsonl":
                with path.open("r", encoding="utf-8") as f:
                    for line in f:
                        stripped = line.strip()
                        if not stripped:
                            continue
                        record = json.loads(stripped)
                        if isinstance(record, Mapping):
                            for candidate_text in _extract_benchmark_texts_from_record(record):
                                filt.add_text(candidate_text)
            else:
                with path.open("r", encoding="utf-8") as f:
                    for line in f:
                        filt.add_text(line)
        return filt

    def is_leaked(self, text: str) -> bool:
        """Return True if ``text`` shares a contiguous substring of length >= ``min_match_chars``."""
        if not self._shingles:
            return False
        cleaned = text.strip()
        k = self.min_match_chars
        if len(cleaned) < k:
            return False
        for idx in range(len(cleaned) - k + 1):
            if cleaned[idx : idx + k] in self._shingles:
                return True
        return False

    def is_sample_leaked(
        self,
        sentence: str,
        target_start: int | None = None,
        target_end: int | None = None,
        window_chars: int | None = None,
    ) -> bool:
        """Check whether a sentence (or a specific window around the target span) leaks benchmark text.

        When ``window_chars`` is None (default), checks the full sentence, which strictly
        covers any match of length >= ``min_match_chars`` around the target.
        """
        if window_chars is not None and target_start is not None and target_end is not None:
            left = max(0, target_start - window_chars)
            right = min(len(sentence), target_end + window_chars)
            return self.is_leaked(sentence[left:right])
        return self.is_leaked(sentence)


def _extract_benchmark_texts_from_record(record: Mapping[str, Any]) -> list[str]:
    texts: list[str] = []
    for key in ("sentence", "text", "full_text"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            texts.append(val)

    left = record.get("left", record.get("left_context", ""))
    right = record.get("right", record.get("right_context", ""))
    if isinstance(left, str) and isinstance(right, str):
        answers: list[str] = []
        for key in ("target", "answer", "surface"):
            val = record.get(key)
            if isinstance(val, str) and val:
                answers.append(val)
        acceptable = record.get("acceptable_answers")
        if isinstance(acceptable, list):
            answers.extend(a for a in acceptable if isinstance(a, str) and a)
        for ans in answers:
            texts.append(f"{left}{ans}{right}")
    return texts


@dataclass(frozen=True)
class CandidateSpan:
    """A convertible character span extracted from a sentence."""

    start: int
    end: int
    surface: str
    reading: str
    granularity: str


@dataclass(frozen=True)
class FimSample:
    """Single Stage 1 FIM training example."""

    left: str
    right: str
    reading: str
    target: str
    text: str
    granularity: str
    context_mode: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class FimGenerationConfig:
    """Configuration for Stage 1 FIM dataset generation."""

    max_left_chars: int = MAX_LEFT_CHARS
    max_right_chars: int = MAX_RIGHT_CHARS
    granularity_weights: Mapping[str, float] = field(
        default_factory=lambda: dict(DEFAULT_GRANULARITY_WEIGHTS)
    )
    context_weights: Mapping[str, float] = field(
        default_factory=lambda: dict(DEFAULT_CONTEXT_WEIGHTS)
    )
    samples_per_sentence: int = 1
    max_samples: int | None = None
    seed: int = 42
    sudachi_dict: str = "core"


@dataclass
class FimGenerationStats:
    """Summary statistics collected during Stage 1 FIM generation."""

    total_sentences: int = 0
    leaked_sentences: int = 0
    skipped_no_spans: int = 0
    generated_samples: int = 0
    granularity_counts: dict[str, int] = field(
        default_factory=lambda: {
            GRANULARITY_SINGLE: 0,
            GRANULARITY_MULTI: 0,
            GRANULARITY_LONG_MULTI: 0,
            GRANULARITY_KANA: 0,
        }
    )
    context_mode_counts: dict[str, int] = field(
        default_factory=lambda: {
            CONTEXT_BOTH: 0,
            CONTEXT_LEFT_ONLY: 0,
            CONTEXT_NONE: 0,
        }
    )


def _create_sudachi_tokenizer(dict_type: str = "core") -> Tokenizer:
    from sudachipy import Dictionary

    dictionary = Dictionary(dict=dict_type)
    if hasattr(dictionary, "tokenizer"):
        return dictionary.tokenizer()
    return dictionary.create()


class SudachiSpanExtractor:
    """Extract convertible spans from Japanese sentences using Sudachi ``SplitMode.C``."""

    def __init__(self, dict_type: str = "core") -> None:
        from sudachipy import Tokenizer as SudachiTokenizer

        self._tokenizer = _create_sudachi_tokenizer(dict_type=dict_type)
        self._mode = SudachiTokenizer.SplitMode.C

    def extract_spans(self, sentence: str) -> dict[str, list[CandidateSpan]]:
        """Return candidate spans grouped by granularity bucket."""
        buckets: dict[str, list[CandidateSpan]] = {
            GRANULARITY_SINGLE: [],
            GRANULARITY_MULTI: [],
            GRANULARITY_LONG_MULTI: [],
            GRANULARITY_KANA: [],
        }
        if not sentence.strip():
            return buckets

        morphemes = list(self._tokenizer.tokenize(sentence, self._mode))
        if not morphemes:
            return buckets

        morph_info: list[tuple[int, int, str, str, str] | None] = []
        for m in morphemes:
            pos_top = m.part_of_speech()[0]
            surface = m.surface()
            if pos_top in _SKIP_POS_TOP or not surface.strip():
                morph_info.append(None)
                continue
            reading = normalize_reading(m.reading_form())
            if not is_valid_hiragana_reading(reading):
                morph_info.append(None)
                continue
            morph_info.append((m.begin(), m.end(), surface, reading, pos_top))

        # 1. Single morpheme & kana-only buckets
        for item in morph_info:
            if item is None:
                continue
            start, end, surface, reading, pos_top = item
            if _KANJI_RE.search(surface):
                buckets[GRANULARITY_SINGLE].append(
                    CandidateSpan(
                        start=start,
                        end=end,
                        surface=surface,
                        reading=reading,
                        granularity=GRANULARITY_SINGLE,
                    )
                )
            elif is_kana_only(surface):
                has_katakana = bool(_KATAKANA_RE.search(surface))
                is_meaningful_hiragana = len(surface) >= 2 and pos_top not in _FUNCTION_POS_TOP
                if has_katakana or is_meaningful_hiragana:
                    buckets[GRANULARITY_KANA].append(
                        CandidateSpan(
                            start=start,
                            end=end,
                            surface=surface,
                            reading=reading,
                            granularity=GRANULARITY_KANA,
                        )
                    )

        # 2. Contiguous 2-3 morpheme bunsetsu spans & 4-12 morpheme long multi-clause spans
        n = len(morph_info)
        for i in range(n):
            first = morph_info[i]
            if first is None or first[4] not in _CONTENT_POS_TOP:
                continue
            for span_len in range(2, 13):
                j = i + span_len
                if j > n:
                    break
                window = morph_info[i:j]
                if any(w is None for w in window):
                    break
                # Verify character contiguity
                contiguous = True
                for k in range(span_len - 1):
                    prev_m = window[k]
                    next_m = window[k + 1]
                    assert prev_m is not None and next_m is not None
                    if prev_m[1] != next_m[0]:
                        contiguous = False
                        break
                if not contiguous:
                    break

                start = window[0][0]  # type: ignore[index]
                end = window[-1][1]  # type: ignore[index]
                surface = sentence[start:end]
                reading = "".join(w[3] for w in window if w is not None)
                if not is_valid_hiragana_reading(reading):
                    continue
                if span_len <= 3:
                    buckets[GRANULARITY_MULTI].append(
                        CandidateSpan(
                            start=start,
                            end=end,
                            surface=surface,
                            reading=reading,
                            granularity=GRANULARITY_MULTI,
                        )
                    )
                elif 10 <= len(reading) <= 45 and _KANJI_RE.search(surface):
                    buckets[GRANULARITY_LONG_MULTI].append(
                        CandidateSpan(
                            start=start,
                            end=end,
                            surface=surface,
                            reading=reading,
                            granularity=GRANULARITY_LONG_MULTI,
                        )
                    )

        return buckets


def _weighted_choice(rng: random.Random, weights: Mapping[str, float]) -> str:
    keys = list(weights.keys())
    vals = [max(0.0, float(weights[k])) for k in keys]
    total = sum(vals)
    if total <= 0.0:
        return rng.choice(keys)
    return rng.choices(keys, weights=vals, k=1)[0]


def _apply_context_mode(
    sentence: str,
    start: int,
    end: int,
    context_mode: str,
    max_left_chars: int,
    max_right_chars: int,
) -> tuple[str, str]:
    if context_mode == CONTEXT_BOTH:
        left = sentence[:start][-max_left_chars:] if max_left_chars > 0 else ""
        right = sentence[end:][:max_right_chars] if max_right_chars > 0 else ""
        return left, right
    if context_mode == CONTEXT_LEFT_ONLY:
        left = sentence[:start][-max_left_chars:] if max_left_chars > 0 else ""
        return left, ""
    if context_mode == CONTEXT_NONE:
        return "", ""
    raise ValueError(f"Unknown context_mode: {context_mode!r}")


def iter_fim_samples(
    sentences: Iterable[str],
    config: FimGenerationConfig | None = None,
    *,
    leak_filter: LeakFilter | None = None,
    extractor: SudachiSpanExtractor | None = None,
    stats: FimGenerationStats | None = None,
) -> Iterable[FimSample]:
    """Stream-yield Stage 1 FIM samples with O(1) memory footprint."""
    cfg = config or FimGenerationConfig()
    span_extractor = extractor or SudachiSpanExtractor(dict_type=cfg.sudachi_dict)
    rng = random.Random(cfg.seed)
    out_stats = stats if stats is not None else FimGenerationStats()

    for raw_sentence in sentences:
        sentence = raw_sentence.strip()
        if not sentence:
            continue
        out_stats.total_sentences += 1

        if leak_filter is not None and leak_filter.is_sample_leaked(sentence):
            out_stats.leaked_sentences += 1
            continue

        buckets = span_extractor.extract_spans(sentence)
        if not any(buckets.values()):
            out_stats.skipped_no_spans += 1
            continue

        used_spans: set[tuple[int, int]] = set()
        for _ in range(cfg.samples_per_sentence):
            if cfg.max_samples is not None and out_stats.generated_samples >= cfg.max_samples:
                return

            available_buckets = {
                gran: [s for s in spans if (s.start, s.end) not in used_spans]
                for gran, spans in buckets.items()
                if cfg.granularity_weights.get(gran, 0.0) > 0.0
            }
            non_empty = {gran: spans for gran, spans in available_buckets.items() if spans}
            if not non_empty:
                break

            desired_gran = _weighted_choice(rng, cfg.granularity_weights)
            if desired_gran in non_empty:
                chosen_gran = desired_gran
            else:
                fallback_weights = {
                    gran: cfg.granularity_weights.get(gran, 0.0) for gran in non_empty
                }
                chosen_gran = _weighted_choice(rng, fallback_weights)

            span = rng.choice(non_empty[chosen_gran])
            used_spans.add((span.start, span.end))

            context_mode = _weighted_choice(rng, cfg.context_weights)
            left, right = _apply_context_mode(
                sentence=sentence,
                start=span.start,
                end=span.end,
                context_mode=context_mode,
                max_left_chars=cfg.max_left_chars,
                max_right_chars=cfg.max_right_chars,
            )

            sample = FimSample(
                left=left,
                right=right,
                reading=span.reading,
                target=span.surface,
                text=format_fim_sample(left, right, span.reading, span.surface),
                granularity=chosen_gran,
                context_mode=context_mode,
            )
            out_stats.generated_samples += 1
            out_stats.granularity_counts[chosen_gran] = (
                out_stats.granularity_counts.get(chosen_gran, 0) + 1
            )
            out_stats.context_mode_counts[context_mode] = (
                out_stats.context_mode_counts.get(context_mode, 0) + 1
            )
            yield sample


def generate_fim_samples(
    sentences: Iterable[str],
    config: FimGenerationConfig | None = None,
    *,
    leak_filter: LeakFilter | None = None,
    extractor: SudachiSpanExtractor | None = None,
) -> tuple[list[FimSample], FimGenerationStats]:
    """Generate Stage 1 FIM samples in memory from an iterable of sentences."""
    stats = FimGenerationStats()
    samples = list(
        iter_fim_samples(
            sentences=sentences,
            config=config,
            leak_filter=leak_filter,
            extractor=extractor,
            stats=stats,
        )
    )
    return samples, stats


def _iter_sentences_from_files(input_paths: str | Path | Sequence[str | Path]) -> Iterable[str]:
    paths = [Path(input_paths)] if isinstance(input_paths, (str, Path)) else [
        Path(p) for p in input_paths
    ]
    if not paths:
        raise ValueError("At least one input file is required.")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Input corpus file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    yield stripped


def generate_fim_jsonl(
    input_paths: str | Path | Sequence[str | Path],
    output_path: str | Path,
    config: FimGenerationConfig | None = None,
    *,
    leak_filter: LeakFilter | None = None,
) -> FimGenerationStats:
    """Stream-generate Stage 1 FIM samples from corpus file(s) directly to a JSONL file."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    stats = FimGenerationStats()
    with out_file.open("w", encoding="utf-8") as f:
        for sample in iter_fim_samples(
            sentences=_iter_sentences_from_files(input_paths),
            config=config,
            leak_filter=leak_filter,
            stats=stats,
        ):
            f.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")
    return stats


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Stage 1 FIM training JSONL from Japanese text corpora."
    )
    parser.add_argument(
        "--input",
        "-i",
        nargs="+",
        required=True,
        help="Input UTF-8 text corpus file(s) (one sentence per line).",
    )
    parser.add_argument(
        "--output",
        "-o",
        required=True,
        help="Output JSONL path for Stage 1 FIM samples.",
    )
    parser.add_argument(
        "--benchmark-files",
        nargs="*",
        default=None,
        help="Optional benchmark text/JSONL files for >=15-char leak exclusion.",
    )
    parser.add_argument(
        "--min-leak-match-chars",
        type=int,
        default=DEFAULT_MIN_LEAK_MATCH_CHARS,
        help="Minimum contiguous character match length for leak exclusion (default: 15).",
    )
    parser.add_argument(
        "--samples-per-sentence",
        type=int,
        default=1,
        help="Number of FIM spans sampled per sentence (default: 1).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional maximum number of output samples.",
    )
    parser.add_argument(
        "--max-left-chars",
        type=int,
        default=MAX_LEFT_CHARS,
        help="Maximum left context length in characters (default: 64).",
    )
    parser.add_argument(
        "--max-right-chars",
        type=int,
        default=MAX_RIGHT_CHARS,
        help="Maximum right context length in characters (default: 32).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    parser.add_argument(
        "--profile",
        choices=("v1", "v2"),
        default="v1",
        help="Granularity sampling preset: v1 (default) or v2 (includes long 4-12 morpheme spans).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    leak_filter = (
        LeakFilter.from_files(args.benchmark_files, min_match_chars=args.min_leak_match_chars)
        if args.benchmark_files
        else None
    )
    gran_weights = (
        dict(V2_GRANULARITY_WEIGHTS)
        if args.profile == "v2"
        else dict(DEFAULT_GRANULARITY_WEIGHTS)
    )
    config = FimGenerationConfig(
        max_left_chars=args.max_left_chars,
        max_right_chars=args.max_right_chars,
        granularity_weights=gran_weights,
        samples_per_sentence=args.samples_per_sentence,
        max_samples=args.max_samples,
        seed=args.seed,
    )
    stats = generate_fim_jsonl(
        input_paths=args.input,
        output_path=args.output,
        config=config,
        leak_filter=leak_filter,
    )
    print(
        f"Generated {stats.generated_samples} FIM samples from {stats.total_sentences} sentences "
        f"(leaked_excluded={stats.leaked_sentences}, granularity={stats.granularity_counts}, "
        f"context={stats.context_mode_counts}) -> {args.output}"
    )


if __name__ == "__main__":
    main()
