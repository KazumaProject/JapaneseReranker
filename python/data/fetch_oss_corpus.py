"""Stream, clean, filter, and mix OSS Japanese corpora into Stage 1 train/val text files."""

from __future__ import annotations

import argparse
import hashlib
import logging
import random
import re
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from python.data.generate_fim import DEFAULT_MIN_LEAK_MATCH_CHARS, LeakFilter

logger = logging.getLogger(__name__)

# Japanese character detection patterns
_JA_CHAR_RE = re.compile(
    r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff\u3005\u30fc\u3001\u3002\uff01\uff1f「」『』（）]"
)
_HIRAGANA_RE = re.compile(r"[\u3041-\u3096]")
_KANJI_RE = re.compile(r"[\u4e00-\u9fff\u3005]")
_WHITESPACE_RE = re.compile(r"[ \t\u3000]+")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
# Historical kana orthography markers (for Aozora modern-kana filtering)
_ARCHAIC_KANA_RE = re.compile(r"[ゐゑヰヱ]|(?:思ふ|言ふ|云ふ|給ふ|候ふ|てふ|けふ|きのふ|ゐる|ゐた)")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?])\s*")


@dataclass(frozen=True)
class CorpusSourceConfig:
    """Configuration for one streaming OSS Hugging Face dataset source."""

    key: str
    dataset_id: str
    weight: float
    dataset_name: str | None = None
    split: str = "train"
    text_field: str = "text"
    modern_kana_only: bool = False
    enabled: bool = True


DEFAULT_CORPUS_SOURCES: tuple[CorpusSourceConfig, ...] = (
    CorpusSourceConfig(
        key="fineweb2",
        dataset_id="HuggingFaceFW/fineweb-2",
        dataset_name="jpn_Jpan",
        split="train",
        weight=0.55,
        text_field="text",
    ),
    CorpusSourceConfig(
        key="wikipedia",
        dataset_id="wikimedia/wikipedia",
        dataset_name="20231101.ja",
        split="train",
        weight=0.25,
        text_field="text",
    ),
    CorpusSourceConfig(
        key="aozora",
        dataset_id="globis-university/aozorabunko-clean",
        dataset_name=None,
        split="train",
        weight=0.10,
        text_field="text",
        modern_kana_only=True,
    ),
    CorpusSourceConfig(
        key="chat",
        dataset_id="JINIAC/real-persona-chat",
        dataset_name=None,
        split="train",
        weight=0.10,
        text_field="conversations",
    ),
)


@dataclass(frozen=True)
class CorpusFetchConfig:
    """Global controls for streaming OSS corpus construction."""

    output_dir: Path
    train_filename: str = "stage1_lm_corpus.txt"
    val_filename: str = "val_corpus.txt"
    sources: tuple[CorpusSourceConfig, ...] = DEFAULT_CORPUS_SOURCES
    max_chars: int | None = 50_000_000
    max_docs: int | None = None
    val_ratio: float = 0.01
    min_sentence_chars: int = 12
    max_sentence_chars: int = 256
    min_ja_ratio: float = 0.60
    min_hiragana_ratio_modern: float = 0.15
    deduplicate: bool = True
    max_dedup_entries: int = 2_000_000
    skip_on_error: bool = True
    seed: int = 42


@dataclass
class SourceStats:
    """Per-source accounting during corpus fetch."""

    docs_read: int = 0
    sentences_accepted: int = 0
    chars_accepted: int = 0
    filtered_noise: int = 0
    filtered_archaic: int = 0
    filtered_leaked: int = 0
    filtered_duplicate: int = 0
    failed: bool = False
    error_message: str = ""


@dataclass
class CorpusFetchStats:
    """Aggregate summary returned by :func:`fetch_oss_corpus`."""

    train_path: Path
    val_path: Path
    train_sentences: int = 0
    val_sentences: int = 0
    train_chars: int = 0
    val_chars: int = 0
    per_source: dict[str, SourceStats] = field(default_factory=dict)


DatasetLoader = Callable[[CorpusSourceConfig], Iterable[Mapping[str, Any]]]


def _default_hf_dataset_loader(source: CorpusSourceConfig) -> Iterable[Mapping[str, Any]]:
    from datasets import load_dataset

    kwargs: dict[str, Any] = {"split": source.split, "streaming": True}
    if source.dataset_name:
        return load_dataset(source.dataset_id, source.dataset_name, **kwargs)
    return load_dataset(source.dataset_id, **kwargs)


def normalize_text(text: str) -> str:
    """Apply NFKC normalization and clean control characters / excessive whitespace."""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = _CONTROL_RE.sub("", cleaned)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _WHITESPACE_RE.sub(" ", cleaned)
    return cleaned.strip()


def japanese_char_ratio(text: str) -> float:
    """Compute fraction of Japanese characters among non-whitespace characters."""
    non_ws = [ch for ch in text if not ch.isspace()]
    if not non_ws:
        return 0.0
    ja_count = sum(1 for ch in non_ws if _JA_CHAR_RE.match(ch))
    return ja_count / len(non_ws)


def is_modern_kana_record(record: Mapping[str, Any]) -> bool:
    """Check Aozora metadata for modern kana orthography (新字新仮名) when present."""
    meta = record.get("meta")
    if isinstance(meta, Mapping):
        kana_type = meta.get("文字遣い種別")
        if isinstance(kana_type, str) and kana_type and "新字新仮名" not in kana_type:
            return False
    return True


def is_modern_kana_sentence(text: str, min_hiragana_ratio: float = 0.15) -> bool:
    """Reject sentences containing historical kana orthography or abnormal kanji/hiragana balance."""
    if _ARCHAIC_KANA_RE.search(text):
        return False
    non_ws_len = sum(1 for ch in text if not ch.isspace())
    if non_ws_len == 0:
        return False
    hiragana_count = len(_HIRAGANA_RE.findall(text))
    kanji_count = len(_KANJI_RE.findall(text))
    # Modern Japanese prose almost always contains a healthy mix of hiragana (okurigana/particles).
    if hiragana_count / non_ws_len < min_hiragana_ratio:
        return False
    return (kanji_count / non_ws_len) <= 0.80


def is_clean_japanese_sentence(
    sentence: str,
    *,
    min_chars: int = 12,
    max_chars: int = 256,
    min_ja_ratio: float = 0.60,
) -> bool:
    """Return True if ``sentence`` satisfies length, Japanese ratio, and noise criteria."""
    length = len(sentence)
    if length < min_chars or length > max_chars:
        return False
    if _URL_RE.search(sentence):
        return False
    if japanese_char_ratio(sentence) < min_ja_ratio:
        return False
    # Require at least one Hiragana character to exclude pure symbol/kanji title dumps.
    return bool(_HIRAGANA_RE.search(sentence))


def extract_texts_from_record(record: Mapping[str, Any], preferred_field: str = "text") -> list[str]:
    """Extract raw text string(s) from heterogeneous HF dataset schemas (text, utterances, messages)."""
    val = record.get(preferred_field)
    if isinstance(val, str):
        return [val] if val.strip() else []

    # Handle chat / dialogue list formats (RealPersonaChat utterances/conversations, ShareGPT/ChatML)
    if isinstance(val, list):
        extracted: list[str] = []
        for item in val:
            if isinstance(item, str) and item.strip():
                extracted.append(item)
            elif isinstance(item, Mapping):
                for subkey in ("text", "utterance", "content", "value"):
                    subval = item.get(subkey)
                    if isinstance(subval, str) and subval.strip():
                        # Strip synthetic roleplay system prompt headers present in turn-0 wrappers.
                        if subval.lstrip().startswith("あなたはチャットボットです"):
                            parts = subval.split("\n\n", 1)
                            subval = parts[1].strip() if len(parts) == 2 else ""
                        if subval:
                            extracted.append(subval)
                        break
        return extracted

    # Fallback probe across common fields
    for fallback_key in (
        "text",
        "content",
        "sentence",
        "conversations",
        "utterances",
        "dialogue",
        "messages",
    ):
        if fallback_key == preferred_field:
            continue
        if fallback_key in record:
            found = extract_texts_from_record(record, preferred_field=fallback_key)
            if found:
                return found
    return []


def clean_and_split_sentences(raw_text: str) -> list[str]:
    """Normalize text with NFKC and split into single-line Japanese sentences."""
    normalized = normalize_text(raw_text)
    if not normalized:
        return []
    sentences: list[str] = []
    for paragraph in normalized.split("\n"):
        para = paragraph.strip()
        if not para:
            continue
        for piece in _SENTENCE_SPLIT_RE.split(para):
            sent = piece.strip()
            if sent:
                sentences.append(sent)
    return sentences


def _compute_source_budgets(
    sources: Sequence[CorpusSourceConfig],
    *,
    max_chars: int | None,
    max_docs: int | None,
) -> dict[str, tuple[int | None, int | None]]:
    enabled = [s for s in sources if s.enabled and s.weight > 0.0]
    total_weight = sum(s.weight for s in enabled)
    if total_weight <= 0.0:
        raise ValueError("At least one enabled corpus source with positive weight is required.")

    budgets: dict[str, tuple[int | None, int | None]] = {}
    for src in enabled:
        ratio = src.weight / total_weight
        char_budget = max(1, round(max_chars * ratio)) if max_chars is not None else None
        doc_budget = max(1, round(max_docs * ratio)) if max_docs is not None else None
        budgets[src.key] = (char_budget, doc_budget)
    return budgets


def fetch_oss_corpus(
    config: CorpusFetchConfig,
    *,
    leak_filter: LeakFilter | None = None,
    dataset_loader: DatasetLoader | None = None,
) -> CorpusFetchStats:
    """Stream enabled OSS datasets, clean/filter sentences, and write train/val text files."""
    if config.max_chars is None and config.max_docs is None:
        raise ValueError("Specify at least one of max_chars or max_docs to bound streaming output.")
    if not (0.0 <= config.val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in [0.0, 1.0), got {config.val_ratio}.")

    loader = dataset_loader or _default_hf_dataset_loader
    rng = random.Random(config.seed)
    budgets = _compute_source_budgets(
        config.sources,
        max_chars=config.max_chars,
        max_docs=config.max_docs,
    )

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / config.train_filename
    val_path = out_dir / config.val_filename

    stats = CorpusFetchStats(train_path=train_path, val_path=val_path)
    seen_hashes: set[bytes] = set()

    with (
        train_path.open("w", encoding="utf-8") as f_train,
        val_path.open("w", encoding="utf-8") as f_val,
    ):
        for src in config.sources:
            if not src.enabled or src.key not in budgets:
                continue

            src_stats = SourceStats()
            stats.per_source[src.key] = src_stats
            char_budget, doc_budget = budgets[src.key]

            try:
                stream = loader(src)
            except Exception as exc:
                src_stats.failed = True
                src_stats.error_message = str(exc)
                if not config.skip_on_error:
                    raise
                logger.warning("Skipping corpus source %r (%s): %s", src.key, src.dataset_id, exc)
                continue

            try:
                for record in stream:
                    if char_budget is not None and src_stats.chars_accepted >= char_budget:
                        break
                    if doc_budget is not None and src_stats.sentences_accepted >= doc_budget:
                        break

                    src_stats.docs_read += 1

                    if src.modern_kana_only and not is_modern_kana_record(record):
                        src_stats.filtered_archaic += 1
                        continue

                    raw_texts = extract_texts_from_record(record, preferred_field=src.text_field)
                    for raw_text in raw_texts:
                        for sent in clean_and_split_sentences(raw_text):
                            if char_budget is not None and src_stats.chars_accepted >= char_budget:
                                break
                            if doc_budget is not None and src_stats.sentences_accepted >= doc_budget:
                                break

                            if not is_clean_japanese_sentence(
                                sent,
                                min_chars=config.min_sentence_chars,
                                max_chars=config.max_sentence_chars,
                                min_ja_ratio=config.min_ja_ratio,
                            ):
                                src_stats.filtered_noise += 1
                                continue

                            if src.modern_kana_only and not is_modern_kana_sentence(
                                sent,
                                min_hiragana_ratio=config.min_hiragana_ratio_modern,
                            ):
                                src_stats.filtered_archaic += 1
                                continue

                            if leak_filter is not None and leak_filter.is_leaked(sent):
                                src_stats.filtered_leaked += 1
                                continue

                            if config.deduplicate:
                                digest = hashlib.blake2b(sent.encode("utf-8"), digest_size=8).digest()
                                if digest in seen_hashes:
                                    src_stats.filtered_duplicate += 1
                                    continue
                                if len(seen_hashes) < config.max_dedup_entries:
                                    seen_hashes.add(digest)

                            # Route deterministically to val or train split.
                            if config.val_ratio > 0.0 and rng.random() < config.val_ratio:
                                f_val.write(sent + "\n")
                                stats.val_sentences += 1
                                stats.val_chars += len(sent)
                            else:
                                f_train.write(sent + "\n")
                                stats.train_sentences += 1
                                stats.train_chars += len(sent)

                            src_stats.sentences_accepted += 1
                            src_stats.chars_accepted += len(sent)
            except Exception as exc:
                src_stats.failed = True
                src_stats.error_message = str(exc)
                if not config.skip_on_error:
                    raise
                logger.warning(
                    "Stream error while reading %r (%s); keeping %d accepted sentences: %s",
                    src.key,
                    src.dataset_id,
                    src_stats.sentences_accepted,
                    exc,
                )

    return stats


def _apply_source_cli_options(
    sources: Sequence[CorpusSourceConfig],
    *,
    enabled_keys: Sequence[str] | None = None,
    disabled_keys: Sequence[str] | None = None,
    overrides: Sequence[str] | None = None,
) -> tuple[CorpusSourceConfig, ...]:
    enabled_set = set(enabled_keys) if enabled_keys else None
    disabled_set = set(disabled_keys) if disabled_keys else set()

    override_map: dict[str, tuple[str, str | None]] = {}
    for spec in overrides or ():
        if "=" not in spec:
            raise ValueError(f"Invalid --source-override {spec!r}; expected key=dataset_id[:name].")
        key, target = spec.split("=", 1)
        if ":" in target:
            ds_id, ds_name = target.split(":", 1)
            override_map[key.strip()] = (ds_id.strip(), ds_name.strip() or None)
        else:
            override_map[key.strip()] = (target.strip(), None)

    updated: list[CorpusSourceConfig] = []
    for src in sources:
        is_enabled = src.enabled
        if enabled_set is not None:
            is_enabled = src.key in enabled_set
        if src.key in disabled_set:
            is_enabled = False
        new_src = replace(src, enabled=is_enabled)
        if src.key in override_map:
            ds_id, ds_name = override_map[src.key]
            new_src = replace(new_src, dataset_id=ds_id, dataset_name=ds_name)
        updated.append(new_src)
    return tuple(updated)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream and mix OSS Japanese corpora into cleaned train/val text files."
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        required=True,
        help="Output directory for stage1_lm_corpus.txt and val_corpus.txt.",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=None,
        help="Total target character budget across enabled sources (e.g., 50000000).",
    )
    parser.add_argument(
        "--max-docs",
        type=int,
        default=None,
        help="Total target output sentence count across enabled sources.",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=None,
        choices=[s.key for s in DEFAULT_CORPUS_SOURCES],
        help="Enable only the specified corpus source keys (default: all 4).",
    )
    parser.add_argument(
        "--disable-sources",
        nargs="+",
        default=None,
        choices=[s.key for s in DEFAULT_CORPUS_SOURCES],
        help="Disable one or more default corpus sources.",
    )
    parser.add_argument(
        "--source-override",
        action="append",
        default=None,
        help="Override a source dataset ID: key=org/dataset[:config_name].",
    )
    parser.add_argument(
        "--leak-files",
        nargs="*",
        default=None,
        help="Benchmark .txt/.jsonl file(s) for >=15-char leak exclusion.",
    )
    parser.add_argument(
        "--min-leak-match-chars",
        type=int,
        default=DEFAULT_MIN_LEAK_MATCH_CHARS,
    )
    parser.add_argument("--val-ratio", type=float, default=0.01)
    parser.add_argument("--min-chars", type=int, default=12)
    parser.add_argument("--max-chars-per-sentence", type=int, default=256)
    parser.add_argument("--min-ja-ratio", type=float, default=0.60)
    parser.add_argument("--no-dedup", action="store_true")
    parser.add_argument("--strict-sources", action="store_true", help="Fail instead of skipping errored sources.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    max_chars = args.max_chars
    max_docs = args.max_docs
    if max_chars is None and max_docs is None:
        max_chars = 50_000_000

    sources = _apply_source_cli_options(
        DEFAULT_CORPUS_SOURCES,
        enabled_keys=args.sources,
        disabled_keys=args.disable_sources,
        overrides=args.source_override,
    )
    leak_filter = (
        LeakFilter.from_files(args.leak_files, min_match_chars=args.min_leak_match_chars)
        if args.leak_files
        else None
    )
    config = CorpusFetchConfig(
        output_dir=Path(args.output_dir),
        sources=sources,
        max_chars=max_chars,
        max_docs=max_docs,
        val_ratio=args.val_ratio,
        min_sentence_chars=args.min_chars,
        max_sentence_chars=args.max_chars_per_sentence,
        min_ja_ratio=args.min_ja_ratio,
        deduplicate=not args.no_dedup,
        skip_on_error=not args.strict_sources,
        seed=args.seed,
    )

    stats = fetch_oss_corpus(config, leak_filter=leak_filter)
    print(
        f"Fetched corpus -> train={stats.train_path} ({stats.train_sentences:,} lines, "
        f"{stats.train_chars:,} chars) | val={stats.val_path} ({stats.val_sentences:,} lines, "
        f"{stats.val_chars:,} chars)"
    )
    for key, sstat in stats.per_source.items():
        status = f"FAILED ({sstat.error_message})" if sstat.failed else "OK"
        print(
            f"  - {key:<10}: status={status} | accepted={sstat.sentences_accepted:,} "
            f"({sstat.chars_accepted:,} chars) | noise={sstat.filtered_noise:,} | "
            f"archaic={sstat.filtered_archaic:,} | leaked={sstat.filtered_leaked:,}"
        )


if __name__ == "__main__":
    main()
