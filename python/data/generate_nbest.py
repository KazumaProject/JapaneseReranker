"""Stage 2 N-best dataset generator using the unique-reading batch-cache pipeline."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from python.data.converters.base import BaseIMEConverter, is_kana_only, normalize_reading
from python.data.converters.kotlin_cli_converter import KotlinCLIConverter, save_nbest_cache
from python.data.converters.mock_converter import MockIMEConverter
from python.data.generate_fim import MAX_LEFT_CHARS, MAX_RIGHT_CHARS, FimSample

DEFAULT_TOP_K = 10

CATEGORY_MISCONVERSION = "misconversion"
CATEGORY_AMBIGUOUS_CORRECT = "ambiguous_correct"
CATEGORY_KANA_TARGET = "kana_target"

DEFAULT_SAMPLING_RATIOS: dict[str, float] = {
    CATEGORY_MISCONVERSION: 0.60,
    CATEGORY_AMBIGUOUS_CORRECT: 0.30,
    CATEGORY_KANA_TARGET: 0.10,
}


@dataclass(frozen=True)
class NbestSample:
    """Single Stage 2 listwise reranking sample: ``{left, right, reading, candidates, label}``."""

    left: str
    right: str
    reading: str
    candidates: list[str]
    label: int
    viterbi_scores: list[float] | None = None
    dict_flags: list[int] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "left": self.left,
            "right": self.right,
            "reading": self.reading,
            "candidates": self.candidates,
            "label": self.label,
        }
        if self.viterbi_scores is not None:
            payload["viterbi_scores"] = self.viterbi_scores
        if self.dict_flags is not None:
            payload["dict_flags"] = self.dict_flags
        return payload


@dataclass(frozen=True)
class NbestGenerationConfig:
    """Configuration for Stage 2 N-best dataset construction."""

    top_k: int = DEFAULT_TOP_K
    min_candidates: int = 2
    max_left_chars: int = MAX_LEFT_CHARS
    max_right_chars: int = MAX_RIGHT_CHARS
    sampling_ratios: Mapping[str, float] = field(
        default_factory=lambda: dict(DEFAULT_SAMPLING_RATIOS)
    )
    enforce_ratio: bool = True
    max_samples: int | None = None
    seed: int = 42
    max_trivial_hiragana_ratio: float | None = None
    min_long_ratio: float | None = None
    long_reading_min_chars: int = 10


@dataclass
class NbestGenerationStats:
    """Summary statistics collected during Stage 2 N-best generation."""

    total_input_samples: int = 0
    excluded_missing_from_topk: int = 0
    excluded_too_few_candidates: int = 0
    pool_counts: dict[str, int] = field(
        default_factory=lambda: {
            CATEGORY_MISCONVERSION: 0,
            CATEGORY_AMBIGUOUS_CORRECT: 0,
            CATEGORY_KANA_TARGET: 0,
        }
    )
    selected_counts: dict[str, int] = field(
        default_factory=lambda: {
            CATEGORY_MISCONVERSION: 0,
            CATEGORY_AMBIGUOUS_CORRECT: 0,
            CATEGORY_KANA_TARGET: 0,
        }
    )
    output_samples: int = 0


def iter_fim_jsonl(fim_jsonl_path: str | Path) -> Iterable[dict[str, Any]]:
    """Stream Stage 1 FIM records lazily from a JSONL file."""
    path = Path(fim_jsonl_path)
    if not path.is_file():
        raise FileNotFoundError(f"FIM JSONL file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise TypeError(f"Invalid JSON object at {path}:{line_no}")
            yield record


def load_fim_jsonl(fim_jsonl_path: str | Path) -> list[dict[str, Any]]:
    """Load Stage 1 FIM records from a JSONL file."""
    return list(iter_fim_jsonl(fim_jsonl_path))


def _extract_fields(item: FimSample | Mapping[str, Any]) -> tuple[str, str, str, str]:
    if isinstance(item, FimSample):
        return item.left, item.right, item.reading, item.target
    return (
        str(item.get("left", "")),
        str(item.get("right", "")),
        str(item.get("reading", "")),
        str(item.get("target", "")),
    )


def extract_unique_readings(
    fim_input: str | Path | Iterable[FimSample | Mapping[str, Any]],
    output_path: str | Path,
) -> list[str]:
    """Step 1: Extract sorted unique normalized readings to ``unique_readings.txt``."""
    items: Iterable[FimSample | Mapping[str, Any]]
    if isinstance(fim_input, (str, Path)):
        items = iter_fim_jsonl(fim_input)
    else:
        items = fim_input

    unique: set[str] = set()
    for item in items:
        _, _, reading, _ = _extract_fields(item)
        norm = normalize_reading(reading)
        if norm:
            unique.add(norm)

    sorted_readings = sorted(unique)
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        for reading in sorted_readings:
            f.write(reading + "\n")
    return sorted_readings


def load_unique_readings(readings_path: str | Path) -> list[str]:
    """Read unique readings from ``unique_readings.txt``."""
    path = Path(readings_path)
    if not path.is_file():
        raise FileNotFoundError(f"Unique readings file not found: {path}")

    readings: list[str] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            norm = normalize_reading(line.strip())
            if norm and norm not in seen:
                seen.add(norm)
                readings.append(norm)
    return readings


def build_reading_cache(
    unique_readings_path: str | Path,
    output_cache_path: str | Path,
    converter: BaseIMEConverter,
    *,
    top_k: int = DEFAULT_TOP_K,
) -> Path:
    """Step 2: Batch-convert ``unique_readings.txt`` into ``reading_to_nbest.jsonl``."""
    readings = load_unique_readings(unique_readings_path)
    cache = converter.convert_batch(readings, n=top_k)
    return save_nbest_cache(cache, output_cache_path)


def _classify_stage2_sample(target: str, label: int, num_candidates: int) -> str | None:
    if is_kana_only(target):
        return CATEGORY_KANA_TARGET
    if label > 0:
        return CATEGORY_MISCONVERSION
    if label == 0 and num_candidates >= 2:
        return CATEGORY_AMBIGUOUS_CORRECT
    return None


def _select_by_ratio(
    pools: Mapping[str, list[NbestSample]],
    ratios: Mapping[str, float],
    *,
    enforce_ratio: bool,
    max_samples: int | None,
    rng: random.Random,
) -> tuple[list[NbestSample], dict[str, int]]:
    shuffled_pools: dict[str, list[NbestSample]] = {}
    for key, items in pools.items():
        copied = list(items)
        rng.shuffle(copied)
        shuffled_pools[key] = copied

    selected_counts: dict[str, int] = {key: 0 for key in pools}
    if not enforce_ratio:
        combined: list[tuple[str, NbestSample]] = []
        for key, items in shuffled_pools.items():
            for sample in items:
                combined.append((key, sample))
        rng.shuffle(combined)
        if max_samples is not None:
            combined = combined[:max_samples]
        out_samples: list[NbestSample] = []
        for key, sample in combined:
            selected_counts[key] += 1
            out_samples.append(sample)
        return out_samples, selected_counts

    active_keys = [
        key for key in pools if len(shuffled_pools[key]) > 0 and float(ratios.get(key, 0.0)) > 0.0
    ]
    if not active_keys:
        return [], selected_counts

    weight_sum = sum(float(ratios[k]) for k in active_keys)
    norm_ratios = {k: float(ratios[k]) / weight_sum for k in active_keys}

    max_feasible_total = min(len(shuffled_pools[k]) / norm_ratios[k] for k in active_keys)
    if max_samples is not None:
        target_total = min(max_feasible_total, float(max_samples))
    else:
        target_total = max_feasible_total

    # Largest-remainder integer allocation bounded by pool capacities.
    target_int = max(0, math.floor(target_total + 1e-9))
    if target_int == 0 and target_total > 0:
        target_int = 1

    floors: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    for k in active_keys:
        exact = target_int * norm_ratios[k]
        fl = min(len(shuffled_pools[k]), math.floor(exact))
        floors[k] = fl
        remainders.append((exact - fl, k))

    remaining = target_int - sum(floors.values())
    remainders.sort(key=lambda pair: (-pair[0], pair[1]))
    for _, k in remainders:
        if remaining <= 0:
            break
        if floors[k] < len(shuffled_pools[k]):
            floors[k] += 1
            remaining -= 1

    selected: list[NbestSample] = []
    for k in active_keys:
        take = floors[k]
        selected_counts[k] = take
        selected.extend(shuffled_pools[k][:take])

    rng.shuffle(selected)
    return selected, selected_counts


def _reservoir_push(
    bucket: list[NbestSample],
    seen_count: int,
    sample: NbestSample,
    cap: int | None,
    rng: random.Random,
) -> None:
    if cap is None or len(bucket) < cap:
        bucket.append(sample)
    else:
        replace_idx = rng.randrange(seen_count)
        if replace_idx < cap:
            bucket[replace_idx] = sample


def generate_nbest_samples(
    fim_samples: Iterable[FimSample | Mapping[str, Any]],
    converter: BaseIMEConverter,
    config: NbestGenerationConfig | None = None,
) -> tuple[list[NbestSample], NbestGenerationStats]:
    """Step 3: Build Stage 2 N-best samples from FIM inputs and a converter (or cache)."""
    cfg = config or NbestGenerationConfig()
    rng = random.Random(cfg.seed)
    stats = NbestGenerationStats()

    pools: dict[str, list[NbestSample]] = {
        CATEGORY_MISCONVERSION: [],
        CATEGORY_AMBIGUOUS_CORRECT: [],
        CATEGORY_KANA_TARGET: [],
    }
    # Optional stratified sub-reservoirs for v2 (long-reading preservation & trivial-kana capping).
    long_pools: dict[str, list[NbestSample]] = {
        CATEGORY_MISCONVERSION: [],
        CATEGORY_AMBIGUOUS_CORRECT: [],
    }
    long_seen: dict[str, int] = {
        CATEGORY_MISCONVERSION: 0,
        CATEGORY_AMBIGUOUS_CORRECT: 0,
    }
    kana_nontrivial: list[NbestSample] = []
    kana_nontrivial_seen = 0
    kana_trivial: list[NbestSample] = []
    kana_trivial_seen = 0

    cap = cfg.max_samples if (cfg.max_samples is not None and cfg.max_samples > 0) else None
    has_scored_api = hasattr(converter, "convert_nbest_with_scores")

    for item in fim_samples:
        left_raw, right_raw, reading_raw, target = _extract_fields(item)
        stats.total_input_samples += 1

        reading = normalize_reading(reading_raw)
        if not reading or not target:
            stats.excluded_missing_from_topk += 1
            continue

        viterbi_scores: list[float] | None = None
        dict_flags: list[int] | None = None
        if has_scored_api:
            candidates, viterbi_scores, dict_flags = converter.convert_nbest_with_scores(  # type: ignore[attr-defined]
                reading, n=cfg.top_k
            )
        else:
            candidates = converter.convert_nbest(reading, n=cfg.top_k)

        if target not in candidates:
            stats.excluded_missing_from_topk += 1
            continue

        if len(candidates) < cfg.min_candidates:
            stats.excluded_too_few_candidates += 1
            continue

        label = candidates.index(target)
        category = _classify_stage2_sample(target=target, label=label, num_candidates=len(candidates))
        if category is None:
            stats.excluded_too_few_candidates += 1
            continue

        left = left_raw[-cfg.max_left_chars :] if cfg.max_left_chars > 0 else ""
        right = right_raw[: cfg.max_right_chars] if cfg.max_right_chars > 0 else ""

        sample = NbestSample(
            left=left,
            right=right,
            reading=reading,
            candidates=list(candidates),
            label=label,
            viterbi_scores=viterbi_scores,
            dict_flags=dict_flags,
        )
        stats.pool_counts[category] += 1

        if category == CATEGORY_KANA_TARGET and cfg.max_trivial_hiragana_ratio is not None:
            is_trivial_hira = target == reading and label == 0
            if is_trivial_hira:
                kana_trivial_seen += 1
                _reservoir_push(kana_trivial, kana_trivial_seen, sample, cap, rng)
            else:
                kana_nontrivial_seen += 1
                _reservoir_push(kana_nontrivial, kana_nontrivial_seen, sample, cap, rng)
            continue

        if (
            category in long_pools
            and cfg.min_long_ratio is not None
            and len(reading) >= cfg.long_reading_min_chars
        ):
            long_seen[category] += 1
            _reservoir_push(long_pools[category], long_seen[category], sample, cap, rng)
            continue

        _reservoir_push(pools[category], stats.pool_counts[category], sample, cap, rng)

    if cfg.max_trivial_hiragana_ratio is not None:
        # Fill kana_target prioritizing katakana & hard label>0 hiragana, capping trivial copies.
        max_total = cap if cap is not None else stats.total_input_samples
        trivial_limit = max(0, int(max_total * cfg.max_trivial_hiragana_ratio))
        rng.shuffle(kana_nontrivial)
        rng.shuffle(kana_trivial)
        pools[CATEGORY_KANA_TARGET] = kana_nontrivial + kana_trivial[:trivial_limit]

    if cfg.min_long_ratio is not None:
        for cat in (CATEGORY_MISCONVERSION, CATEGORY_AMBIGUOUS_CORRECT):
            l_items = long_pools[cat]
            s_items = pools[cat]
            if not l_items:
                continue
            rng.shuffle(l_items)
            rng.shuffle(s_items)
            if not s_items:
                pools[cat] = l_items
                continue
            # Preserve all long items up to max(min_long_ratio share, actual) and merge cleanly.
            target_total = min(
                cap if cap is not None else len(l_items) + len(s_items),
                int(len(l_items) / max(cfg.min_long_ratio, 1e-6))
                if len(l_items) < (len(s_items) * cfg.min_long_ratio)
                else len(l_items) + len(s_items),
            )
            take_long = min(len(l_items), max(int(target_total * cfg.min_long_ratio), len(l_items)))
            take_short = min(len(s_items), max(0, (cap or len(l_items) + len(s_items)) - take_long))
            merged = l_items[:take_long] + s_items[:take_short]
            rng.shuffle(merged)
            pools[cat] = merged

    selected, selected_counts = _select_by_ratio(
        pools=pools,
        ratios=cfg.sampling_ratios,
        enforce_ratio=cfg.enforce_ratio,
        max_samples=cfg.max_samples,
        rng=rng,
    )
    stats.selected_counts = selected_counts
    stats.output_samples = len(selected)
    return selected, stats


def write_nbest_jsonl(samples: Sequence[NbestSample], output_path: str | Path) -> Path:
    """Write Stage 2 N-best samples to a JSONL file."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")
    return out_file


def generate_nbest_jsonl(
    fim_jsonl_path: str | Path,
    cache_path: str | Path,
    output_path: str | Path,
    config: NbestGenerationConfig | None = None,
) -> NbestGenerationStats:
    """Generate Stage 2 JSONL from a Stage 1 FIM JSONL and a ``reading_to_nbest.jsonl`` cache."""
    fim_records = iter_fim_jsonl(fim_jsonl_path)
    converter = KotlinCLIConverter.from_cache(cache_path)
    samples, stats = generate_nbest_samples(fim_records, converter=converter, config=config)
    write_nbest_jsonl(samples, output_path)
    return stats


def run_nbest_pipeline(
    fim_jsonl_path: str | Path,
    work_dir: str | Path,
    output_path: str | Path,
    converter: BaseIMEConverter,
    config: NbestGenerationConfig | None = None,
) -> tuple[Path, Path, NbestGenerationStats]:
    """Execute the full 3-step unique-reading batch-cache pipeline end-to-end.

    1. Extract ``unique_readings.txt`` from ``fim_jsonl_path``.
    2. Build ``reading_to_nbest.jsonl`` using ``converter``.
    3. Load ``reading_to_nbest.jsonl`` via :class:`KotlinCLIConverter` and write Stage 2 JSONL.
    """
    cfg = config or NbestGenerationConfig()
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)

    readings_file = work / "unique_readings.txt"
    cache_file = work / "reading_to_nbest.jsonl"

    extract_unique_readings(fim_jsonl_path, readings_file)
    build_reading_cache(readings_file, cache_file, converter=converter, top_k=cfg.top_k)
    stats = generate_nbest_jsonl(
        fim_jsonl_path=fim_jsonl_path,
        cache_path=cache_file,
        output_path=output_path,
        config=cfg,
    )
    return readings_file, cache_file, stats


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 2 N-best dataset generator (unique-reading batch-cache pipeline)."
    )
    parser.add_argument(
        "--mode",
        choices=("extract-readings", "build-cache", "generate", "pipeline"),
        default="generate",
        help="Pipeline stage to execute (default: generate).",
    )
    parser.add_argument(
        "--fim-jsonl",
        default=None,
        help="Input Stage 1 FIM JSONL path.",
    )
    parser.add_argument(
        "--readings-file",
        default=None,
        help="Path to unique_readings.txt.",
    )
    parser.add_argument(
        "--cache-jsonl",
        default=None,
        help="Path to reading_to_nbest.jsonl cache.",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Output Stage 2 N-best JSONL path.",
    )
    parser.add_argument(
        "--work-dir",
        default=None,
        help="Working directory for intermediate files in --mode pipeline.",
    )
    parser.add_argument(
        "--converter",
        choices=("mock", "kotlin-cli"),
        default="mock",
        help="Converter backend for build-cache/pipeline modes (default: mock).",
    )
    parser.add_argument(
        "--kotlin-cli-cmd",
        nargs="+",
        default=None,
        help="Command prefix for kotlin-cli when --converter kotlin-cli is used.",
    )
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--no-enforce-ratio", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--profile",
        choices=("v1", "v2"),
        default="v1",
        help="Sampling profile: v1 (default) or v2 (cap trivial hiragana copies <=2%, ensure >=20% long readings).",
    )
    parser.add_argument("--max-trivial-hiragana-ratio", type=float, default=None)
    parser.add_argument("--min-long-ratio", type=float, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    max_trivial = (
        args.max_trivial_hiragana_ratio
        if args.max_trivial_hiragana_ratio is not None
        else (0.02 if args.profile == "v2" else None)
    )
    min_long = (
        args.min_long_ratio
        if args.min_long_ratio is not None
        else (0.20 if args.profile == "v2" else None)
    )
    config = NbestGenerationConfig(
        top_k=args.top_k,
        enforce_ratio=not args.no_enforce_ratio,
        max_samples=args.max_samples,
        seed=args.seed,
        max_trivial_hiragana_ratio=max_trivial,
        min_long_ratio=min_long,
    )

    if args.mode == "extract-readings":
        if not args.fim_jsonl or not args.readings_file:
            raise ValueError("--fim-jsonl and --readings-file are required for extract-readings.")
        readings = extract_unique_readings(args.fim_jsonl, args.readings_file)
        print(f"Extracted {len(readings)} unique readings -> {args.readings_file}")
        return

    if args.mode == "build-cache":
        if not args.readings_file or not args.cache_jsonl:
            raise ValueError("--readings-file and --cache-jsonl are required for build-cache.")
        if args.converter == "mock":
            build_reading_cache(
                args.readings_file,
                args.cache_jsonl,
                converter=MockIMEConverter(),
                top_k=args.top_k,
            )
        else:
            cli_converter = KotlinCLIConverter(cli_command=args.kotlin_cli_cmd)
            cli_converter.run_cli_batch(args.readings_file, args.cache_jsonl, n=args.top_k)
        print(f"Built N-best cache -> {args.cache_jsonl}")
        return

    if args.mode == "generate":
        if not args.fim_jsonl or not args.cache_jsonl or not args.output:
            raise ValueError("--fim-jsonl, --cache-jsonl, and --output are required for generate.")
        stats = generate_nbest_jsonl(
            fim_jsonl_path=args.fim_jsonl,
            cache_path=args.cache_jsonl,
            output_path=args.output,
            config=config,
        )
        print(
            f"Generated {stats.output_samples} Stage 2 samples "
            f"(selected={stats.selected_counts}, excluded_missing={stats.excluded_missing_from_topk}) "
            f"-> {args.output}"
        )
        return

    if args.mode == "pipeline":
        if not args.fim_jsonl or not args.work_dir or not args.output:
            raise ValueError("--fim-jsonl, --work-dir, and --output are required for pipeline.")
        if args.converter == "mock":
            converter: BaseIMEConverter = MockIMEConverter()
            _, _, stats = run_nbest_pipeline(
                fim_jsonl_path=args.fim_jsonl,
                work_dir=args.work_dir,
                output_path=args.output,
                converter=converter,
                config=config,
            )
        else:
            work = Path(args.work_dir)
            readings_file = work / "unique_readings.txt"
            cache_file = work / "reading_to_nbest.jsonl"
            extract_unique_readings(args.fim_jsonl, readings_file)
            cli_converter = KotlinCLIConverter(cli_command=args.kotlin_cli_cmd)
            cli_converter.run_cli_batch(readings_file, cache_file, n=args.top_k)
            stats = generate_nbest_jsonl(
                fim_jsonl_path=args.fim_jsonl,
                cache_path=cache_file,
                output_path=args.output,
                config=config,
            )
        print(
            f"Pipeline completed: {stats.output_samples} Stage 2 samples "
            f"(selected={stats.selected_counts}) -> {args.output}"
        )


if __name__ == "__main__":
    main()
