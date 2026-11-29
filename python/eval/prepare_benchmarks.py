"""Fetch and format AJIMEE-Bench and Anthy evaluation corpora into benchmarks/*.jsonl."""

from __future__ import annotations

import argparse
import json
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from python.data.converters.base import is_valid_hiragana_reading, normalize_reading
from python.data.generate_fim import MAX_LEFT_CHARS, MAX_RIGHT_CHARS

DEFAULT_AJIMEE_URL = (
    "https://raw.githubusercontent.com/azooKey/AJIMEE-Bench/main/JWTD_v2/v1/evaluation_items.json"
)
DEFAULT_ANTHY_BASE_URL = (
    "https://raw.githubusercontent.com/fujiwarat/anthy-unicode/main/calctrans"
)
DEFAULT_ANTHY_CORPORA: tuple[int, ...] = (1, 2, 4)

TextFetcher = Callable[[str], str]


def _default_fetch_text(url: str, timeout: float = 30.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "ime-fim-reranker/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw: bytes = resp.read()
    return raw.decode("utf-8", errors="replace")


def parse_ajimee_items(
    raw_items: Sequence[Mapping[str, Any]],
    *,
    max_left_chars: int = MAX_LEFT_CHARS,
) -> list[dict[str, Any]]:
    """Convert raw ``azooKey/AJIMEE-Bench`` JSON items into ``benchmark_ajimee.py`` JSONL format."""
    formatted: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items):
        item_index = item.get("index", idx)
        raw_left = str(
            item.get("context_text")
            or item.get("left")
            or item.get("left_context")
            or ""
        )
        left = raw_left[-max_left_chars:] if max_left_chars > 0 else ""

        raw_input = str(item.get("input") or item.get("reading") or item.get("yomi") or "")
        reading = normalize_reading(raw_input)

        raw_expected = item.get("expected_output", item.get("acceptable_answers"))
        if isinstance(raw_expected, list):
            acceptable = [str(x) for x in raw_expected if isinstance(x, str) and x]
        elif isinstance(raw_expected, str) and raw_expected:
            acceptable = [raw_expected]
        else:
            acceptable = []

        if not reading or not acceptable:
            continue

        original_text = str(item.get("original_text") or f"{raw_left}{acceptable[0]}")
        has_context = bool(raw_left.strip())

        formatted.append(
            {
                "id": f"ajimee-{item_index}",
                "left": left,
                "right": "",
                "reading": reading,
                "acceptable_answers": acceptable,
                "has_context": has_context,
                "sentence": original_text,
            }
        )
    return formatted


def parse_anthy_pipe_line(line: str) -> tuple[list[str], list[str]] | None:
    """Parse an Anthy ``calctrans/corpus.*.txt`` line of the form ``|r0|r1| |s0|s1|``."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    if not (stripped.startswith("|") and stripped.endswith("|")):
        return None

    sep_idx = stripped.find("| |")
    if sep_idx == -1:
        return None

    left_part = stripped[1:sep_idx]
    right_part = stripped[sep_idx + 3 : -1]
    reading_segs = left_part.split("|")
    surface_segs = right_part.split("|")

    if not reading_segs or len(reading_segs) != len(surface_segs):
        return None
    if any(not r or not s for r, s in zip(reading_segs, surface_segs, strict=True)):
        return None
    return reading_segs, surface_segs


def _parse_anthy_tsv_line(line: str) -> tuple[str, str, str, str] | None:
    """Fallback parser for manually prepared TSV files: ``left\\treading\\ttarget\\tright`` or ``reading\\ttarget``."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#") or "\t" not in stripped:
        return None
    parts = stripped.split("\t")
    if len(parts) >= 4:
        return parts[0], parts[1], parts[2], parts[3]
    if len(parts) == 2:
        return "", parts[0], parts[1], ""
    return None


def parse_anthy_corpus_text(
    text: str,
    *,
    source_name: str = "anthy",
    all_segments: bool = False,
    max_left_chars: int = MAX_LEFT_CHARS,
    max_right_chars: int = MAX_RIGHT_CHARS,
) -> list[dict[str, Any]]:
    """Parse Anthy evaluation corpus text into ``benchmark_anthy.py`` JSONL records."""
    records: list[dict[str, Any]] = []
    seen_sentences: set[str] = set()

    for line_idx, raw_line in enumerate(text.splitlines()):
        parsed = parse_anthy_pipe_line(raw_line)
        if parsed is not None:
            r_segs, s_segs = parsed
            full_sentence = "".join(s_segs)
            if not all_segments and full_sentence in seen_sentences:
                continue

            convertible: list[tuple[int, str, str, str, str]] = []
            for seg_idx, (r_raw, surface) in enumerate(zip(r_segs, s_segs, strict=True)):
                reading = normalize_reading(r_raw)
                if not is_valid_hiragana_reading(reading):
                    continue
                if surface == reading:
                    continue
                left_full = "".join(s_segs[:seg_idx])
                right_full = "".join(s_segs[seg_idx + 1 :])
                left = left_full[-max_left_chars:] if max_left_chars > 0 else ""
                right = right_full[:max_right_chars] if max_right_chars > 0 else ""
                convertible.append((seg_idx, left, right, reading, surface))

            if not convertible:
                continue

            if not all_segments:
                seen_sentences.add(full_sentence)
                # Prefer an interior segment with both left and right context for bidirectional eval.
                bidirectional = [c for c in convertible if c[1] and c[2]]
                chosen = bidirectional[0] if bidirectional else convertible[0]
                convertible = [chosen]

            for seg_idx, left, right, reading, surface in convertible:
                records.append(
                    {
                        "id": f"anthy-{source_name}-{line_idx:05d}-{seg_idx}",
                        "left": left,
                        "right": right,
                        "reading": reading,
                        "target": surface,
                        "acceptable_answers": [surface],
                        "sentence": full_sentence,
                        "source": source_name,
                    }
                )
            continue

        # Fallback: manual TSV file (left\treading\ttarget\tright or reading\ttarget)
        tsv = _parse_anthy_tsv_line(raw_line)
        if tsv is not None:
            left_raw, reading_raw, target, right_raw = tsv
            reading = normalize_reading(reading_raw)
            if not is_valid_hiragana_reading(reading) or not target:
                continue
            left = left_raw[-max_left_chars:] if max_left_chars > 0 else ""
            right = right_raw[:max_right_chars] if max_right_chars > 0 else ""
            records.append(
                {
                    "id": f"anthy-{source_name}-{line_idx:05d}",
                    "left": left,
                    "right": right,
                    "reading": reading,
                    "target": target,
                    "acceptable_answers": [target],
                    "sentence": f"{left_raw}{target}{right_raw}",
                    "source": source_name,
                }
            )

    return records


def _write_jsonl(records: Sequence[Mapping[str, Any]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return output_path


def prepare_ajimee(
    output_path: str | Path,
    *,
    url: str = DEFAULT_AJIMEE_URL,
    raw_file: str | Path | None = None,
    fetcher: TextFetcher | None = None,
) -> list[dict[str, Any]]:
    """Fetch (or read locally) AJIMEE-Bench JSON and save formatted ``ajimee.jsonl``."""
    if raw_file is not None:
        raw_text = Path(raw_file).read_text(encoding="utf-8")
    else:
        fetch_fn = fetcher or _default_fetch_text
        raw_text = fetch_fn(url)

    raw_data = json.loads(raw_text)
    if not isinstance(raw_data, list):
        raise TypeError("Expected AJIMEE-Bench JSON root to be a list of items.")

    items = parse_ajimee_items(raw_data)
    _write_jsonl(items, Path(output_path))
    return items


def prepare_anthy(
    output_path: str | Path,
    *,
    base_url: str = DEFAULT_ANTHY_BASE_URL,
    corpora: Sequence[int] = DEFAULT_ANTHY_CORPORA,
    raw_files: Sequence[str | Path] | None = None,
    all_segments: bool = False,
    max_items: int | None = None,
    fetcher: TextFetcher | None = None,
) -> list[dict[str, Any]]:
    """Fetch (or read locally) Anthy corpus files and save formatted ``anthy.jsonl``."""
    all_records: list[dict[str, Any]] = []
    seen_sentences: set[str] = set()

    if raw_files:
        for raw_path in raw_files:
            path = Path(raw_path)
            if not path.is_file():
                raise FileNotFoundError(f"Anthy raw file not found: {path}")
            text = path.read_text(encoding="utf-8", errors="replace")
            parsed = parse_anthy_corpus_text(
                text,
                source_name=path.stem,
                all_segments=all_segments,
            )
            for rec in parsed:
                if not all_segments and rec["sentence"] in seen_sentences:
                    continue
                seen_sentences.add(rec["sentence"])
                all_records.append(rec)
    else:
        fetch_fn = fetcher or _default_fetch_text
        base = base_url.rstrip("/")
        for corpus_idx in corpora:
            filename = f"corpus.{corpus_idx}.txt"
            url = f"{base}/{filename}"
            text = fetch_fn(url)
            parsed = parse_anthy_corpus_text(
                text,
                source_name=f"corpus{corpus_idx}",
                all_segments=all_segments,
            )
            for rec in parsed:
                if not all_segments and rec["sentence"] in seen_sentences:
                    continue
                seen_sentences.add(rec["sentence"])
                all_records.append(rec)

    if max_items is not None and max_items > 0:
        all_records = all_records[:max_items]

    _write_jsonl(all_records, Path(output_path))
    return all_records


@dataclass(frozen=True)
class BenchmarkPrepResult:
    """Summary returned by :func:`prepare_benchmarks`."""

    ajimee_path: Path | None
    ajimee_count: int
    anthy_path: Path | None
    anthy_count: int


def prepare_benchmarks(
    output_dir: str | Path,
    *,
    ajimee_url: str = DEFAULT_AJIMEE_URL,
    ajimee_raw_file: str | Path | None = None,
    skip_ajimee: bool = False,
    anthy_base_url: str = DEFAULT_ANTHY_BASE_URL,
    anthy_corpora: Sequence[int] = DEFAULT_ANTHY_CORPORA,
    anthy_raw_files: Sequence[str | Path] | None = None,
    anthy_all_segments: bool = False,
    max_anthy_items: int | None = None,
    skip_anthy: bool = False,
    fetcher: TextFetcher | None = None,
) -> BenchmarkPrepResult:
    """Prepare both AJIMEE-Bench and Anthy evaluation JSONL files in ``output_dir``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ajimee_path: Path | None = None
    ajimee_count = 0
    if not skip_ajimee:
        ajimee_path = out_dir / "ajimee.jsonl"
        ajimee_items = prepare_ajimee(
            ajimee_path,
            url=ajimee_url,
            raw_file=ajimee_raw_file,
            fetcher=fetcher,
        )
        ajimee_count = len(ajimee_items)

    anthy_path: Path | None = None
    anthy_count = 0
    if not skip_anthy:
        anthy_path = out_dir / "anthy.jsonl"
        anthy_items = prepare_anthy(
            anthy_path,
            base_url=anthy_base_url,
            corpora=anthy_corpora,
            raw_files=anthy_raw_files,
            all_segments=anthy_all_segments,
            max_items=max_anthy_items,
            fetcher=fetcher,
        )
        anthy_count = len(anthy_items)

    return BenchmarkPrepResult(
        ajimee_path=ajimee_path,
        ajimee_count=ajimee_count,
        anthy_path=anthy_path,
        anthy_count=anthy_count,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch and format AJIMEE-Bench and Anthy corpora into benchmarks/*.jsonl."
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        default="benchmarks",
        help="Destination directory for ajimee.jsonl and anthy.jsonl (default: benchmarks).",
    )
    parser.add_argument("--ajimee-url", default=DEFAULT_AJIMEE_URL)
    parser.add_argument(
        "--ajimee-raw-file",
        default=None,
        help="Optional local AJIMEE-Bench evaluation_items.json file (offline conversion).",
    )
    parser.add_argument("--skip-ajimee", action="store_true")

    parser.add_argument("--anthy-base-url", default=DEFAULT_ANTHY_BASE_URL)
    parser.add_argument(
        "--anthy-corpora",
        type=int,
        nargs="+",
        default=list(DEFAULT_ANTHY_CORPORA),
        help="Anthy corpus indices to fetch from calctrans/corpus.<N>.txt (default: 1 2 4).",
    )
    parser.add_argument(
        "--anthy-raw-file",
        nargs="+",
        default=None,
        help="Optional local Anthy corpus text/TSV file(s) for offline conversion.",
    )
    parser.add_argument(
        "--anthy-all-segments",
        action="store_true",
        help="Emit every converted bunsetsu per Anthy sentence instead of 1 representative span.",
    )
    parser.add_argument("--max-anthy-items", type=int, default=None)
    parser.add_argument("--skip-anthy", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None, *, fetcher: TextFetcher | None = None) -> None:
    args = parse_args(argv)
    result = prepare_benchmarks(
        output_dir=args.output_dir,
        ajimee_url=args.ajimee_url,
        ajimee_raw_file=args.ajimee_raw_file,
        skip_ajimee=args.skip_ajimee,
        anthy_base_url=args.anthy_base_url,
        anthy_corpora=args.anthy_corpora,
        anthy_raw_files=args.anthy_raw_file,
        anthy_all_segments=args.anthy_all_segments,
        max_anthy_items=args.max_anthy_items,
        skip_anthy=args.skip_anthy,
        fetcher=fetcher,
    )
    if result.ajimee_path is not None:
        print(f"Prepared AJIMEE-Bench: {result.ajimee_count:,} items -> {result.ajimee_path}")
    if result.anthy_path is not None:
        print(f"Prepared Anthy corpus: {result.anthy_count:,} items -> {result.anthy_path}")


if __name__ == "__main__":
    main()
