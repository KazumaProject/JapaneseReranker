"""Cache-backed converter and CLI wrapper for kotlin-kana-kanji-converter."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

from .base import BaseIMEConverter, deduplicate_preserve_order, normalize_reading


def _extract_candidate_surface(item: object) -> str | None:
    if isinstance(item, str):
        return item
    if isinstance(item, Mapping):
        for key in ("surface", "candidate", "text", "word"):
            value = item.get(key)
            if isinstance(value, str):
                return value
    return None


def load_nbest_cache_with_scores(
    cache_path: str | Path,
) -> tuple[dict[str, list[str]], dict[str, list[float]], dict[str, list[int]]]:
    """Load a ``reading_to_nbest.jsonl`` cache file with optional engine costs and dict flags.

    Returns:
        ``(candidates_by_reading, viterbi_scores_by_reading, dict_flags_by_reading)``, where
        ``viterbi_scores`` are negated costs (higher = better) when ``costs`` are present.
    """
    path = Path(cache_path)
    if not path.is_file():
        raise FileNotFoundError(f"N-best cache file not found: {path}")

    cache: dict[str, list[str]] = {}
    scores_cache: dict[str, list[float]] = {}
    flags_cache: dict[str, list[int]] = {}

    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            if not isinstance(record, Mapping):
                raise TypeError(f"Invalid JSON object at {path}:{line_no}")
            reading = record.get("reading")
            if reading is None:
                reading = record.get("input")
            raw_candidates = record.get("candidates")
            if not isinstance(reading, str) or not isinstance(raw_candidates, Sequence):
                raise TypeError(
                    f"Expected 'reading'/'input' (str) and 'candidates' (list) at {path}:{line_no}"
                )
            norm = normalize_reading(reading)
            if not norm:
                continue

            raw_costs = record.get("costs")
            raw_flags = record.get("dict_flags")
            has_costs = isinstance(raw_costs, Sequence) and not isinstance(raw_costs, (str, bytes))
            has_flags = isinstance(raw_flags, Sequence) and not isinstance(raw_flags, (str, bytes))

            seen: set[str] = set()
            surfaces: list[str] = []
            neg_costs: list[float] = []
            flags: list[int] = []
            for idx, item in enumerate(raw_candidates):
                surface = _extract_candidate_surface(item)
                if not surface or surface in seen:
                    continue
                seen.add(surface)
                surfaces.append(surface)
                if has_costs and idx < len(raw_costs):
                    neg_costs.append(-float(raw_costs[idx]))
                if has_flags and idx < len(raw_flags):
                    flags.append(int(raw_flags[idx]))

            cache[norm] = surfaces
            if has_costs and len(neg_costs) == len(surfaces):
                scores_cache[norm] = neg_costs
            if has_flags and len(flags) == len(surfaces):
                flags_cache[norm] = flags

    return cache, scores_cache, flags_cache


def load_nbest_cache(cache_path: str | Path) -> dict[str, list[str]]:
    """Load a ``reading_to_nbest.jsonl`` cache file into a dict.

    Supports both string candidate lists (``{"reading": "はし", "candidates": ["橋", "箸"]}``)
    and object candidate lists (``{"reading": "はし", "candidates": [{"surface": "橋", ...}]}``).
    """
    cache, _, _ = load_nbest_cache_with_scores(cache_path)
    return cache


def save_nbest_cache(
    cache: Mapping[str, Sequence[str]],
    cache_path: str | Path,
) -> Path:
    """Write a reading -> candidates mapping to ``reading_to_nbest.jsonl``."""
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for reading in sorted(cache.keys()):
            norm = normalize_reading(reading)
            if not norm:
                continue
            candidates = deduplicate_preserve_order(cache[reading])
            payload = {"reading": norm, "candidates": candidates}
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return path


class KotlinCLIConverter(BaseIMEConverter):
    """IME converter backed by a ``reading_to_nbest.jsonl`` cache and optional Kotlin CLI.

    In the Stage 2 batch-cache workflow:
    1. Python extracts unique readings into ``unique_readings.txt``.
    2. ``kotlin-cli`` (``kotlin-kana-kanji-converter``) batch-converts them into
       ``reading_to_nbest.jsonl`` (either externally or via :meth:`run_cli_batch`).
    3. ``KotlinCLIConverter`` serves O(1) dictionary lookups from that JSONL cache.
    """

    def __init__(
        self,
        cache: Mapping[str, Sequence[str]] | None = None,
        *,
        cache_path: str | Path | None = None,
        cli_command: Sequence[str] | None = None,
        scores_cache: Mapping[str, Sequence[float]] | None = None,
        dict_flags_cache: Mapping[str, Sequence[int]] | None = None,
    ) -> None:
        self._cache: dict[str, list[str]] = {}
        self._scores: dict[str, list[float]] = {}
        self._dict_flags: dict[str, list[int]] = {}
        self.cache_path: Path | None = Path(cache_path) if cache_path is not None else None
        self.cli_command: list[str] | None = list(cli_command) if cli_command is not None else None

        if self.cache_path is not None and self.cache_path.is_file():
            loaded_cands, loaded_scores, loaded_flags = load_nbest_cache_with_scores(self.cache_path)
            self._cache.update(loaded_cands)
            self._scores.update(loaded_scores)
            self._dict_flags.update(loaded_flags)

        if cache is not None:
            for reading, candidates in cache.items():
                norm = normalize_reading(reading)
                if norm:
                    self._cache[norm] = deduplicate_preserve_order(candidates)
        if scores_cache is not None:
            for reading, scs in scores_cache.items():
                norm = normalize_reading(reading)
                if norm:
                    self._scores[norm] = [float(x) for x in scs]
        if dict_flags_cache is not None:
            for reading, flgs in dict_flags_cache.items():
                norm = normalize_reading(reading)
                if norm:
                    self._dict_flags[norm] = [int(x) for x in flgs]

    @classmethod
    def from_cache(
        cls,
        cache_path: str | Path,
        *,
        cli_command: Sequence[str] | None = None,
    ) -> KotlinCLIConverter:
        """Instantiate a converter by loading an existing ``reading_to_nbest.jsonl`` file."""
        loaded, scores, flags = load_nbest_cache_with_scores(cache_path)
        return cls(
            cache=loaded,
            cache_path=cache_path,
            cli_command=cli_command,
            scores_cache=scores,
            dict_flags_cache=flags,
        )

    def __len__(self) -> int:
        return len(self._cache)

    def __contains__(self, reading: str) -> bool:
        return normalize_reading(reading) in self._cache

    def convert_nbest(self, reading: str, n: int = 10) -> list[str]:
        if n <= 0:
            return []
        norm = normalize_reading(reading)
        if not norm:
            return []
        candidates = self._cache.get(norm)
        if not candidates:
            return []
        return list(candidates[:n])

    def convert_nbest_with_scores(
        self, reading: str, n: int = 10
    ) -> tuple[list[str], list[float] | None, list[int] | None]:
        """Return ``(candidates, viterbi_scores, dict_flags)`` for ``reading``."""
        cands = self.convert_nbest(reading, n=n)
        if not cands:
            return [], None, None
        norm = normalize_reading(reading)
        scores = self._scores.get(norm)
        flags = self._dict_flags.get(norm)
        out_scores = list(scores[: len(cands)]) if scores and len(scores) >= len(cands) else None
        out_flags = list(flags[: len(cands)]) if flags and len(flags) >= len(cands) else None
        return cands, out_scores, out_flags

    def run_cli_batch(
        self,
        readings_file: str | Path,
        output_cache_path: str | Path,
        *,
        n: int = 10,
        timeout: float | None = None,
        reload_cache: bool = True,
    ) -> Path:
        """Invoke the configured ``kotlin-cli`` executable to batch-convert ``readings_file``.

        The CLI is invoked as::

            <cli_command...> --input <readings_file> --output <output_cache_path> --top-k <n>
        """
        if not self.cli_command:
            raise RuntimeError(
                "cli_command is not configured. Pass cli_command=[...] when constructing "
                "KotlinCLIConverter, or provide a pre-generated reading_to_nbest.jsonl cache."
            )

        in_path = Path(readings_file)
        if not in_path.is_file():
            raise FileNotFoundError(f"Unique readings file not found: {in_path}")

        out_path = Path(output_cache_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            *self.cli_command,
            "--input",
            str(in_path),
            "--output",
            str(out_path),
            "--top-k",
            str(n),
        ]
        completed = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"kotlin-cli failed with exit code {completed.returncode}: "
                f"{completed.stderr.strip() or completed.stdout.strip()}"
            )
        if not out_path.is_file():
            raise RuntimeError(f"kotlin-cli completed but did not create output file: {out_path}")

        if reload_cache:
            self.cache_path = out_path
            loaded, scores, flags = load_nbest_cache_with_scores(out_path)
            self._cache = loaded
            self._scores = scores
            self._dict_flags = flags
        return out_path
