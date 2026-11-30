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


def load_nbest_cache(cache_path: str | Path) -> dict[str, list[str]]:
    """Load a ``reading_to_nbest.jsonl`` cache file into a dict.

    Supports both string candidate lists (``{"reading": "はし", "candidates": ["橋", "箸"]}``)
    and object candidate lists (``{"reading": "はし", "candidates": [{"surface": "橋", ...}]}``).
    """
    path = Path(cache_path)
    if not path.is_file():
        raise FileNotFoundError(f"N-best cache file not found: {path}")

    cache: dict[str, list[str]] = {}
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
            surfaces = [
                surface
                for item in raw_candidates
                if (surface := _extract_candidate_surface(item)) is not None
            ]
            cache[norm] = deduplicate_preserve_order(surfaces)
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
    ) -> None:
        self._cache: dict[str, list[str]] = {}
        self.cache_path: Path | None = Path(cache_path) if cache_path is not None else None
        self.cli_command: list[str] | None = list(cli_command) if cli_command is not None else None

        if self.cache_path is not None and self.cache_path.is_file():
            self._cache.update(load_nbest_cache(self.cache_path))

        if cache is not None:
            for reading, candidates in cache.items():
                norm = normalize_reading(reading)
                if norm:
                    self._cache[norm] = deduplicate_preserve_order(candidates)

    @classmethod
    def from_cache(
        cls,
        cache_path: str | Path,
        *,
        cli_command: Sequence[str] | None = None,
    ) -> KotlinCLIConverter:
        """Instantiate a converter by loading an existing ``reading_to_nbest.jsonl`` file."""
        loaded = load_nbest_cache(cache_path)
        return cls(cache=loaded, cache_path=cache_path, cli_command=cli_command)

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
            self._cache = load_nbest_cache(out_path)
        return out_path
