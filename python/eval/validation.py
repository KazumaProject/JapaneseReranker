"""Stage 2 rows and paired, strict Top-1 evaluation on development data."""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from python.eval.scorer import BaseRerankScorer, ExternalCLIScorer
from python.train.style import STYLE_STANDARD

_CLI = Path(__file__).resolve().parents[2] / "cpp/build/ime_reranker_cli"
_LOCKED = re.compile(r"ajimee|anthy|(?:^|[_. /-])(?:locked|test)(?:$|[_. /-])", re.IGNORECASE)


def check_split(path: Path, record: dict | None = None, *, allow_train: bool = False) -> None:
    """Reject named locked benchmarks and explicit non-development split metadata."""
    if record is None:
        names = [path.name, path.resolve().name]
        if not allow_train and any(
            re.search(r"(?:^|[_.-])train(?:ing)?(?:$|[_.-])", name, re.IGNORECASE) for name in names
        ):
            raise ValueError(f"Use a Dev or Val split for evaluation: {path}")
        names.extend(
            part
            for part in path.resolve().parts[:-1]
            if part.lower() in {"test", "locked", "ajimee", "ajimee_v2", "anthy"}
        )
    else:
        names = [
            str(record.get(k, ""))
            for k in ("dataset", "benchmark", "source", "split", "id", "example_id", "group")
        ]
        split = str(record.get("split", "")).lower()
        if (
            split
            and split not in ("dev", "val", "validation")
            and not (allow_train and split == "train")
        ):
            raise ValueError(f"Unexpected split {split!r} in {path}")
    if any(_LOCKED.search(name) for name in names):
        raise ValueError(f"Locked test data cannot be used for fitting: {path}")


def _expand_data_paths(path: Path) -> list[Path]:
    if path.is_dir():
        files = sorted(
            p for p in path.iterdir() if p.is_file() and p.suffix.lower() in (".jsonl", ".parquet")
        )
        if not files:
            raise FileNotFoundError(f"No .jsonl or .parquet files found in directory: {path}")
        return files
    return [path]


def records(path: Path, *, allow_train: bool = False) -> Iterator[dict]:
    for target in _expand_data_paths(path):
        check_split(target, allow_train=allow_train)
        if target.suffix.lower() == ".parquet":
            import pyarrow.parquet as pq

            table = pq.read_table(target)
            for row in table.to_pylist():
                check_split(target, row, allow_train=allow_train)
                yield row
        else:
            with target.open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        row = json.loads(line)
                        check_split(target, row, allow_train=allow_train)
                        yield row


@dataclass(frozen=True)
class Row:
    example_id: str
    left: str
    right: str
    reading: str
    style: str
    candidates: list[str]
    gold_idx: int
    gold: str
    costs: list[float]
    noisy: bool

    @property
    def context(self) -> bool:
        return bool(self.left or self.right)

    def inputs(self) -> dict:
        return {
            "left": self.left,
            "right": self.right,
            "reading": self.reading,
            "candidates": self.candidates,
            "style": self.style,
        }

    @classmethod
    def parse(cls, data: dict, index: int) -> Row:
        cands = data["candidates"]
        if not isinstance(cands, list) or not all(isinstance(c, str) and c for c in cands):
            raise ValueError(f"Invalid candidates at row {index}")
        target = data.get("gold", data.get("target"))
        label = data.get("gold_idx", data.get("label"))
        if label is None:
            if target is None:
                raise ValueError(f"Missing gold at row {index}")
            label = cands.index(target) if target in cands else -1
        label = int(label)
        if label < -1 or label >= len(cands):
            raise ValueError(f"Invalid label at row {index}")
        costs = data.get("costs", data.get("viterbi_costs"))
        if costs is None:
            # Stage 2 stores negative costs (higher is better).
            costs = [-float(v) for v in (data.get("viterbi_scores") or [0] * len(cands))]
        costs = list(map(float, costs))
        if len(costs) != len(cands) or not all(map(math.isfinite, costs)):
            raise ValueError(f"Invalid Viterbi costs at row {index}")
        return cls(
            str(data.get("example_id", data.get("id", index))),
            data.get("left", ""),
            data.get("right", ""),
            data.get("reading", ""),
            data.get("style", STYLE_STANDARD),
            cands,
            label,
            cands[label] if label >= 0 else target or "",
            costs,
            bool(data.get("is_noisy")),
        )


def load_rows(path: Path) -> list[Row]:
    rows = [Row.parse(data, i) for i, data in enumerate(records(path))]
    if not rows:
        raise ValueError(f"No evaluation rows in {path}")
    return rows


def gguf_scorer(path: Path) -> ExternalCLIScorer:
    return ExternalCLIScorer(
        [os.environ.get("IME_RERANKER_CLI", str(_CLI)), "-m", str(path)], alpha=0.0
    )


def top1(scores: Sequence[float]) -> int:
    return max(range(len(scores)), key=scores.__getitem__, default=-1)


def baseline_hits(rows: list[Row], path: Path) -> list[bool]:
    hits = []
    for row, pred in zip(rows, records(path), strict=True):
        ident = pred.get("example_id", pred.get("id", row.example_id))
        if str(ident) != row.example_id or any(
            k in pred and pred[k] != getattr(row, k)
            for k in ("left", "right", "reading", "candidates", "gold_idx", "style")
        ):
            raise ValueError(f"Misaligned baseline at {row.example_id}")
        value = next(
            (
                pred[k]
                for k in (
                    "gguf_fused_top1",
                    "pred_idx",
                    "top1",
                    "reranked_pred",
                    "pred",
                    "prediction",
                )
                if k in pred
            ),
            None,
        )
        if isinstance(value, str):
            hits.append(row.gold_idx >= 0 and value == row.gold)
        elif isinstance(value, int) and -1 <= value < len(row.candidates):
            hits.append(row.gold_idx >= 0 and value == row.gold_idx)
        else:
            raise ValueError(f"Invalid baseline prediction at {row.example_id}")
    return hits


def paired_metrics(rows: list[Row], hits: list[bool], baseline: list[bool]) -> dict:
    """Harm counts previously correct rows lost. Deltas are percentage points."""
    wins = losses = empty = empty_net = 0
    for row, hit, old in zip(rows, hits, baseline, strict=True):
        wins += int(hit and not old)
        losses += int(old and not hit)
        if not row.context:
            empty += 1
            empty_net += int(hit) - int(old)
    return {
        "strict": sum(hits) / max(1, len(rows)),
        "wins": wins,
        "losses": losses,
        "net": wins - losses,
        "harm": losses,
        "empty_delta_pt": 100 * empty_net / max(1, empty),
    }


def score_row(scorer: BaseRerankScorer, row: Row) -> list[float]:
    scores = scorer.score_candidates(**row.inputs())
    if len(scores) != len(row.candidates) or not all(map(math.isfinite, scores)):
        raise ValueError(f"Invalid scores at {row.example_id}")
    return scores
