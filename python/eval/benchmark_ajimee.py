"""AJIMEE-Bench evaluation script (with-context / no-context / overall, acceptable_answers)."""

from __future__ import annotations

import argparse
import json
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from python.data.converters import (
    BaseIMEConverter,
    KotlinCLIConverter,
    MockIMEConverter,
    normalize_reading,
)
from python.eval.scorer import (
    BaseRerankScorer,
    EvalExample,
    ExampleOutcome,
    ExternalCLIScorer,
    GroupMetrics,
    PyTorchFimScorer,
    aggregate_outcomes,
    evaluate_examples,
    format_metrics_markdown,
    format_win_loss_log,
)

SPLIT_WITH_CONTEXT = "Left Context"
SPLIT_NO_CONTEXT = "No Context"
SPLIT_OVERALL = "Overall"


@dataclass(frozen=True)
class AjimeeBenchmarkReport:
    """Structured output of an AJIMEE-Bench evaluation run."""

    markdown_table: str
    win_loss_log: str
    metrics: list[GroupMetrics]
    outcomes: list[ExampleOutcome]


def _load_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark file not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []

    if path.suffix.lower() == ".json":
        data = json.loads(text)
        if isinstance(data, list):
            return [dict(item) for item in data if isinstance(item, Mapping)]
        if isinstance(data, Mapping):
            for key in ("items", "data", "examples", "samples"):
                val = data.get(key)
                if isinstance(val, list):
                    return [dict(item) for item in val if isinstance(item, Mapping)]
        raise ValueError(f"Unsupported JSON structure in {path}")

    records: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if not isinstance(obj, Mapping):
            raise TypeError(f"Expected JSON object at {path}:{line_no}")
        records.append(dict(obj))
    return records


def _parse_candidates_and_scores(
    raw_candidates: Any,
    raw_scores: Any,
    *,
    reading: str,
    converter: BaseIMEConverter | None,
    top_k: int,
) -> tuple[list[str], list[float] | None]:
    if isinstance(raw_candidates, list) and raw_candidates:
        surfaces: list[str] = []
        extracted_scores: list[float] = []
        all_have_scores = True
        for item in raw_candidates[:top_k]:
            if isinstance(item, str):
                surfaces.append(item)
                all_have_scores = False
            elif isinstance(item, Mapping):
                surf = item.get("surface") or item.get("candidate") or item.get("text")
                if not isinstance(surf, str):
                    continue
                surfaces.append(surf)
                sc = item.get("score", item.get("viterbi_score"))
                if isinstance(sc, (int, float)):
                    extracted_scores.append(float(sc))
                else:
                    all_have_scores = False

        if isinstance(raw_scores, list) and len(raw_scores) >= len(surfaces):
            return surfaces, [float(x) for x in raw_scores[: len(surfaces)]]
        if all_have_scores and len(extracted_scores) == len(surfaces):
            return surfaces, extracted_scores
        return surfaces, None

    if converter is not None:
        if hasattr(converter, "convert_nbest_with_scores"):
            cands, scores, _ = converter.convert_nbest_with_scores(reading, n=top_k)
            return cands, scores
        return converter.convert_nbest(reading, n=top_k), None
    return [], None


def _parse_acceptable_answers(rec: Mapping[str, Any]) -> list[str]:
    for key in ("acceptable_answers", "answers"):
        val = rec.get(key)
        if isinstance(val, list):
            ans = [str(a) for a in val if isinstance(a, str) and a]
            if ans:
                return ans
    for key in ("answer", "target", "gold", "surface"):
        val = rec.get(key)
        if isinstance(val, str) and val:
            return [val]
    raise ValueError(f"AJIMEE record is missing acceptable answers: {rec!r}")


def load_ajimee_examples(
    data_path: str | Path,
    *,
    converter: BaseIMEConverter | None = None,
    top_k: int = 10,
) -> list[EvalExample]:
    """Load AJIMEE-Bench JSON/JSONL records into ``EvalExample`` objects."""
    records = _load_json_or_jsonl(Path(data_path))
    examples: list[EvalExample] = []

    for idx, rec in enumerate(records):
        example_id = str(rec.get("id", f"ajimee-{idx:04d}"))
        left = str(
            rec.get("left")
            or rec.get("left_context")
            or rec.get("preceding_context")
            or rec.get("context")
            or ""
        )
        right = str(rec.get("right") or rec.get("right_context") or "")
        reading_raw = str(
            rec.get("reading") or rec.get("yomi") or rec.get("input") or rec.get("hiragana") or ""
        )
        reading = normalize_reading(reading_raw)
        acceptable = _parse_acceptable_answers(rec)

        candidates, viterbi_scores = _parse_candidates_and_scores(
            rec.get("candidates"),
            rec.get("viterbi_scores", rec.get("scores")),
            reading=reading,
            converter=converter,
            top_k=top_k,
        )

        if "has_context" in rec:
            group = SPLIT_WITH_CONTEXT if bool(rec["has_context"]) else SPLIT_NO_CONTEXT
        elif rec.get("split") in ("with_context", "left_context", SPLIT_WITH_CONTEXT):
            group = SPLIT_WITH_CONTEXT
        elif rec.get("split") in ("no_context", "without_context", SPLIT_NO_CONTEXT):
            group = SPLIT_NO_CONTEXT
        else:
            group = SPLIT_WITH_CONTEXT if left.strip() else SPLIT_NO_CONTEXT

        examples.append(
            EvalExample(
                example_id=example_id,
                left=left,
                right=right,
                reading=reading,
                candidates=candidates,
                acceptable_answers=acceptable,
                viterbi_scores=viterbi_scores,
                group=group,
            )
        )
    return examples


def run_ajimee_benchmark(
    examples: Sequence[EvalExample],
    scorer: BaseRerankScorer,
    *,
    w1: float = 1.0,
    w2: float = 0.0,
    max_log_examples: int = 20,
) -> AjimeeBenchmarkReport:
    """Evaluate AJIMEE-Bench across Left Context / No Context / Overall splits."""
    overall_metrics, outcomes = evaluate_examples(
        examples,
        scorer=scorer,
        group_name=SPLIT_OVERALL,
        w1=w1,
        w2=w2,
    )
    with_ctx_outcomes = [o for o in outcomes if o.group == SPLIT_WITH_CONTEXT]
    no_ctx_outcomes = [o for o in outcomes if o.group == SPLIT_NO_CONTEXT]

    metrics = [
        aggregate_outcomes(with_ctx_outcomes, group_name=SPLIT_WITH_CONTEXT),
        aggregate_outcomes(no_ctx_outcomes, group_name=SPLIT_NO_CONTEXT),
        overall_metrics,
    ]
    markdown_table = format_metrics_markdown(metrics)
    win_loss_log = format_win_loss_log(outcomes, max_examples=max_log_examples)
    return AjimeeBenchmarkReport(
        markdown_table=markdown_table,
        win_loss_log=win_loss_log,
        metrics=metrics,
        outcomes=outcomes,
    )


def _build_scorer_from_args(args: argparse.Namespace) -> BaseRerankScorer:
    if args.scorer_cmd:
        return ExternalCLIScorer(shlex.split(args.scorer_cmd), alpha=args.alpha)
    if args.model_dir:
        return PyTorchFimScorer.from_pretrained(
            model_dir=args.model_dir,
            tokenizer_dir=args.tokenizer_dir,
            device=args.device,
            alpha=args.alpha,
            seq_len=args.seq_len,
        )
    raise ValueError("Either --model-dir or --scorer-cmd must be specified.")


def _build_converter_from_args(args: argparse.Namespace) -> BaseIMEConverter | None:
    if args.converter_cache:
        return KotlinCLIConverter.from_cache(args.converter_cache)
    if args.converter == "mock":
        return MockIMEConverter()
    return None


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate reranker on AJIMEE-Bench.")
    parser.add_argument("--data", "-d", required=True, help="AJIMEE-Bench JSON or JSONL file.")
    parser.add_argument("--model-dir", default=None, help="HF model directory for PyTorchFimScorer.")
    parser.add_argument("--tokenizer-dir", default=None, help="Optional separate tokenizer dir.")
    parser.add_argument(
        "--scorer-cmd",
        default=None,
        help="External JSONL scorer CLI command (e.g., Phase 6 C++ main_cli).",
    )
    parser.add_argument(
        "--converter-cache",
        default=None,
        help="Optional reading_to_nbest.jsonl cache if benchmark lacks candidates.",
    )
    parser.add_argument(
        "--converter",
        choices=("none", "mock"),
        default="mock",
        help="Fallback converter when candidates are absent from dataset (default: mock).",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--seq-len", type=int, default=192)
    parser.add_argument("--w1", type=float, default=1.0, help="Weight for Z(neural).")
    parser.add_argument("--w2", type=float, default=0.0, help="Weight for Z(viterbi).")
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-log-examples", type=int, default=20)
    parser.add_argument("--output-markdown", default=None, help="Optional path to save Markdown report.")
    parser.add_argument("--output-log", default=None, help="Optional path to save Win/Loss log.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    converter = _build_converter_from_args(args)
    examples = load_ajimee_examples(args.data, converter=converter, top_k=args.top_k)

    with _build_scorer_from_args(args) as scorer:
        report = run_ajimee_benchmark(
            examples,
            scorer=scorer,
            w1=args.w1,
            w2=args.w2,
            max_log_examples=args.max_log_examples,
        )

    full_md = f"## AJIMEE-Bench Evaluation\n\n{report.markdown_table}\n\n{report.win_loss_log}\n"
    print(full_md)

    if args.output_markdown:
        out_md = Path(args.output_markdown)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(report.markdown_table + "\n", encoding="utf-8")

    if args.output_log:
        out_log = Path(args.output_log)
        out_log.parent.mkdir(parents=True, exist_ok=True)
        out_log.write_text(report.win_loss_log + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
