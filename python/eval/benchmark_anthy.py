"""Anthy evaluation corpus benchmark comparing Bidirectional (Left+Right) vs Left-Only context."""

from __future__ import annotations

import argparse
import shlex
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from python.data.converters import (
    BaseIMEConverter,
    KotlinCLIConverter,
    MockIMEConverter,
    normalize_reading,
)
from python.eval.benchmark_ajimee import (
    _load_json_or_jsonl,
    _parse_acceptable_answers,
    _parse_candidates_and_scores,
)
from python.eval.scorer import (
    BaseRerankScorer,
    EvalExample,
    ExampleOutcome,
    ExternalCLIScorer,
    GroupMetrics,
    PyTorchFimScorer,
    evaluate_examples,
    format_metrics_markdown,
    format_win_loss_log,
)

MODE_BIDIRECTIONAL = "Bidirectional (Left+Right)"
MODE_LEFT_ONLY = "Left Context Only"


@dataclass(frozen=True)
class AnthyBenchmarkReport:
    """Structured output of an Anthy evaluation run."""

    markdown_table: str
    win_loss_log: str
    metrics: list[GroupMetrics]
    outcomes_by_mode: dict[str, list[ExampleOutcome]]


def load_anthy_examples(
    data_path: str | Path,
    *,
    converter: BaseIMEConverter | None = None,
    top_k: int = 10,
) -> list[EvalExample]:
    """Load Anthy evaluation corpus JSON/JSONL records into ``EvalExample`` objects."""
    records = _load_json_or_jsonl(Path(data_path))
    examples: list[EvalExample] = []

    for idx, rec in enumerate(records):
        example_id = str(rec.get("id", f"anthy-{idx:04d}"))
        left = str(rec.get("left") or rec.get("left_context") or "")
        right = str(rec.get("right") or rec.get("right_context") or "")
        reading_raw = str(rec.get("reading") or rec.get("yomi") or rec.get("hiragana") or "")
        reading = normalize_reading(reading_raw)
        acceptable = _parse_acceptable_answers(rec)

        candidates, viterbi_scores = _parse_candidates_and_scores(
            rec.get("candidates"),
            rec.get("viterbi_scores", rec.get("scores")),
            reading=reading,
            converter=converter,
            top_k=top_k,
        )

        examples.append(
            EvalExample(
                example_id=example_id,
                left=left,
                right=right,
                reading=reading,
                candidates=candidates,
                acceptable_answers=acceptable,
                viterbi_scores=viterbi_scores,
                group=MODE_BIDIRECTIONAL,
            )
        )
    return examples


def run_anthy_benchmark(
    examples: Sequence[EvalExample],
    scorer: BaseRerankScorer,
    *,
    w1: float = 1.0,
    w2: float = 0.0,
    max_log_examples: int = 20,
) -> AnthyBenchmarkReport:
    """Evaluate Anthy corpus under both Bidirectional (Left+Right) and Left-Only contexts."""
    bi_examples = [replace(ex, group=MODE_BIDIRECTIONAL) for ex in examples]
    left_only_examples = [replace(ex, right="", group=MODE_LEFT_ONLY) for ex in examples]

    bi_metrics, bi_outcomes = evaluate_examples(
        bi_examples,
        scorer=scorer,
        group_name=MODE_BIDIRECTIONAL,
        w1=w1,
        w2=w2,
    )
    left_metrics, left_outcomes = evaluate_examples(
        left_only_examples,
        scorer=scorer,
        group_name=MODE_LEFT_ONLY,
        w1=w1,
        w2=w2,
    )

    metrics = [bi_metrics, left_metrics]
    markdown_table = format_metrics_markdown(metrics)

    bi_log = format_win_loss_log(bi_outcomes, max_examples=max_log_examples)
    left_log = format_win_loss_log(left_outcomes, max_examples=max_log_examples)

    # Also log cases where right-side context specifically flipped correctness.
    right_ctx_gains: list[str] = []
    for bi_out, lo_out in zip(bi_outcomes, left_outcomes, strict=True):
        if bi_out.reranked_correct and not lo_out.reranked_correct:
            right_ctx_gains.append(
                f"- [RIGHT_CTX_WIN] id={bi_out.example_id} | "
                f"ctx=`{bi_out.left}`[{bi_out.reading}]`{bi_out.right}` | "
                f"left_only=`{lo_out.reranked_pred}` -> bidirectional=`{bi_out.reranked_pred}` | "
                f"gold={bi_out.acceptable_answers}"
            )

    log_sections = [
        f"## {MODE_BIDIRECTIONAL}\n{bi_log}",
        f"## {MODE_LEFT_ONLY}\n{left_log}",
    ]
    if right_ctx_gains:
        log_sections.append(
            "## Right-Context Gains (Bidirectional Correct vs Left-Only Wrong)\n"
            + "\n".join(right_ctx_gains[:max_log_examples])
        )

    return AnthyBenchmarkReport(
        markdown_table=markdown_table,
        win_loss_log="\n\n".join(log_sections),
        metrics=metrics,
        outcomes_by_mode={
            MODE_BIDIRECTIONAL: bi_outcomes,
            MODE_LEFT_ONLY: left_outcomes,
        },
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
    parser = argparse.ArgumentParser(
        description="Evaluate reranker on Anthy corpus (Bidirectional vs Left-Only)."
    )
    parser.add_argument("--data", "-d", required=True, help="Anthy JSON or JSONL evaluation file.")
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
        help="Optional reading_to_nbest.jsonl cache if corpus lacks candidates.",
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
    examples = load_anthy_examples(args.data, converter=converter, top_k=args.top_k)

    with _build_scorer_from_args(args) as scorer:
        report = run_anthy_benchmark(
            examples,
            scorer=scorer,
            w1=args.w1,
            w2=args.w2,
            max_log_examples=args.max_log_examples,
        )

    full_md = f"## Anthy Corpus Evaluation\n\n{report.markdown_table}\n\n{report.win_loss_log}\n"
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
