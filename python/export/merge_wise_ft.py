"""WiSE-FT interpolation and constrained model selection using the Nazuna GGUF CLI."""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from python.eval.validation import baseline_hits, gguf_scorer, load_rows, paired_metrics, top1
from python.rerank.fusion import FusionConfig

TOKENIZER_FILES = (
    "tokenizer.*",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.*",
    "merges.txt",
    "chat_template*.jinja",
    "spiece.model",
    "sentencepiece*.model",
)


def tokenizer_files(path: Path) -> dict[str, bytes]:
    files = {
        p.name: p.read_bytes()
        for pattern in TOKENIZER_FILES
        for p in path.glob(pattern)
        if p.is_file()
    }
    if not any(
        k == "tokenizer.json" or k.endswith(".model") or k.startswith("vocab.") for k in files
    ):
        raise ValueError(f"Missing tokenizer in {path}")
    return files


def load_checkpoint(path: Path):
    model, info = AutoModelForCausalLM.from_pretrained(
        str(path), local_files_only=True, torch_dtype="auto", output_loading_info=True
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise ValueError(f"Invalid checkpoint {path}: {key}={info[key]}")
    verify_tying(model)
    return model


def verify_tying(model):
    if (
        model.config.tie_word_embeddings
        and model.get_input_embeddings().weight is not model.get_output_embeddings().weight
    ):
        raise ValueError("Expected tied embedding and lm_head")


@torch.no_grad()
def interpolate(base, ft, alpha: float, embed_alpha: float):
    if not (0 <= alpha <= 1 and 0 <= embed_alpha <= 1):
        raise ValueError("Interpolation weights must be in [0, 1]")
    if base.config.tie_word_embeddings != ft.config.tie_word_embeddings:
        raise ValueError("Inconsistent tie_word_embeddings")
    verify_tying(base)
    verify_tying(ft)
    a, b = base.state_dict(), ft.state_dict()
    if a.keys() != b.keys():
        raise ValueError(f"Different state_dict keys: {a.keys() ^ b.keys()}")
    merged = copy.deepcopy(base)
    for name, tensor in merged.state_dict().items():
        if a[name].shape != b[name].shape:
            raise ValueError(f"Shape mismatch for {name}")
        if not tensor.is_floating_point():
            if not torch.equal(a[name], b[name]):
                raise ValueError(f"Non-floating buffer mismatch for {name}")
            continue
        weight = embed_alpha if name in ("model.embed_tokens.weight", "lm_head.weight") else alpha
        value = a[name].float().mul(1 - weight).add_(b[name].float(), alpha=weight)
        tensor.copy_(value.to(tensor.dtype))
    verify_tying(merged)
    return merged


def export_and_score(hf_dir, out, rows, config, args):
    env = dict(os.environ, PYTHON_BIN=sys.executable)
    if args.imatrix_file:
        env.pop("IMATRIX_CORPUS", None)
        env["IMATRIX_FILE"] = str(args.imatrix_file)
    subprocess.run(
        [
            "bash",
            str(Path(__file__).with_name("export_nazuna.sh")),
            str(hf_dir),
            str(out),
            args.tier,
        ],
        env=env,
        check=True,
    )
    path = out / f"nazuna-{args.tier}-{args.quant_type.lower()}.gguf"
    with gguf_scorer(path) as scorer:
        hits = []
        for row in rows:
            _, scores = scorer.score_with_fusion(
                row.costs, config, is_noisy=row.noisy, **row.inputs()
            )
            hits.append(row.gold_idx >= 0 and top1(scores) == row.gold_idx)
        return hits


def select_best(results, max_harm, min_empty_delta):
    eligible = [
        r for r in results if r["harm"] <= max_harm and r["empty_delta_pt"] >= min_empty_delta
    ]
    return max(eligible, key=lambda r: (r["strict"], -r["harm"], r["empty_delta_pt"]), default=None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base-model", "ft-model", "output-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--alpha", type=float)
    mode.add_argument("--sweep-alphas")
    parser.add_argument("--embed-alpha", type=float, default=0.2)
    parser.add_argument("--eval-jsonl", type=Path)
    parser.add_argument("--baseline-preds", type=Path)
    parser.add_argument("--export-gguf", action="store_true")
    parser.add_argument("--imatrix-file", type=Path)
    parser.add_argument("--fusion-config", type=Path)
    parser.add_argument("--quant-type", choices=["Q4_K_M", "Q8_0"], default="Q4_K_M")
    parser.add_argument("--tier", choices=["xsmall", "small"], default="xsmall")
    parser.add_argument("--max-harm", type=int, default=2)
    parser.add_argument("--min-empty-delta", type=float, default=-0.001)
    args = parser.parse_args(argv)
    torch.manual_seed(606)
    output = args.output_dir
    if output.exists() and any(output.iterdir()):
        parser.error("Use an empty output directory to avoid stale checkpoints")
    if args.sweep_alphas is not None:
        if not (args.eval_jsonl and args.fusion_config and args.export_gguf):
            parser.error("A sweep requires --eval-jsonl --fusion-config --export-gguf")
        alphas = list(dict.fromkeys(map(float, args.sweep_alphas.split(","))))
        rows = load_rows(args.eval_jsonl)
        config = FusionConfig.from_yaml(args.fusion_config)
    files = tokenizer_files(args.base_model)
    if files != tokenizer_files(args.ft_model):
        raise ValueError("Tokenizer files differ")
    base = load_checkpoint(args.base_model)
    ft = load_checkpoint(args.ft_model)

    def save(alpha, path):
        merged = interpolate(base, ft, alpha, args.embed_alpha)
        merged.save_pretrained(path)
        for name, data in files.items():
            (path / name).write_bytes(data)

    if args.alpha is not None:
        save(args.alpha, output)
        return

    baseline = (
        baseline_hits(rows, args.baseline_preds)
        if args.baseline_preds
        else export_and_score(args.base_model, output / "baseline", rows, config, args)
    )
    results = []
    for alpha in alphas:
        path = output / f"alpha_{alpha}"
        save(alpha, path)
        hits = export_and_score(path, path / "gguf", rows, config, args)
        results.append(dict(alpha=alpha, **paired_metrics(rows, hits, baseline)))
    best = select_best(results, args.max_harm, args.min_empty_delta)
    report = {
        "quant_type": args.quant_type,
        "embed_alpha": args.embed_alpha,
        "baseline_strict": sum(baseline) / len(rows),
        "results": results,
        "best": best,
    }
    (output / "sweep_results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    if best is None:
        raise SystemExit("No feasible interpolation. See sweep_results.json")
    shutil.copytree(output / f"alpha_{best['alpha']}", output / "best")


if __name__ == "__main__":
    main()
