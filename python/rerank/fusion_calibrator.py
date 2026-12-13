"""Fit gated fusion on a single cached pass of quantized development scores."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from dataclasses import asdict, replace
from pathlib import Path

import torch
import yaml

from python.eval.validation import Row, baseline_hits, gguf_scorer, load_rows, paired_metrics
from python.rerank.fusion import FusionConfig, fuse_scores

BOUNDS = {
    "T": (0.25, 4.0),
    "gamma": (-2.0, 2.0),
    "w_ctx_present": (0.1, 2.0),
    "w_ctx_empty": (0.0, 2.0),
    "w_viterbi_ctx": (0.0, 2.0),
    "w_viterbi_empty": (0.0, 3.0),
    "w_viterbi_noisy": (0.0, 4.0),
    "theta_H": (0.0, 1.0),
    "k": (0.0, 16.0),
}


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cached_scores(rows: list[Row], model: Path, cache: Path | None):
    """Reject stale or reordered caches, including changed context/style or model."""
    fingerprint = file_hash(model) if cache else None

    def key(row):
        inputs = json.dumps(row.inputs(), sort_keys=True).encode()
        return hashlib.sha256(inputs).hexdigest()

    if cache is not None and cache.exists():
        results = []
        with cache.open(encoding="utf-8") as stream:
            for row, line in zip(rows, stream, strict=True):
                entry = json.loads(line)
                if entry["model_sha256"] != fingerprint or entry["inputs_sha256"] != key(row):
                    raise ValueError(f"Stale score cache {cache} at {row.example_id}")
                results.append((entry["scores"], entry["lengths"]))
    else:
        with gguf_scorer(model) as scorer:
            results = [scorer.score_candidates_with_lengths(**row.inputs()) for row in rows]
    for row, (scores, lengths) in zip(rows, results, strict=True):
        if (
            len(scores) != len(row.candidates)
            or len(lengths) != len(scores)
            or not all(map(math.isfinite, scores))
            or any(not isinstance(n, int) or n < 1 for n in lengths)
        ):
            raise ValueError(f"Invalid scores/lengths at {row.example_id}")
    if cache is not None and not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        with cache.open("x", encoding="utf-8") as out:
            for row, (scores, lengths) in zip(rows, results, strict=True):
                entry = {
                    "example_id": row.example_id,
                    "model_sha256": fingerprint,
                    "inputs_sha256": key(row),
                    "scores": scores,
                    "lengths": lengths,
                }
                out.write(json.dumps(entry) + "\n")
    return results


class Calibration:
    """Vectorized objectives on a fixed pool. Padding never contributes to entropy or margins."""

    def __init__(self, rows, results, baseline):
        self.rows = rows
        self.baseline = baseline
        self.old = torch.tensor(baseline, dtype=torch.bool)
        self.empty = torch.tensor([not r.context for r in rows])
        self.noisy = torch.tensor([r.noisy for r in rows])
        self.labels = torch.tensor([r.gold_idx for r in rows])
        shape = (len(rows), max(2, max(len(r.candidates) for r in rows)))
        self.valid = torch.zeros(shape, dtype=torch.bool)
        self.scores = torch.zeros(shape)
        self.lengths = torch.zeros(shape)
        self.costs = torch.zeros(shape)
        for i, (row, (scores, lengths)) in enumerate(zip(rows, results, strict=True)):
            n = len(row.candidates)
            # Give an empty pool one dummy slot so softmax is defined. Its label is -1.
            self.valid[i, : max(n, 1)] = True
            self.scores[i, :n] = torch.tensor(scores)
            self.lengths[i, :n] = torch.tensor(lengths)
            self.costs[i, :n] = torch.tensor(row.costs)
        self.has_margin = self.valid.sum(-1) > 1
        self.n_empty = max(1, int(self.empty.sum()))

    def evaluate(self, config):
        fused = fuse_scores(
            self.scores,
            self.lengths,
            self.costs,
            config,
            has_context=~self.empty,
            is_noisy=self.noisy,
            valid_mask=self.valid,
        )
        hits = fused.argmax(-1) == self.labels
        top = fused.topk(2, dim=1).values
        margin = (top[:, 0] - top[:, 1]).masked_fill(~self.has_margin, 0).mean()
        return hits, float(margin)

    @torch.inference_mode()
    def optimize(self, *, max_harm=2, min_empty_delta=0.0, starts=16, seed=606):
        if starts < 1 or max_harm < 0 or not math.isfinite(min_empty_delta):
            raise ValueError("Invalid search settings")

        def objective(cfg):
            hits, margin = self.evaluate(cfg)
            harm = int((self.old & ~hits).sum())
            delta = 100 * int(((hits.int() - self.old.int()) * self.empty).sum()) / self.n_empty
            violation = max(0, harm - max_harm) + max(0.0, min_empty_delta - delta)
            # Lexicographic hard penalty, then strict hits, then average winning margin.
            return -violation, int(hits.sum()), margin

        best = None
        for start in range(starts):
            rng = random.Random(seed + start)
            if start == 0:
                cfg = FusionConfig(k=0, w_ctx_present=2, w_ctx_empty=2)
            elif start == 1:
                cfg = FusionConfig()
            else:
                params = {k: rng.uniform(lo, hi) for k, (lo, hi) in BOUNDS.items()}
                params["w_ctx_empty"] *= params["w_ctx_present"] / 2
                cfg = FusionConfig(**params)
            value = objective(cfg)
            keys = list(BOUNDS)
            for power in range(2, 11):
                rng.shuffle(keys)
                for name in keys:
                    lo, hi = BOUNDS[name]
                    step = (hi - lo) / 2**power
                    center = getattr(cfg, name)
                    for trial in (max(lo, center - step), min(hi, center + step)):
                        candidate = replace(cfg, **{name: trial})
                        if candidate.w_ctx_empty > candidate.w_ctx_present or trial == center:
                            continue
                        score = objective(candidate)
                        if score > value:
                            value, cfg = score, candidate
            if best is None or value > best[0]:
                best = value, cfg
        value, cfg = best
        hits, margin = self.evaluate(cfg)
        metrics = paired_metrics(self.rows, hits.tolist(), self.baseline)
        metrics["mean_margin"] = margin
        if value[0] < 0:
            raise ValueError(f"No feasible fusion found. Closest trial: {metrics}")
        return cfg, metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("val-jsonl", "gguf-model", "baseline-preds", "output-yaml"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--max-harm", type=int, default=2)
    parser.add_argument("--min-empty-delta", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=606)
    parser.add_argument("--starts", type=int, default=16)
    parser.add_argument("--cache-scores", type=Path)
    args = parser.parse_args(argv)
    rows = load_rows(args.val_jsonl)
    baseline = baseline_hits(rows, args.baseline_preds)
    results = cached_scores(rows, args.gguf_model, args.cache_scores)
    cfg, metrics = Calibration(rows, results, baseline).optimize(
        max_harm=args.max_harm,
        min_empty_delta=args.min_empty_delta,
        starts=args.starts,
        seed=args.seed,
    )
    args.output_yaml.parent.mkdir(parents=True, exist_ok=True)
    args.output_yaml.write_text(yaml.safe_dump(asdict(cfg), sort_keys=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
