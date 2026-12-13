"""FIM candidate rerank scorers, Z-score fusion, and common benchmark metrics."""

from __future__ import annotations

import inspect
import json
import math
import subprocess
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from python.rerank.fusion import FusionConfig
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, PreTrainedTokenizerBase
from typing_extensions import Self

from python.data.converters.base import normalize_reading
from python.data.generate_fim import MAX_LEFT_CHARS, MAX_RIGHT_CHARS, format_fim_prefix
from python.tokenizer.train_tokenizer import load_tokenizer
from python.train.prose import (
    DEFAULT_PROSE_MAX_RIGHT_CHARS,
    build_prose_candidate_ids,
    build_prose_prefix_ids,
    build_prose_style_prefix_ids,
    resolve_prose_bos_id,
    truncate_prose_prefix_for_candidate,
)
from python.train.style import normalize_style_prefix
from python.utils.device import select_device

END_TOKEN = "<END>"
PRE_TOKEN = "<PRE>"
MID_TOKEN = "<MID>"


def zscore_normalize(scores: Sequence[float], eps: float = 1e-8) -> list[float]:
    """Normalize scores within a candidate list to zero mean and unit standard deviation.

    Returns all zeros when ``len(scores) <= 1`` or standard deviation is below ``eps``.
    """
    n = len(scores)
    if n == 0:
        return []
    if n == 1:
        return [0.0]

    mean = sum(scores) / n
    var = sum((x - mean) ** 2 for x in scores) / n
    std = math.sqrt(var)
    if std < eps:
        return [0.0] * n
    return [(x - mean) / std for x in scores]


def fuse_scores(
    neural_scores: Sequence[float],
    viterbi_scores: Sequence[float] | None = None,
    *,
    w1: float = 1.0,
    w2: float = 0.0,
) -> list[float]:
    """Linearly combine Z-score normalized neural and Viterbi scores.

    Computes ``S_final = w1 * Z(neural) + w2 * Z(viterbi)`` when ``viterbi_scores`` is
    provided; otherwise returns ``w1 * Z(neural)``.
    """
    if not neural_scores:
        return []
    z_neural = zscore_normalize(neural_scores)
    if viterbi_scores is None:
        return [w1 * zn for zn in z_neural]
    if len(viterbi_scores) != len(neural_scores):
        raise ValueError(
            f"Length mismatch between neural_scores ({len(neural_scores)}) "
            f"and viterbi_scores ({len(viterbi_scores)})."
        )
    z_viterbi = zscore_normalize(viterbi_scores)
    return [w1 * zn + w2 * zv for zn, zv in zip(z_neural, z_viterbi, strict=True)]


def rerank_candidates(
    candidates: Sequence[str],
    neural_scores: Sequence[float],
    viterbi_scores: Sequence[float] | None = None,
    *,
    w1: float = 1.0,
    w2: float = 0.0,
) -> list[tuple[str, float]]:
    """Rerank ``candidates`` descending by fused score, preserving original order on ties."""
    if len(candidates) != len(neural_scores):
        raise ValueError(
            f"Length mismatch between candidates ({len(candidates)}) "
            f"and neural_scores ({len(neural_scores)})."
        )
    if not candidates:
        return []

    final_scores = fuse_scores(neural_scores, viterbi_scores, w1=w1, w2=w2)
    indexed = list(enumerate(zip(candidates, final_scores, strict=True)))
    # Sort descending by score; ascending by original index on exact ties.
    indexed.sort(key=lambda item: (-item[1][1], item[0]))
    return [pair for _, pair in indexed]


class BaseRerankScorer(ABC):
    """Abstract scorer returning length-normalized neural scores for N-best candidates."""

    @abstractmethod
    def score_candidates(
        self,
        left: str,
        right: str,
        reading: str,
        candidates: Sequence[str],
        *,
        style: str | None = None,
    ) -> list[float]:
        """Return one score per candidate in the same order as ``candidates``."""

    def score_candidates_with_latency(
        self,
        left: str,
        right: str,
        reading: str,
        candidates: Sequence[str],
        *,
        style: str | None = None,
    ) -> tuple[list[float], float]:
        """Return ``(scores, elapsed_ms)``."""
        t0 = time.perf_counter()
        if style is None:
            scores = self.score_candidates(
                left=left, right=right, reading=reading, candidates=candidates
            )
        else:
            scores = self.score_candidates(
                left=left, right=right, reading=reading, candidates=candidates, style=style
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return scores, elapsed_ms

    def score_candidates_with_lengths(self, **inputs) -> tuple[list[float], list[int]]:
        raise NotImplementedError("This scorer does not report scored token lengths")

    def score_with_fusion(
        self, costs: Sequence[float], config: FusionConfig, *, is_noisy: bool = False, **inputs
    ) -> tuple[list[float], list[float]]:
        """Return raw and calibrated Nazuna scores, reusing a single forward pass."""
        from python.rerank.fusion import fuse_scores

        raw, lengths = self.score_candidates_with_lengths(**inputs)
        if not all(map(math.isfinite, raw)):
            raise ValueError("Non-finite neural scores")
        return raw, fuse_scores(
            raw,
            lengths,
            costs,
            config,
            has_context=bool(inputs["left"] or inputs["right"]),
            is_noisy=is_noisy,
        )

    def close(self) -> None:
        """Release any underlying resources (e.g. external subprocess)."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


class PyTorchFimScorer(BaseRerankScorer):
    """PyTorch FIM candidate scorer using KV-cache prefix sharing (with batched fallback)."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: PreTrainedTokenizerBase,
        *,
        device: str | torch.device | None = None,
        alpha: float = 0.7,
        seq_len: int = 192,
        max_left_chars: int = MAX_LEFT_CHARS,
        max_right_chars: int = MAX_RIGHT_CHARS,
        max_prose_right_chars: int = DEFAULT_PROSE_MAX_RIGHT_CHARS,
        mode: str = "auto",
        style: str = "",
    ) -> None:
        if mode not in ("auto", "fim", "prose"):
            raise ValueError(f"mode must be 'auto', 'fim', or 'prose', got {mode!r}.")
        self.device = select_device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.tokenizer = tokenizer
        self.alpha = alpha
        self.seq_len = seq_len
        self.max_left_chars = max_left_chars
        self.max_right_chars = max_right_chars
        self.max_prose_right_chars = max_prose_right_chars
        self.default_style = normalize_style_prefix(style)
        self.pad_token_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
        pre_id = tokenizer.convert_tokens_to_ids(PRE_TOKEN)
        mid_id = tokenizer.convert_tokens_to_ids(MID_TOKEN)
        unk_id = tokenizer.unk_token_id
        has_fim = (
            pre_id is not None
            and mid_id is not None
            and pre_id != unk_id
            and mid_id != unk_id
        )
        self.pre_token_id = int(pre_id) if (pre_id is not None and pre_id != unk_id) else None
        self.mode = ("fim" if has_fim else "prose") if mode == "auto" else mode
        self.bos_token_id = resolve_prose_bos_id(tokenizer) if self.mode == "prose" else None

        # Transformers 5.x uses `cache` parameter instead of `past_key_values`.
        forward_params = inspect.signature(self.model.forward).parameters
        self._cache_kwarg = "cache" if "cache" in forward_params else "past_key_values"

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        *,
        tokenizer_dir: str | Path | None = None,
        device: str | torch.device | None = None,
        alpha: float = 0.7,
        seq_len: int = 192,
        mode: str = "auto",
        style: str = "",
    ) -> PyTorchFimScorer:
        model_path = Path(model_dir)
        tok_path = Path(tokenizer_dir) if tokenizer_dir is not None else model_path
        tokenizer = load_tokenizer(tok_path)
        model = AutoModelForCausalLM.from_pretrained(str(model_path))
        return cls(
            model=model,
            tokenizer=tokenizer,
            device=device,
            alpha=alpha,
            seq_len=seq_len,
            mode=mode,
            style=style,
        )

    def _prepare_prefix_and_candidates(
        self,
        left: str,
        right: str,
        reading: str,
        candidates: Sequence[str],
        *,
        style: str | None = None,
    ) -> tuple[list[int], list[list[int]]]:
        effective_style = (
            self.default_style if style is None else normalize_style_prefix(style)
        )
        if self.mode == "prose":
            assert self.bos_token_id is not None
            style_ids = build_prose_style_prefix_ids(self.tokenizer, effective_style)
            prefix_ids, has_left = build_prose_prefix_ids(
                self.tokenizer,
                left,
                max_left_chars=self.max_left_chars,
                style=effective_style,
            )
            pinned_prefix_len = 1 + len(style_ids)
            max_cand_budget = max(1, self.seq_len - pinned_prefix_len)
            cand_id_lists = []
            for cand in candidates:
                c_ids = build_prose_candidate_ids(
                    self.tokenizer,
                    cand,
                    right,
                    has_left=has_left,
                    max_right_chars=self.max_prose_right_chars,
                )
                if len(c_ids) > max_cand_budget:
                    c_ids = c_ids[:max_cand_budget]
                cand_id_lists.append(c_ids)
            max_cand_len = max((len(c) for c in cand_id_lists), default=0)
            prefix_ids = truncate_prose_prefix_for_candidate(
                prefix_ids,
                cand_len=max_cand_len,
                seq_len=self.seq_len,
                bos_id=self.bos_token_id,
                pinned_prefix_len=pinned_prefix_len,
            )
            return prefix_ids, cand_id_lists

        clipped_left = left[-self.max_left_chars :] if self.max_left_chars > 0 else ""
        if effective_style:
            clipped_left = (
                f"{effective_style} {clipped_left}" if clipped_left else effective_style
            )
        clipped_right = right[: self.max_right_chars] if self.max_right_chars > 0 else ""
        norm_reading = normalize_reading(reading)
        prefix_text = format_fim_prefix(clipped_left, clipped_right, norm_reading)
        prefix_ids = self.tokenizer.encode(prefix_text, add_special_tokens=False)

        cand_id_lists = [
            self.tokenizer.encode(f"{cand}{END_TOKEN}", add_special_tokens=False)
            for cand in candidates
        ]
        max_cand_len = max((len(c) for c in cand_id_lists), default=0)

        if len(prefix_ids) + max_cand_len > self.seq_len:
            budget = max(2, self.seq_len - max_cand_len)
            if self.pre_token_id is not None and prefix_ids and prefix_ids[0] == self.pre_token_id:
                prefix_ids = [self.pre_token_id, *prefix_ids[-(budget - 1) :]]
            else:
                prefix_ids = prefix_ids[-budget:]

        return prefix_ids, cand_id_lists

    @staticmethod
    def _extract_cache(outputs: Any) -> Any:
        if hasattr(outputs, "get") and "cache" in outputs:
            return outputs["cache"]
        return getattr(outputs, "cache", getattr(outputs, "past_key_values", None))

    def _score_batched_full(
        self,
        prefix_ids: list[int],
        cand_id_lists: list[list[int]],
    ) -> list[float]:
        k = len(cand_id_lists)
        p_len = len(prefix_ids)
        seqs = [prefix_ids + c for c in cand_id_lists]
        max_len = max(len(s) for s in seqs)

        input_ids = torch.full((k, max_len), self.pad_token_id, dtype=torch.long, device=self.device)
        attention_mask = torch.zeros((k, max_len), dtype=torch.long, device=self.device)
        for i, seq in enumerate(seqs):
            input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=self.device)
            attention_mask[i, : len(seq)] = 1

        logits = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).logits.float()

        log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
        scores: list[float] = []
        for i, cand_ids in enumerate(cand_id_lists):
            total = 0.0
            for offset, tok_id in enumerate(cand_ids):
                total += float(log_probs[i, p_len - 1 + offset, tok_id].item())
            scores.append(total / (len(cand_ids) ** self.alpha))
        return scores

    @torch.inference_mode()
    def score_candidates(
        self,
        left: str,
        right: str,
        reading: str,
        candidates: Sequence[str],
        *,
        style: str | None = None,
    ) -> list[float]:
        if not candidates:
            return []

        prefix_ids, cand_id_lists = self._prepare_prefix_and_candidates(
            left=left,
            right=right,
            reading=reading,
            candidates=candidates,
            style=style,
        )
        return self._score_prepared(prefix_ids, cand_id_lists)

    @torch.inference_mode()
    def score_candidates_with_lengths(self, **inputs) -> tuple[list[float], list[int]]:
        if self.alpha != 0:
            raise ValueError("Raw scores require alpha=0")
        if not inputs["candidates"]:
            return [], []
        prefix, candidates = self._prepare_prefix_and_candidates(**inputs)
        return self._score_prepared(prefix, candidates), list(map(len, candidates))

    def _score_prepared(self, prefix_ids: list[int], cand_id_lists: list[list[int]]) -> list[float]:
        if any(len(c) == 0 for c in cand_id_lists):
            raise ValueError("Candidate tokenized to empty token list.")

        p_len = len(prefix_ids)
        k = len(cand_id_lists)
        max_cand_len = max(len(c) for c in cand_id_lists)

        # Prefill shared prefix once with KV cache.
        prefix_tensor = torch.tensor([prefix_ids], dtype=torch.long, device=self.device)
        prefill_out = self.model(input_ids=prefix_tensor, use_cache=True)
        first_logp = F.log_softmax(prefill_out.logits[0, -1].float(), dim=-1)

        if max_cand_len == 1:
            return [float(first_logp[c[0]].item()) for c in cand_id_lists]

        cache = self._extract_cache(prefill_out)
        if cache is None or not hasattr(cache, "batch_repeat_interleave"):
            return self._score_batched_full(prefix_ids, cand_id_lists)

        cache.batch_repeat_interleave(k)
        tail_len = max_cand_len - 1
        cand_in = torch.full(
            (k, tail_len), self.pad_token_id, dtype=torch.long, device=self.device
        )
        attn_mask = torch.zeros((k, p_len + tail_len), dtype=torch.long, device=self.device)
        attn_mask[:, :p_len] = 1

        for i, cand_ids in enumerate(cand_id_lists):
            n_tail = len(cand_ids) - 1
            if n_tail > 0:
                cand_in[i, :n_tail] = torch.tensor(
                    cand_ids[:-1], dtype=torch.long, device=self.device
                )
                attn_mask[i, p_len : p_len + n_tail] = 1

        decode_kwargs: dict[str, Any] = {
            "input_ids": cand_in,
            "attention_mask": attn_mask,
            "use_cache": False,
            self._cache_kwarg: cache,
        }
        tail_logits = self.model(**decode_kwargs).logits.float()
        tail_logp = F.log_softmax(tail_logits, dim=-1)

        scores: list[float] = []
        for i, cand_ids in enumerate(cand_id_lists):
            total = float(first_logp[cand_ids[0]].item())
            for offset in range(1, len(cand_ids)):
                total += float(tail_logp[i, offset - 1, cand_ids[offset]].item())
            scores.append(total / (len(cand_ids) ** self.alpha))
        return scores


class ExternalCLIScorer(BaseRerankScorer):
    """JSONL stdin/stdout scorer wrapping an external CLI (e.g., Phase 6 C++ ``main_cli``).

    Protocol per line:
      - Request JSON:  ``{"left": ..., "right": ..., "reading": ..., "candidates": [...], "alpha": 0.7}``
      - Response JSON: ``{"scores": [float, ...], "latency_ms": optional_float}``
    """

    def __init__(
        self,
        command: Sequence[str],
        *,
        alpha: float = 0.7,
        timeout: float | None = 30.0,
        style: str = "",
    ) -> None:
        if not command:
            raise ValueError("command must be a non-empty sequence of arguments.")
        self.command = list(command)
        self.alpha = alpha
        self.timeout = timeout
        self.default_style = normalize_style_prefix(style)
        self._proc: subprocess.Popen[str] | None = None

    def _ensure_process(self) -> subprocess.Popen[str]:
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        return self._proc

    def score_candidates_with_latency(
        self,
        left: str,
        right: str,
        reading: str,
        candidates: Sequence[str],
        *,
        style: str | None = None,
    ) -> tuple[list[float], float]:
        scores, latency, _ = self._score_response(left, right, reading, candidates, style=style)
        return scores, latency

    def score_candidates_with_lengths(self, **inputs) -> tuple[list[float], list[int]]:
        if self.alpha != 0:
            raise ValueError("Raw scores require alpha=0")
        scores, _, lengths = self._score_response(**inputs)
        if lengths is None or len(lengths) != len(scores) or any(n <= 0 for n in lengths):
            raise ValueError("Missing token_lengths. Rebuild cpp/build/ime_reranker_cli")
        return scores, lengths

    def _score_response(self, left, right, reading, candidates, *, style=None):
        if not candidates:
            return [], 0.0, []
        proc = self._ensure_process()
        assert proc.stdin is not None and proc.stdout is not None

        effective_style = (
            self.default_style if style is None else normalize_style_prefix(style)
        )
        payload: dict[str, Any] = {
            "left": left,
            "right": right,
            "reading": normalize_reading(reading),
            "candidates": list(candidates),
            "alpha": self.alpha,
        }
        if effective_style:
            payload["style"] = effective_style
        elif style is not None:
            payload["style"] = "none"
        t0 = time.perf_counter()
        proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        proc.stdin.flush()

        raw_response = proc.stdout.readline()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if not raw_response:
            stderr_msg = proc.stderr.read().strip() if proc.stderr is not None else ""
            raise RuntimeError(
                f"External scorer CLI exited unexpectedly (returncode={proc.poll()}): {stderr_msg}"
            )

        resp = json.loads(raw_response)
        if not isinstance(resp, dict) or "scores" not in resp:
            raise ValueError(f"Invalid external scorer response JSON: {raw_response!r}")

        scores = [float(x) for x in resp["scores"]]
        if len(scores) != len(candidates):
            raise ValueError(
                f"External scorer returned {len(scores)} scores for {len(candidates)} candidates."
            )
        reported_ms = resp.get("latency_ms")
        latency_ms = float(reported_ms) if reported_ms is not None else wall_ms
        return scores, latency_ms, resp.get("token_lengths")

    def score_candidates(
        self,
        left: str,
        right: str,
        reading: str,
        candidates: Sequence[str],
        *,
        style: str | None = None,
    ) -> list[float]:
        scores, _ = self.score_candidates_with_latency(
            left, right, reading, candidates, style=style
        )
        return scores

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.stdin is not None and not self._proc.stdin.closed:
                self._proc.stdin.close()
            self._proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait(timeout=5.0)
        finally:
            self._proc = None


@dataclass(frozen=True)
class EvalExample:
    """Single benchmark evaluation item."""

    example_id: str
    left: str
    right: str
    reading: str
    candidates: list[str]
    acceptable_answers: list[str]
    viterbi_scores: list[float] | None = None
    group: str = "all"
    style: str | None = None


@dataclass(frozen=True)
class ExampleOutcome:
    """Per-example evaluation record for metrics aggregation and Win/Loss/Tie logging."""

    example_id: str
    group: str
    left: str
    right: str
    reading: str
    acceptable_answers: list[str]
    baseline_pred: str
    reranked_pred: str
    baseline_correct: bool
    reranked_correct: bool
    oracle_hit: bool
    mrr_at_5: float
    outcome: str  # "win" | "loss" | "tie_correct" | "tie_wrong"
    ranked_candidates: list[tuple[str, float]]
    latency_ms: float


@dataclass(frozen=True)
class GroupMetrics:
    """Aggregated benchmark metrics for one evaluation split."""

    group_name: str
    count: int
    baseline_acc1: float
    oracle_acc_k: float
    reranked_acc1: float
    mrr_at_5: float
    wins: int
    losses: int
    ties: int
    p50_latency_ms: float
    p95_latency_ms: float


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def aggregate_outcomes(
    outcomes: Sequence[ExampleOutcome],
    group_name: str,
) -> GroupMetrics:
    """Aggregate per-example outcomes into summary metrics."""
    n = len(outcomes)
    if n == 0:
        return GroupMetrics(
            group_name=group_name,
            count=0,
            baseline_acc1=0.0,
            oracle_acc_k=0.0,
            reranked_acc1=0.0,
            mrr_at_5=0.0,
            wins=0,
            losses=0,
            ties=0,
            p50_latency_ms=0.0,
            p95_latency_ms=0.0,
        )

    baseline_acc1 = sum(1 for o in outcomes if o.baseline_correct) / n
    oracle_acc_k = sum(1 for o in outcomes if o.oracle_hit) / n
    reranked_acc1 = sum(1 for o in outcomes if o.reranked_correct) / n
    mrr_at_5 = sum(o.mrr_at_5 for o in outcomes) / n
    wins = sum(1 for o in outcomes if o.outcome == "win")
    losses = sum(1 for o in outcomes if o.outcome == "loss")
    ties = n - wins - losses
    latencies = [o.latency_ms for o in outcomes]

    return GroupMetrics(
        group_name=group_name,
        count=n,
        baseline_acc1=baseline_acc1,
        oracle_acc_k=oracle_acc_k,
        reranked_acc1=reranked_acc1,
        mrr_at_5=mrr_at_5,
        wins=wins,
        losses=losses,
        ties=ties,
        p50_latency_ms=_percentile(latencies, 50.0),
        p95_latency_ms=_percentile(latencies, 95.0),
    )


def evaluate_examples(
    examples: Sequence[EvalExample],
    scorer: BaseRerankScorer,
    *,
    group_name: str = "all",
    w1: float = 1.0,
    w2: float = 0.0,
) -> tuple[GroupMetrics, list[ExampleOutcome]]:
    """Score and rerank ``examples`` and compute accuracy, MRR@5, Win/Loss/Tie, and latency."""
    outcomes: list[ExampleOutcome] = []

    for ex in examples:
        acceptable_set = set(ex.acceptable_answers)
        if not ex.candidates:
            outcomes.append(
                ExampleOutcome(
                    example_id=ex.example_id,
                    group=ex.group,
                    left=ex.left,
                    right=ex.right,
                    reading=ex.reading,
                    acceptable_answers=list(ex.acceptable_answers),
                    baseline_pred="",
                    reranked_pred="",
                    baseline_correct=False,
                    reranked_correct=False,
                    oracle_hit=False,
                    mrr_at_5=0.0,
                    outcome="tie_wrong",
                    ranked_candidates=[],
                    latency_ms=0.0,
                )
            )
            continue

        if ex.style is None:
            neural_scores, latency_ms = scorer.score_candidates_with_latency(
                left=ex.left,
                right=ex.right,
                reading=ex.reading,
                candidates=ex.candidates,
            )
        else:
            neural_scores, latency_ms = scorer.score_candidates_with_latency(
                left=ex.left,
                right=ex.right,
                reading=ex.reading,
                candidates=ex.candidates,
                style=ex.style,
            )
        ranked = rerank_candidates(
            candidates=ex.candidates,
            neural_scores=neural_scores,
            viterbi_scores=ex.viterbi_scores,
            w1=w1,
            w2=w2,
        )

        baseline_pred = ex.candidates[0]
        reranked_pred = ranked[0][0]
        baseline_correct = baseline_pred in acceptable_set
        reranked_correct = reranked_pred in acceptable_set
        oracle_hit = any(c in acceptable_set for c in ex.candidates)

        mrr = 0.0
        for rank_idx, (cand, _) in enumerate(ranked[:5], start=1):
            if cand in acceptable_set:
                mrr = 1.0 / rank_idx
                break

        if not baseline_correct and reranked_correct:
            outcome = "win"
        elif baseline_correct and not reranked_correct:
            outcome = "loss"
        elif baseline_correct and reranked_correct:
            outcome = "tie_correct"
        else:
            outcome = "tie_wrong"

        outcomes.append(
            ExampleOutcome(
                example_id=ex.example_id,
                group=ex.group,
                left=ex.left,
                right=ex.right,
                reading=ex.reading,
                acceptable_answers=list(ex.acceptable_answers),
                baseline_pred=baseline_pred,
                reranked_pred=reranked_pred,
                baseline_correct=baseline_correct,
                reranked_correct=reranked_correct,
                oracle_hit=oracle_hit,
                mrr_at_5=mrr,
                outcome=outcome,
                ranked_candidates=ranked,
                latency_ms=latency_ms,
            )
        )

    return aggregate_outcomes(outcomes, group_name=group_name), outcomes


def format_metrics_markdown(metrics_list: Sequence[GroupMetrics]) -> str:
    """Format one or more ``GroupMetrics`` entries into a GitHub Markdown table."""
    header = (
        "| Split | N | Baseline Acc@1 | Oracle Acc@K | Reranked Acc@1 | Δ Acc@1 | "
        "MRR@5 | Win / Loss / Tie | P50 (ms) | P95 (ms) |"
    )
    sep = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |"
    rows = [header, sep]
    for m in metrics_list:
        delta = (m.reranked_acc1 - m.baseline_acc1) * 100.0
        sign = "+" if delta >= 0 else ""
        rows.append(
            f"| {m.group_name} | {m.count} | {m.baseline_acc1 * 100:.2f}% | "
            f"{m.oracle_acc_k * 100:.2f}% | {m.reranked_acc1 * 100:.2f}% | "
            f"{sign}{delta:.2f}pt | {m.mrr_at_5:.4f} | "
            f"{m.wins} / {m.losses} / {m.ties} | {m.p50_latency_ms:.2f} | {m.p95_latency_ms:.2f} |"
        )
    return "\n".join(rows)


def format_win_loss_log(
    outcomes: Sequence[ExampleOutcome],
    *,
    max_examples: int = 20,
    include_ties: bool = False,
) -> str:
    """Format concrete Win / Loss (and optional Tie) examples into a readable log."""
    wins = [o for o in outcomes if o.outcome == "win"]
    losses = [o for o in outcomes if o.outcome == "loss"]
    ties = [o for o in outcomes if o.outcome.startswith("tie")]

    lines: list[str] = [
        f"### Win / Loss / Tie Summary (Win={len(wins)}, Loss={len(losses)}, Tie={len(ties)})",
    ]

    def _fmt_item(tag: str, item: ExampleOutcome) -> str:
        top3 = ", ".join(f"{cand}({score:+.2f})" for cand, score in item.ranked_candidates[:3])
        return (
            f"- [{tag}] id={item.example_id} ({item.group}) | "
            f"ctx=`{item.left}`[{item.reading}]`{item.right}` | "
            f"base=`{item.baseline_pred}` -> rerank=`{item.reranked_pred}` | "
            f"gold={item.acceptable_answers} | top3=[{top3}]"
        )

    if wins:
        lines.append("\n#### Wins")
        for item in wins[:max_examples]:
            lines.append(_fmt_item("WIN", item))

    if losses:
        lines.append("\n#### Losses")
        for item in losses[:max_examples]:
            lines.append(_fmt_item("LOSS", item))

    if include_ties and ties:
        lines.append("\n#### Ties")
        for item in ties[:max_examples]:
            tag = "TIE_OK" if item.outcome == "tie_correct" else "TIE_NG"
            lines.append(_fmt_item(tag, item))

    return "\n".join(lines)
