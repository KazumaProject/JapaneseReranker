"""Stage 1.5 multi-mode interleaved distillation trainer for Nazuna v3 (Lite + High).

Explicit mathematical & systems specification:
  1. **Active-target-token data allocation (`task_target_ratios`, default `0.65 : 0.15 : 0.20`)**:
     ``target_tokens`` counts strictly *predicted target tokens* (``active_mask.sum()`` for PROSE,
     ``shift_m.sum()`` for SPM-FIM & CONVERT — never raw prompt tokens). A deficit scheduler
     selects each micro-batch's mode to track ``task_target_ratios`` cleanly across all 3 modes.
  2. **Per-task loss weighting (`task_loss_weights`, default `1.0, 1.0, 1.0`)**:
     Explicit multiplier per mode, decoupled from ``task_target_ratios`` to prevent accidental
     double-weighting.
  3. **Distillation mixing**:
     - ``PROSE``: ``alpha_ce * CE + (1 - alpha_ce) * tau^2 * JSD(p_T_tau || p_S_tau)``
       (default ``alpha_ce = 0.25``, ``tau = 1.5``), with fp32 chunked ``index_add_`` marginalization
       at ``tau = 1.0`` first and dead padded teacher ``lm_head`` rows sliced away before softmax.
     - ``SPM-FIM`` & ``CONVERT``: ``1.0 * CE`` strictly on masked target tokens (``cand + <END>``
       and ``target + <END>``), skipping the teacher forward.
  4. **Gradient-accumulation normalization (HF spec)**:
     Each optimizer step pre-samples its ``micro_steps_per_opt`` micro-batches, computes the exact
     total active target count ``N_step = sum_k n_k``, and scales each micro-batch's summed token
     loss by ``w_mode / N_step``. Thus every active target token carries exact unit weight
     (multiplied only by explicit ``w_mode``) regardless of micro-batch length differences.
  5. **FP32 student master weights + BF16 autocast + atomic checkpointing + windowed logging**.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from python.train.modeling import autocast_context, create_optimizer
from python.train.prose import encode_prose_segment
from python.train.v3_modes import (
    build_v3_convert_ids,
    build_v3_spm_fim_ids,
    inject_flick_typo,
    resolve_v3_control_ids,
)
from python.utils.device import from_pretrained_dtype_kwargs, get_default_dtype, select_device

LOGGER = logging.getLogger(__name__)

MODE_NAMES: tuple[str, str, str] = ("prose", "spm_fim", "convert")


def build_teacher_to_student_id(
    teacher_tokenizer: PreTrainedTokenizerBase,
    student_tokenizer: PreTrainedTokenizerBase,
    kept_ids: Sequence[int],
) -> tuple[torch.Tensor, dict[str, int]]:
    """Build 1D ``teacher_to_student_id`` (``[V_T_tok]`` int64) via exact kept bijection + raw Unigram OOV prefix.

    Startup assertions guarantee:
      - Zero teacher tokens map to student ``<unk>``.
      - Zero non-``▁``-prefixed teacher pieces map to ``▁``-prefixed student pieces.
      - Zero teacher tokens map to Nazuna v3 CONTROL tokens (``kept_ids[s] == -1``).
    """
    t_vocab = teacher_tokenizer.get_vocab()
    s_vocab = student_tokenizer.get_vocab()
    v_t = len(t_vocab)
    v_s = len(s_vocab)

    if len(kept_ids) != v_s:
        raise ValueError(
            f"kept_ids length ({len(kept_ids)}) does not match student vocab size ({v_s})."
        )

    t_id_to_piece = [""] * v_t
    for piece, idx in t_vocab.items():
        if 0 <= idx < v_t:
            t_id_to_piece[idx] = piece

    s_id_to_piece = [""] * v_s
    for piece, idx in s_vocab.items():
        if 0 <= idx < v_s:
            s_id_to_piece[idx] = piece

    s_unk_id = int(student_tokenizer.unk_token_id) if student_tokenizer.unk_token_id is not None else 0
    s_eos_id = (
        int(student_tokenizer.eos_token_id)
        if student_tokenizer.eos_token_id is not None
        else (int(student_tokenizer.bos_token_id) if student_tokenizer.bos_token_id is not None else 1)
    )

    byte_token_ids: dict[int, int] = {}
    for b in range(256):
        btok = f"<0x{b:02X}>"
        if btok in s_vocab:
            byte_token_ids[b] = int(s_vocab[btok])

    mapping = [-1] * v_t
    kept_count = 0
    control_student_ids: set[int] = set()
    for s_id, t_id in enumerate(kept_ids):
        if t_id < 0:
            control_student_ids.add(s_id)
            continue
        if not (0 <= t_id < v_t):
            raise ValueError(f"kept_ids[{s_id}]={t_id} out of teacher vocab range [0, {v_t}).")
        if t_id_to_piece[t_id] != s_id_to_piece[s_id]:
            raise ValueError(
                f"kept_ids piece mismatch at s_id={s_id}, t_id={t_id}: "
                f"student={s_id_to_piece[s_id]!r} vs teacher={t_id_to_piece[t_id]!r}"
            )
        mapping[t_id] = s_id
        kept_count += 1

    backend = getattr(student_tokenizer, "backend_tokenizer", None)
    unigram_model = getattr(backend, "model", None) if backend is not None else None
    has_raw_unigram = (
        unigram_model is not None
        and hasattr(unigram_model, "tokenize")
        and type(unigram_model).__name__ == "Unigram"
    )

    teacher_special_set = set(getattr(teacher_tokenizer, "all_special_tokens", []) or [])
    oov_unigram_count = 0
    oov_byte_fallback_count = 0
    oov_special_count = 0

    for t_id in range(v_t):
        if mapping[t_id] >= 0:
            continue
        piece = t_id_to_piece[t_id]
        if not piece or piece in teacher_special_set:
            mapping[t_id] = s_eos_id
            oov_special_count += 1
            continue

        mapped_s_id = -1
        if has_raw_unigram:
            toks = unigram_model.tokenize(piece)
            if toks:
                cand_id = int(toks[0].id)
                cand_piece = s_id_to_piece[cand_id]
                if (
                    cand_id != s_unk_id
                    and cand_id not in control_student_ids
                    and (piece.startswith("▁") or not cand_piece.startswith("▁"))
                ):
                    mapped_s_id = cand_id
                    oov_unigram_count += 1
        else:
            for end in range(len(piece), 0, -1):
                sub = piece[:end]
                if sub in s_vocab:
                    cand_id = int(s_vocab[sub])
                    if (
                        cand_id != s_unk_id
                        and cand_id not in control_student_ids
                        and (piece.startswith("▁") or not sub.startswith("▁"))
                    ):
                        mapped_s_id = cand_id
                        oov_unigram_count += 1
                        break

        if mapped_s_id < 0:
            raw_text = piece.replace("▁", " ")
            b0 = raw_text.encode("utf-8")[0] if raw_text else 0x20
            if b0 in byte_token_ids:
                mapped_s_id = byte_token_ids[b0]
                oov_byte_fallback_count += 1
            else:
                mapped_s_id = s_eos_id
                oov_special_count += 1

        mapping[t_id] = mapped_s_id

    unk_violations = [
        t_id for t_id, s_id in enumerate(mapping) if s_id == s_unk_id and kept_ids[s_id] != t_id
    ]
    if unk_violations:
        raise AssertionError(
            f"OOV mapping produced {len(unk_violations)} <unk> violations (sample: {unk_violations[:5]})."
        )
    ctrl_violations = [t_id for t_id, s_id in enumerate(mapping) if s_id in control_student_ids]
    if ctrl_violations:
        raise AssertionError(
            f"OOV mapping mapped {len(ctrl_violations)} teacher tokens into v3 CONTROL slots."
        )
    prefix_violations = [
        (t_id, t_id_to_piece[t_id], s_id, s_id_to_piece[s_id])
        for t_id, s_id in enumerate(mapping)
        if t_id_to_piece[t_id]
        and not t_id_to_piece[t_id].startswith("▁")
        and s_id_to_piece[s_id].startswith("▁")
    ]
    if prefix_violations:
        raise AssertionError(
            f"Non-▁ -> ▁ mapping violation ({len(prefix_violations)} cases, sample: {prefix_violations[:3]})."
        )

    stats = {
        "teacher_vocab_size": v_t,
        "student_vocab_size": v_s,
        "kept_exact_count": kept_count,
        "oov_unigram_count": oov_unigram_count,
        "oov_byte_fallback_count": oov_byte_fallback_count,
        "oov_special_count": oov_special_count,
    }
    return torch.tensor(mapping, dtype=torch.long), stats


def map_student_ids_to_teacher(
    student_ids: torch.Tensor,
    kept_ids_tensor: torch.Tensor,
    *,
    pad_id: int,
    teacher_pad_id: int,
) -> torch.Tensor:
    """Convert student token IDs (without v3 CONTROL tokens) to teacher IDs with strict assertion."""
    non_pad = student_ids != pad_id
    mapped = kept_ids_tensor[student_ids]
    if bool((mapped[non_pad] < 0).any().item()):
        bad_ids = student_ids[non_pad][mapped[non_pad] < 0][:5].tolist()
        raise ValueError(
            f"Teacher input contains student CONTROL token IDs with kept_ids < 0: {bad_ids}"
        )
    return torch.where(non_pad, mapped, torch.full_like(mapped, teacher_pad_id))


def _marginalize_teacher_logits_chunk(
    z_t: torch.Tensor,
    teacher_to_student_id: torch.Tensor,
    *,
    student_vocab_size: int,
    temperature: float,
) -> torch.Tensor:
    """Slice away dead padded ``lm_head`` rows, marginalize at tau=1.0 in fp32, then apply tau."""
    v_tok = int(teacher_to_student_id.shape[0])
    if z_t.shape[-1] < v_tok:
        raise ValueError(
            f"Teacher logits vocab dim ({z_t.shape[-1]}) is smaller than teacher_to_student_id ({v_tok})."
        )
    if z_t.shape[-1] > v_tok:
        z_t = z_t[:, :v_tok]
    p_t_raw = F.softmax(z_t.float(), dim=-1)
    q_t = torch.zeros((z_t.shape[0], student_vocab_size), dtype=torch.float32, device=z_t.device)
    q_t.index_add_(1, teacher_to_student_id, p_t_raw)
    nonzero = q_t > 0
    log_q = torch.where(
        nonzero,
        torch.log(q_t.clamp_min(1e-30)),
        torch.full_like(q_t, -1e9),
    )
    probs_tau = F.softmax(log_q / temperature, dim=-1)
    probs_tau = torch.where(nonzero, probs_tau, torch.zeros_like(probs_tau))
    return probs_tau / probs_tau.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def compute_teacher_marginal_probs(
    teacher_model: PreTrainedModel,
    teacher_input_ids: torch.Tensor,
    teacher_attention_mask: torch.Tensor,
    active_mask: torch.Tensor,
    teacher_to_student_id: torch.Tensor,
    *,
    student_vocab_size: int,
    temperature: float = 1.5,
    chunk_size: int = 512,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Compute temperature-smoothed teacher target probs ``p_T_tau`` over student vocab in fp32."""
    lm_head = teacher_model.get_output_embeddings()
    base_model = getattr(teacher_model, "model", None)

    with torch.no_grad():
        with autocast_context(device, dtype):
            if base_model is not None and lm_head is not None:
                hidden = base_model(
                    input_ids=teacher_input_ids,
                    attention_mask=teacher_attention_mask,
                    use_cache=False,
                ).last_hidden_state
                active_hidden = hidden[:, :-1, :][active_mask]
                n_active = int(active_hidden.shape[0])
                p_t_tau = torch.empty((n_active, student_vocab_size), dtype=torch.float32, device=device)
                for start in range(0, n_active, chunk_size):
                    end = min(start + chunk_size, n_active)
                    z_t = lm_head(active_hidden[start:end])
                    p_t_tau[start:end] = _marginalize_teacher_logits_chunk(
                        z_t,
                        teacher_to_student_id,
                        student_vocab_size=student_vocab_size,
                        temperature=temperature,
                    )
            else:
                logits = teacher_model(
                    input_ids=teacher_input_ids,
                    attention_mask=teacher_attention_mask,
                    use_cache=False,
                ).logits
                active_logits = logits[:, :-1, :][active_mask]
                n_active = int(active_logits.shape[0])
                p_t_tau = torch.empty((n_active, student_vocab_size), dtype=torch.float32, device=device)
                for start in range(0, n_active, chunk_size):
                    end = min(start + chunk_size, n_active)
                    p_t_tau[start:end] = _marginalize_teacher_logits_chunk(
                        active_logits[start:end],
                        teacher_to_student_id,
                        student_vocab_size=student_vocab_size,
                        temperature=temperature,
                    )
    return p_t_tau


def compute_student_jsd_ce_loss(
    student_logits_active: torch.Tensor,
    targets_active: torch.Tensor,
    p_t_tau: torch.Tensor,
    *,
    temperature: float = 1.5,
    alpha_ce: float = 0.25,
    chunk_size: int = 512,
    reduction: str = "mean",
) -> tuple[torch.Tensor, float, float]:
    """Compute ``alpha_ce * CE + (1 - alpha_ce) * tau^2 * JSD(p_T_tau || p_S_tau)`` in fp32 chunks.

    Returns ``(loss_tensor, ce_mean_float, jsd_mean_float)``. When ``reduction="sum"``,
    ``loss_tensor`` is summed over all ``n_active`` tokens for exact HF-spec token-normalized
    gradient accumulation; ``ce_mean_float`` and ``jsd_mean_float`` are always per-token means.
    """
    n_active = int(student_logits_active.shape[0])
    if n_active == 0:
        zero = student_logits_active.sum() * 0.0
        return zero, 0.0, 0.0

    ce_sum = torch.zeros((), dtype=torch.float32, device=student_logits_active.device)
    jsd_sum = torch.zeros((), dtype=torch.float32, device=student_logits_active.device)

    for start in range(0, n_active, chunk_size):
        end = min(start + chunk_size, n_active)
        s_logits = student_logits_active[start:end].float()
        t_targets = targets_active[start:end]
        p_t = p_t_tau[start:end]

        ce_sum = ce_sum + F.cross_entropy(s_logits, t_targets, reduction="sum")

        log_p_s = F.log_softmax(s_logits / temperature, dim=-1)
        p_s = log_p_s.exp()
        m = 0.5 * (p_t + p_s)
        log_m = torch.log(m.clamp_min(1e-30))

        p_t_pos = p_t > 0
        log_p_t = torch.where(p_t_pos, torch.log(p_t.clamp_min(1e-30)), torch.zeros_like(p_t))
        kl_t_m = torch.where(p_t_pos, p_t * (log_p_t - log_m), torch.zeros_like(p_t)).sum(dim=-1)
        kl_s_m = (p_s * (log_p_s - log_m)).sum(dim=-1)
        jsd_sum = jsd_sum + 0.5 * (kl_t_m + kl_s_m).sum()

    ce_mean = ce_sum / float(n_active)
    jsd_mean = jsd_sum / float(n_active)
    total_sum = alpha_ce * ce_sum + (1.0 - alpha_ce) * (temperature * temperature) * jsd_sum
    total = total_sum if reduction == "sum" else (total_sum / float(n_active))
    return total, float(ce_mean.detach().item()), float(jsd_mean.detach().item())


def _student_prose_backward(
    student: PreTrainedModel,
    s_ids: torch.Tensor,
    s_attn: torch.Tensor,
    active_mask: torch.Tensor,
    targets_active: torch.Tensor,
    p_t_tau: torch.Tensor,
    *,
    offset: int,
    temperature: float,
    alpha_ce: float,
    chunk_size: int,
    token_scale: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[float, float]:
    """Run one student's PROSE forward + summed-token JSD-KD backward scaled by ``token_scale`` (``w / N_step``)."""
    with autocast_context(device, dtype):
        base_s = getattr(student, "model", None)
        head_s = student.get_output_embeddings()
        if base_s is not None and head_s is not None:
            h_s = base_s(
                input_ids=s_ids,
                attention_mask=s_attn,
                use_cache=False,
            ).last_hidden_state
            aligned_h = h_s[:, offset : offset + active_mask.shape[1], :][active_mask]
            active_logits = head_s(aligned_h)
        else:
            logits_s = student(
                input_ids=s_ids,
                attention_mask=s_attn,
                use_cache=False,
            ).logits
            active_logits = logits_s[:, offset : offset + active_mask.shape[1], :][active_mask]

    loss_sum, ce_val, jsd_val = compute_student_jsd_ce_loss(
        active_logits,
        targets_active,
        p_t_tau,
        temperature=temperature,
        alpha_ce=alpha_ce,
        chunk_size=chunk_size,
        reduction="sum",
    )
    (loss_sum * token_scale).backward()
    return ce_val, jsd_val


def compute_pure_ce_loss(
    student_model: PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    shifted_mask: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
    chunk_size: int = 512,
    reduction: str = "mean",
) -> tuple[torch.Tensor, int]:
    """Compute shifted pure cross-entropy strictly on ``shifted_mask`` positions (no teacher)."""
    lm_head = student_model.get_output_embeddings()
    base_model = getattr(student_model, "model", None)
    targets = input_ids[:, 1:][shifted_mask]
    n_active = int(targets.shape[0])
    if n_active == 0:
        raise ValueError("Pure CE batch has zero active target tokens.")

    with autocast_context(device, dtype):
        if base_model is not None and lm_head is not None:
            hidden = base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            ).last_hidden_state
            active_hidden = hidden[:, :-1, :][shifted_mask]
            ce_sum = torch.zeros((), dtype=torch.float32, device=device)
            for start in range(0, n_active, chunk_size):
                end = min(start + chunk_size, n_active)
                logits = lm_head(active_hidden[start:end]).float()
                ce_sum = ce_sum + F.cross_entropy(logits, targets[start:end], reduction="sum")
            return (ce_sum if reduction == "sum" else ce_sum / float(n_active)), n_active
        logits = student_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).logits
        active_logits = logits[:, :-1, :][shifted_mask].float()
        ce = F.cross_entropy(active_logits, targets, reduction=reduction)
        return ce, n_active


def _student_pure_ce_backward(
    student: PreTrainedModel,
    in_ids: torch.Tensor,
    attn_m: torch.Tensor,
    shift_m: torch.Tensor,
    *,
    token_scale: float,
    device: torch.device,
    dtype: torch.dtype,
    chunk_size: int,
) -> float:
    """Run one student's pure-CE summed-token backward scaled by ``token_scale`` (``w / N_step``)."""
    loss_sum, n_active = compute_pure_ce_loss(
        student,
        in_ids,
        attn_m,
        shift_m,
        device=device,
        dtype=dtype,
        chunk_size=chunk_size,
        reduction="sum",
    )
    (loss_sum * token_scale).backward()
    return float(loss_sum.detach().item()) / float(max(1, n_active))


def align_prose_batch_for_kd(
    base_seqs: Sequence[Sequence[int]],
    *,
    kept_ids_tensor: torch.Tensor,
    student_pad_id: int,
    teacher_pad_id: int,
    style_token_id: int | None = None,
) -> dict[str, torch.Tensor]:
    """Build causally aligned student & teacher PROSE tensors."""
    max_base = max(len(s) for s in base_seqs)
    bsz = len(base_seqs)
    has_style = style_token_id is not None

    base_ids = torch.full((bsz, max_base), student_pad_id, dtype=torch.long)
    teacher_attn = torch.zeros((bsz, max_base), dtype=torch.long)
    active_mask = torch.zeros((bsz, max_base - 1), dtype=torch.bool)

    for i, seq in enumerate(base_seqs):
        n = len(seq)
        base_ids[i, :n] = torch.tensor(seq, dtype=torch.long)
        teacher_attn[i, :n] = 1
        if n > 1:
            active_mask[i, : n - 1] = True

    teacher_ids = map_student_ids_to_teacher(
        base_ids, kept_ids_tensor, pad_id=student_pad_id, teacher_pad_id=teacher_pad_id
    )

    if has_style:
        assert style_token_id is not None
        student_ids = torch.full((bsz, max_base + 1), student_pad_id, dtype=torch.long)
        student_attn = torch.zeros((bsz, max_base + 1), dtype=torch.long)
        for i, seq in enumerate(base_seqs):
            n = len(seq)
            student_ids[i, 0] = seq[0]
            student_ids[i, 1] = style_token_id
            student_ids[i, 2 : n + 1] = torch.tensor(seq[1:], dtype=torch.long)
            student_attn[i, : n + 1] = 1
        student_logit_offset = 1
    else:
        student_ids = base_ids
        student_attn = teacher_attn
        student_logit_offset = 0

    return {
        "student_input_ids": student_ids,
        "student_attention_mask": student_attn,
        "teacher_input_ids": teacher_ids,
        "teacher_attention_mask": teacher_attn,
        "active_mask": active_mask,
        "targets": base_ids[:, 1:],
        "student_logit_offset": torch.tensor(student_logit_offset, dtype=torch.long),
    }


def _pad_masked_batch(
    items: Sequence[tuple[list[int], list[bool]]],
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(ids) for ids, _ in items)
    bsz = len(items)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    shifted_mask = torch.zeros((bsz, max_len - 1), dtype=torch.bool)
    for i, (ids, mask) in enumerate(items):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :n] = 1
        shifted_mask[i, : n - 1] = torch.tensor(mask, dtype=torch.bool)
    return input_ids, attention_mask, shifted_mask


def _synthesize_spm_fim_from_line(
    line: str,
    rng: random.Random,
    *,
    zero_left_prob: float = 0.28,
) -> tuple[str, str, str]:
    """Split a clean Japanese prose line into ``(left, cand, right)`` with ``right != ""`` and 25-30% ``L=0``."""
    text = line.strip()
    n = len(text)
    if n < 3:
        return "", text[:-1] if n >= 2 else text, text[-1:] if n >= 2 else "。"
    if rng.random() < zero_left_prob:
        cand_len = rng.randint(1, max(1, min(10, n - 1)))
        return "", text[:cand_len], text[cand_len:]
    start = rng.randint(1, max(1, n - 2))
    cand_len = rng.randint(1, max(1, min(10, n - start - 1)))
    return text[:start], text[start : start + cand_len], text[start + cand_len :]


def _load_lines(paths: Sequence[Path], max_lines: int | None = None) -> list[str]:
    lines: list[str] = []
    for p in paths:
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as f:
            for raw in f:
                s = raw.strip()
                if len(s) >= 4:
                    lines.append(s)
                    if max_lines is not None and len(lines) >= max_lines:
                        return lines
    return lines


def _load_convert_records(
    paths: Sequence[Path], max_records: int | None = None
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for p in paths:
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as f:
            for raw in f:
                s = raw.strip()
                if not s:
                    continue
                obj = json.loads(s)
                reading = str(obj.get("reading") or "").strip()
                if not reading:
                    continue
                target = str(obj.get("target") or "").strip()
                if not target:
                    cands = obj.get("candidates")
                    raw_lbl = obj.get("label", 0)
                    lbl = -1 if (raw_lbl is None or isinstance(raw_lbl, bool)) else int(raw_lbl)
                    if isinstance(cands, list) and 0 <= lbl < len(cands):
                        target = str(cands[lbl] or "").strip()
                if not target:
                    continue
                records.append(
                    {
                        "left": str(obj.get("left") or ""),
                        "right": str(obj.get("right") or ""),
                        "reading": reading,
                        "target": target,
                        "is_noisy": bool(obj.get("is_noisy", False)),
                    }
                )
                if max_records is not None and len(records) >= max_records:
                    return records
    return records


def _select_next_mode_by_deficit(
    desired_ratios: dict[str, float],
    active_tokens_by_mode: dict[str, int],
) -> str:
    """Pick the enabled mode furthest behind its desired active-target-token ratio."""
    total = sum(active_tokens_by_mode.values())
    best_mode = ""
    best_deficit = -float("inf")
    for m in MODE_NAMES:
        ratio = desired_ratios[m]
        if ratio <= 0.0:
            continue
        if total == 0:
            return m
        actual = float(active_tokens_by_mode[m]) / float(total)
        deficit = ratio - actual
        if deficit > best_deficit:
            best_deficit = deficit
            best_mode = m
    if not best_mode:
        raise ValueError("At least one task_target_ratio must be positive.")
    return best_mode


@dataclass
class Stage15Config:
    """Hyperparameters & explicit loss/token normalization spec for Stage 1.5 distillation."""

    teacher_model: str
    student_dirs: tuple[str, ...]
    output_dirs: tuple[str, ...]
    prose_corpus_paths: tuple[str, ...]
    convert_jsonl_paths: tuple[str, ...]
    # Strictly counts ACTIVE PREDICTED TARGET TOKENS across all enabled modes (PROSE + SPM-FIM + CONVERT).
    target_tokens: int = 20_000_000
    max_seq_len: int = 192
    batch_size: int = 8  # PROSE micro-batch (B * T <= 2048 for A100-40GB safety)
    aux_batch_size: int = 32  # SPM-FIM / CONVERT micro-batch (no teacher forward; keeps active target count healthy)
    micro_steps_per_opt: int = 8  # Micro-batches accumulated per optimizer step (normalized by total N_step active tokens)
    pack_prose: bool = True
    # Active-target-token ratio across (PROSE, SPM-FIM, CONVERT) — initial setting 65:15:20.
    task_target_ratios: tuple[float, float, float] = (0.65, 0.15, 0.20)
    # Explicit per-task loss multiplier across (PROSE, SPM-FIM, CONVERT) — default (1,1,1) prevents double-weighting.
    task_loss_weights: tuple[float, float, float] = (1.0, 1.0, 1.0)
    lr: float = 3e-4
    min_lr_ratio: float = 0.05
    warmup_ratio: float = 0.03
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    temperature: float = 1.5
    alpha_ce: float = 0.25
    lm_head_chunk_size: int = 512
    prose_standard_style_prob: float = 0.15
    spm_fim_zero_left_prob: float = 0.28
    convert_typo_prob: float = 0.25
    seed: int = 606
    log_every_steps: int = 25
    save_every_tokens: int = 5_000_000
    save_every_steps: int = 0
    keep_milestone_tokens: tuple[int, ...] = ()
    resume: bool = True
    attn_implementation: str = "sdpa"
    device_spec: str | None = None


def _cosine_lr_by_tokens(
    tokens_seen: int,
    target_tokens: int,
    base_lr: float,
    warmup_ratio: float,
    min_ratio: float,
) -> float:
    """Exact active-target-token-driven linear warmup + cosine decay."""
    total = max(1, target_tokens)
    warmup = max(1, int(total * warmup_ratio))
    if tokens_seen < warmup:
        return base_lr * float(max(1, tokens_seen)) / float(warmup)
    progress = min(1.0, float(tokens_seen - warmup) / float(max(1, total - warmup)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def _save_stage15_checkpoint(
    students: Sequence[PreTrainedModel],
    optimizers: Sequence[torch.optim.Optimizer],
    student_dirs: Sequence[str],
    output_dirs: Sequence[str],
    state_path: Path,
    *,
    cfg: Stage15Config,
    opt_step: int,
    tokens_seen: int,
    active_tokens_by_mode: dict[str, int],
    rng: random.Random,
    metrics_acc: dict[int, dict[str, Any]],
    loss_history: list[dict[str, Any]],
) -> None:
    # Stage each student's weights into a sibling tmp dir and atomically replace files to minimize
    # torn-write windows on Colab preemptions, then atomically replace stage15_state.pt last.
    for student, odir in zip(students, output_dirs, strict=True):
        out_path = Path(odir)
        tmp_dir = out_path / ".ckpt_tmp"
        if tmp_dir.exists():
            import shutil
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        student.save_pretrained(tmp_dir)
        for src_f in tmp_dir.iterdir():
            if src_f.is_file():
                os.replace(src_f, out_path / src_f.name)
        tmp_dir.rmdir()
    tmp_state = state_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "num_students": len(students),
            "student_dirs": [str(Path(d)) for d in student_dirs],
            "output_dirs": [str(Path(d)) for d in output_dirs],
            "task_target_ratios": list(cfg.task_target_ratios),
            "target_tokens": int(cfg.target_tokens),
            "opt_step": opt_step,
            "tokens_seen": tokens_seen,
            "active_tokens_by_mode": active_tokens_by_mode,
            "rng_state": rng.getstate(),
            "metrics_acc": metrics_acc,
            "loss_history": loss_history,
            "optimizers": [opt.state_dict() for opt in optimizers],
        },
        tmp_state,
    )
    os.replace(tmp_state, state_path)


def _copy_tokenizer_sidecars(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fname in (
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "kept_ids.json",
        "prune_stats.json",
        "minitron_stats.json",
    ):
        src_f = src_dir / fname
        dst_f = dst_dir / fname
        if src_f.is_file() and (not dst_f.exists() or src_f.resolve() != dst_f.resolve()):
            dst_f.write_bytes(src_f.read_bytes())


def run_stage15_interleaved(cfg: Stage15Config) -> dict[str, Any]:
    """Run Stage 1.5 token-normalized multi-mode distillation for 1 or more unified-vocab students."""
    if len(cfg.student_dirs) != len(cfg.output_dirs) or not cfg.student_dirs:
        raise ValueError("Provide matching non-empty student_dirs and output_dirs.")
    if len(cfg.task_target_ratios) != 3 or any(r < 0 or not math.isfinite(r) for r in cfg.task_target_ratios):
        raise ValueError(f"Invalid task_target_ratios: {cfg.task_target_ratios}")
    ratio_sum = sum(cfg.task_target_ratios)
    if ratio_sum <= 0:
        raise ValueError("At least one task_target_ratios entry must be > 0.")
    desired_ratios = {
        m: float(r) / ratio_sum for m, r in zip(MODE_NAMES, cfg.task_target_ratios, strict=True)
    }
    if len(cfg.task_loss_weights) != 3 or any(w < 0 or not math.isfinite(w) for w in cfg.task_loss_weights):
        raise ValueError(f"Invalid task_loss_weights: {cfg.task_loss_weights}")
    loss_weights = {
        m: float(w) for m, w in zip(MODE_NAMES, cfg.task_loss_weights, strict=True)
    }
    if cfg.micro_steps_per_opt < 1:
        raise ValueError("micro_steps_per_opt must be >= 1.")
    if cfg.temperature <= 0 or not math.isfinite(cfg.temperature):
        raise ValueError(f"temperature must be finite and > 0, got {cfg.temperature}")

    if cfg.batch_size * cfg.max_seq_len > 2048 and desired_ratios["prose"] > 0:
        LOGGER.warning(
            "PROSE B*T=%d exceeds 2048 A100-40GB safety target; clamping batch_size to %d.",
            cfg.batch_size * cfg.max_seq_len,
            max(1, 2048 // cfg.max_seq_len),
        )
        cfg.batch_size = max(1, 2048 // cfg.max_seq_len)

    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = select_device(cfg.device_spec)
    compute_dtype = get_default_dtype(device)

    first_student_dir = Path(cfg.student_dirs[0])
    student_tokenizer = AutoTokenizer.from_pretrained(str(first_student_dir))
    ctrl = resolve_v3_control_ids(student_tokenizer)
    kept_ids_path = first_student_dir / "kept_ids.json"
    if not kept_ids_path.is_file():
        raise FileNotFoundError(f"Missing kept_ids.json in {first_student_dir}")
    kept_ids: list[int] = json.loads(kept_ids_path.read_text(encoding="utf-8"))
    kept_ids_tensor = torch.tensor(kept_ids, dtype=torch.long)

    for sdir in cfg.student_dirs[1:]:
        other_kept = json.loads((Path(sdir) / "kept_ids.json").read_text(encoding="utf-8"))
        if other_kept != kept_ids:
            raise ValueError(
                f"Unified vocab mismatch: {sdir}/kept_ids.json differs from {first_student_dir}."
            )

    # Load teacher only when PROSE JSD-KD is enabled (allows 0-teacher pure-CONVERT sanity runs).
    teacher_model: PreTrainedModel | None = None
    teacher_tokenizer: PreTrainedTokenizerBase | None = None
    teacher_to_student_id: torch.Tensor | None = None
    map_stats: dict[str, int] = {}
    if desired_ratios["prose"] > 0.0:
        LOGGER.info("Loading teacher %s on %s (%s)...", cfg.teacher_model, device, compute_dtype)
        teacher_tokenizer = AutoTokenizer.from_pretrained(cfg.teacher_model)
        teacher_to_student_id, map_stats = build_teacher_to_student_id(
            teacher_tokenizer, student_tokenizer, kept_ids
        )
        teacher_to_student_id = teacher_to_student_id.to(device)
        LOGGER.info("Verified teacher->student OOV map: %s", map_stats)

        teacher_kwargs: dict[str, Any] = from_pretrained_dtype_kwargs(compute_dtype)
        if cfg.attn_implementation:
            teacher_kwargs["attn_implementation"] = cfg.attn_implementation
        teacher_model = AutoModelForCausalLM.from_pretrained(cfg.teacher_model, **teacher_kwargs).to(
            device
        )
        teacher_model.eval()
        for p in teacher_model.parameters():
            p.requires_grad_(False)

    state_path = Path(cfg.output_dirs[0]) / "stage15_state.pt"
    ckpt = (
        torch.load(state_path, map_location="cpu", weights_only=False)
        if (cfg.resume and state_path.is_file())
        else None
    )
    if ckpt is not None:
        expected_out = [str(Path(d)) for d in cfg.output_dirs]
        saved_out = ckpt.get("output_dirs")
        saved_opts = ckpt.get("optimizers", [])
        if len(saved_opts) != len(cfg.student_dirs):
            raise ValueError(
                f"Stage 1.5 resume mismatch at {state_path}: checkpoint has {len(saved_opts)} "
                f"student(s), but current run specifies {len(cfg.student_dirs)} ({expected_out}). "
                f"Do not mix student groups across resume; resume the exact same group or pass --no-resume."
            )
        if saved_out is not None and list(saved_out) != expected_out:
            raise ValueError(
                f"Stage 1.5 resume output_dirs mismatch: saved={saved_out} vs current={expected_out}."
            )
        missing_ckpts = [d for d in cfg.output_dirs if not (Path(d) / "config.json").is_file()]
        if missing_ckpts:
            raise ValueError(
                f"Stage 1.5 resume found {state_path} but missing saved model weights in {missing_ckpts}."
            )

    students: list[PreTrainedModel] = []
    optimizers: list[torch.optim.Optimizer] = []
    student_kwargs: dict[str, Any] = from_pretrained_dtype_kwargs(torch.float32)
    if cfg.attn_implementation:
        student_kwargs["attn_implementation"] = cfg.attn_implementation
    for si, (sdir, odir) in enumerate(zip(cfg.student_dirs, cfg.output_dirs, strict=True)):
        out_path = Path(odir)
        _copy_tokenizer_sidecars(Path(sdir), out_path)
        load_dir = out_path if ckpt is not None else Path(sdir)
        model = AutoModelForCausalLM.from_pretrained(str(load_dir), **student_kwargs).to(device)
        model.train()
        opt = create_optimizer(
            model,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            betas=(0.9, 0.95),
        )
        if ckpt is not None:
            opt.load_state_dict(ckpt["optimizers"][si])
        students.append(model)
        optimizers.append(opt)

    prose_lines = (
        _load_lines([Path(p) for p in cfg.prose_corpus_paths])
        if (desired_ratios["prose"] > 0.0 or desired_ratios["spm_fim"] > 0.0)
        else []
    )
    if (desired_ratios["prose"] > 0.0 or desired_ratios["spm_fim"] > 0.0) and not prose_lines:
        raise ValueError(f"No prose corpus lines loaded from {cfg.prose_corpus_paths}")
    convert_records = (
        _load_convert_records([Path(p) for p in cfg.convert_jsonl_paths])
        if desired_ratios["convert"] > 0.0
        else []
    )
    if desired_ratios["convert"] > 0.0 and not convert_records:
        raise ValueError(f"No CONVERT records loaded from {cfg.convert_jsonl_paths}")

    student_pad_id = (
        int(student_tokenizer.pad_token_id)
        if student_tokenizer.pad_token_id is not None
        else ctrl.bos
    )
    student_eos_id = (
        int(student_tokenizer.eos_token_id)
        if student_tokenizer.eos_token_id is not None
        and kept_ids[int(student_tokenizer.eos_token_id)] >= 0
        else ctrl.bos
    )
    teacher_pad_id = (
        int(teacher_tokenizer.pad_token_id)
        if (teacher_tokenizer is not None and teacher_tokenizer.pad_token_id is not None)
        else int(getattr(teacher_tokenizer, "bos_token_id", 0) or 0)
    )
    student_vocab_size = len(student_tokenizer)

    tokens_seen = 0
    opt_step = 0
    active_tokens_by_mode: dict[str, int] = {m: 0 for m in MODE_NAMES}
    metrics_acc: dict[int, dict[str, Any]] = {
        i: {
            "prose_ce": 0.0,
            "prose_jsd": 0.0,
            "prose_n": 0,
            "fim_ce": 0.0,
            "fim_n": 0,
            "conv_ce": 0.0,
            "conv_n": 0,
        }
        for i in range(len(students))
    }
    loss_history: list[dict[str, Any]] = []

    if ckpt is not None:
        opt_step = int(ckpt.get("opt_step", 0))
        tokens_seen = int(ckpt.get("tokens_seen", 0))
        saved_by_mode = ckpt.get("active_tokens_by_mode")
        if isinstance(saved_by_mode, dict):
            for m in MODE_NAMES:
                active_tokens_by_mode[m] = int(saved_by_mode.get(m, 0))
        if "rng_state" in ckpt:
            rng.setstate(ckpt["rng_state"])
        if "metrics_acc" in ckpt and len(ckpt["metrics_acc"]) == len(students):
            metrics_acc = ckpt["metrics_acc"]
        if isinstance(ckpt.get("loss_history"), list):
            loss_history = ckpt["loss_history"]
        LOGGER.info(
            "Resumed Stage 1.5 from %s (step=%d, active_tokens=%d)",
            state_path,
            opt_step,
            tokens_seen,
        )

    def _empty_win() -> dict[int, dict[str, float]]:
        return {
            i: {"prose_ce": 0.0, "prose_jsd": 0.0, "prose_n": 0.0, "fim_ce": 0.0, "fim_n": 0.0, "conv_ce": 0.0, "conv_n": 0.0}
            for i in range(len(students))
        }

    win_acc = _empty_win()
    session_start_tokens = tokens_seen
    next_save_tokens = (
        ((tokens_seen // cfg.save_every_tokens) + 1) * cfg.save_every_tokens
        if cfg.save_every_tokens > 0
        else 0
    )
    pending_milestones = sorted(m for m in cfg.keep_milestone_tokens if m > tokens_seen)
    start_time = time.monotonic()

    def _sample_prose_seqs() -> list[list[int]]:
        max_body = max(4, cfg.max_seq_len - 2)
        seqs: list[list[int]] = []
        per_seq_attempts = max(32, max_body * 2) if cfg.pack_prose else 32
        max_attempts = max(256, cfg.batch_size * per_seq_attempts)
        attempts = 0
        while len(seqs) < cfg.batch_size:
            if attempts >= max_attempts:
                raise ValueError(
                    "Prose corpus did not yield enough valid sequences after bounded retries."
                )
            packed: list[int] = []
            while len(packed) < max_body and attempts < max_attempts:
                attempts += 1
                line = prose_lines[rng.randrange(len(prose_lines))]
                toks = [
                    t
                    for t in encode_prose_segment(student_tokenizer, line, with_dummy_prefix=True)
                    if kept_ids[t] >= 0
                ]
                if len(toks) < 2:
                    continue
                if not cfg.pack_prose:
                    packed = toks[:max_body]
                    break
                if packed:
                    if len(packed) + 1 + len(toks) > max_body:
                        if len(packed) >= int(max_body * 0.6):
                            break
                        rem = max_body - len(packed) - 1
                        if rem >= 2:
                            packed.append(student_eos_id)
                            packed.extend(toks[:rem])
                        break
                    packed.append(student_eos_id)
                    packed.extend(toks)
                else:
                    packed.extend(toks[:max_body])
            if len(packed) >= 2:
                seqs.append([ctrl.bos, *packed[:max_body]])
        return seqs

    def _sample_spm_fim_batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        items: list[tuple[list[int], list[bool]]] = []
        for _ in range(cfg.aux_batch_size):
            line = prose_lines[rng.randrange(len(prose_lines))]
            left, cand, right = _synthesize_spm_fim_from_line(
                line, rng, zero_left_prob=cfg.spm_fim_zero_left_prob
            )
            style = "standard" if rng.random() < 0.5 else "none"
            ids, mask, _ = build_v3_spm_fim_ids(
                student_tokenizer, ctrl, left, cand, right, style=style, max_seq_len=cfg.max_seq_len
            )
            items.append((ids, mask))
        return _pad_masked_batch(items, student_pad_id)

    def _sample_convert_batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        items: list[tuple[list[int], list[bool]]] = []
        for _ in range(cfg.aux_batch_size):
            rec = convert_records[rng.randrange(len(convert_records))]
            reading = str(rec["reading"])
            if not rec.get("is_noisy", False) and rng.random() < cfg.convert_typo_prob:
                reading = inject_flick_typo(reading, rng)
            style = "standard" if rng.random() < 0.5 else "none"
            ids, mask = build_v3_convert_ids(
                student_tokenizer,
                ctrl,
                str(rec["left"]),
                str(rec["right"]),
                reading,
                str(rec["target"]),
                style=style,
                max_seq_len=cfg.max_seq_len,
            )
            items.append((ids, mask))
        return _pad_masked_batch(items, student_pad_id)

    while tokens_seen < cfg.target_tokens:
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)

        # Pre-sample all micro-batches for this optimizer step on CPU to know exact N_step
        # (total active predicted target tokens) before running backward (HF-spec normalization).
        step_micros: list[tuple[str, Any, int]] = []
        step_active_tokens = 0
        for _ in range(cfg.micro_steps_per_opt):
            mode = _select_next_mode_by_deficit(desired_ratios, active_tokens_by_mode)
            if mode == "prose":
                base_seqs = _sample_prose_seqs()
                style_id = (
                    ctrl.style_standard
                    if rng.random() < cfg.prose_standard_style_prob
                    else None
                )
                batch = align_prose_batch_for_kd(
                    base_seqs,
                    kept_ids_tensor=kept_ids_tensor,
                    student_pad_id=student_pad_id,
                    teacher_pad_id=teacher_pad_id,
                    style_token_id=style_id,
                )
                n_act = int(batch["active_mask"].sum().item())
                step_micros.append((mode, batch, n_act))
            else:
                tup = _sample_spm_fim_batch() if mode == "spm_fim" else _sample_convert_batch()
                n_act = int(tup[2].sum().item())
                step_micros.append((mode, tup, n_act))
            active_tokens_by_mode[mode] += n_act
            step_active_tokens += n_act

        inv_step_tokens = 1.0 / float(max(1, step_active_tokens))
        tokens_seen += step_active_tokens

        for mode, payload, _n_act in step_micros:
            token_scale = loss_weights[mode] * inv_step_tokens
            if mode == "prose":
                assert teacher_model is not None and teacher_to_student_id is not None
                batch = payload
                t_ids = batch["teacher_input_ids"].to(device, non_blocking=True)
                t_attn = batch["teacher_attention_mask"].to(device, non_blocking=True)
                active_mask = batch["active_mask"].to(device, non_blocking=True)
                s_ids = batch["student_input_ids"].to(device, non_blocking=True)
                s_attn = batch["student_attention_mask"].to(device, non_blocking=True)
                targets_active = batch["targets"].to(device, non_blocking=True)[active_mask]
                offset = int(batch["student_logit_offset"].item())

                p_t_tau = compute_teacher_marginal_probs(
                    teacher_model,
                    t_ids,
                    t_attn,
                    active_mask,
                    teacher_to_student_id,
                    student_vocab_size=student_vocab_size,
                    temperature=cfg.temperature,
                    chunk_size=cfg.lm_head_chunk_size,
                    device=device,
                    dtype=compute_dtype,
                )
                for si, student in enumerate(students):
                    ce_val, jsd_val = _student_prose_backward(
                        student,
                        s_ids,
                        s_attn,
                        active_mask,
                        targets_active,
                        p_t_tau,
                        offset=offset,
                        temperature=cfg.temperature,
                        alpha_ce=cfg.alpha_ce,
                        chunk_size=cfg.lm_head_chunk_size,
                        token_scale=token_scale,
                        device=device,
                        dtype=compute_dtype,
                    )
                    metrics_acc[si]["prose_ce"] += ce_val
                    metrics_acc[si]["prose_jsd"] += jsd_val
                    metrics_acc[si]["prose_n"] += 1
                    win_acc[si]["prose_ce"] += ce_val
                    win_acc[si]["prose_jsd"] += jsd_val
                    win_acc[si]["prose_n"] += 1.0
                del p_t_tau
            else:
                in_ids, attn_m, shift_m = payload
                in_ids = in_ids.to(device, non_blocking=True)
                attn_m = attn_m.to(device, non_blocking=True)
                shift_m = shift_m.to(device, non_blocking=True)
                for si, student in enumerate(students):
                    ce_val = _student_pure_ce_backward(
                        student,
                        in_ids,
                        attn_m,
                        shift_m,
                        token_scale=token_scale,
                        device=device,
                        dtype=compute_dtype,
                        chunk_size=cfg.lm_head_chunk_size,
                    )
                    if mode == "spm_fim":
                        metrics_acc[si]["fim_ce"] += ce_val
                        metrics_acc[si]["fim_n"] += 1
                        win_acc[si]["fim_ce"] += ce_val
                        win_acc[si]["fim_n"] += 1.0
                    else:
                        metrics_acc[si]["conv_ce"] += ce_val
                        metrics_acc[si]["conv_n"] += 1
                        win_acc[si]["conv_ce"] += ce_val
                        win_acc[si]["conv_n"] += 1.0

        lr_now = _cosine_lr_by_tokens(
            tokens_seen, cfg.target_tokens, cfg.lr, cfg.warmup_ratio, cfg.min_lr_ratio
        )
        for student, opt in zip(students, optimizers, strict=True):
            for pg in opt.param_groups:
                scale = float(pg.get("embed_lr_scale", 1.0))
                pg["lr"] = lr_now * scale
            torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.grad_clip)
            opt.step()

        opt_step += 1
        if opt_step % cfg.log_every_steps == 0 or tokens_seen >= cfg.target_tokens:
            elapsed = max(time.monotonic() - start_time, 1e-6)
            tok_s = (tokens_seen - session_start_tokens) / elapsed
            tot_m = max(1, sum(active_tokens_by_mode.values()))
            shares = (
                100.0 * active_tokens_by_mode["prose"] / tot_m,
                100.0 * active_tokens_by_mode["spm_fim"] / tot_m,
                100.0 * active_tokens_by_mode["convert"] / tot_m,
            )
            parts = []
            hist_entry: dict[str, Any] = {
                "step": opt_step,
                "active_tokens": tokens_seen,
                "lr": lr_now,
                "shares_pct": {"prose": round(shares[0], 2), "spm_fim": round(shares[1], 2), "convert": round(shares[2], 2)},
                "students": {},
            }
            for si in range(len(students)):
                w = win_acc[si]
                p_ce = w["prose_ce"] / w["prose_n"] if w["prose_n"] > 0 else float("nan")
                p_jsd = w["prose_jsd"] / w["prose_n"] if w["prose_n"] > 0 else float("nan")
                f_ce = w["fim_ce"] / w["fim_n"] if w["fim_n"] > 0 else float("nan")
                c_ce = w["conv_ce"] / w["conv_n"] if w["conv_n"] > 0 else float("nan")
                parts.append(
                    f"S{si}(prose={p_ce:.3f},jsd={p_jsd:.4f},fim={f_ce:.3f},conv={c_ce:.3f})"
                )
                hist_entry["students"][f"student_{si}"] = {
                    "prose_ce": None if math.isnan(p_ce) else round(p_ce, 4),
                    "prose_jsd": None if math.isnan(p_jsd) else round(p_jsd, 5),
                    "spm_fim_ce": None if math.isnan(f_ce) else round(f_ce, 4),
                    "convert_ce": None if math.isnan(c_ce) else round(c_ce, 4),
                }
            loss_history.append(hist_entry)
            print(
                f"[stage1.5] step={opt_step} act_tok={tokens_seen:,}/{cfg.target_tokens:,} "
                f"(P={shares[0]:.1f}% F={shares[1]:.1f}% C={shares[2]:.1f}%) "
                f"lr={lr_now:.2e} {tok_s:,.0f} act_tok/s | " + " | ".join(parts),
                flush=True,
            )
            win_acc = _empty_win()

        while pending_milestones and tokens_seen >= pending_milestones[0]:
            ms_tok = pending_milestones.pop(0)
            tag = (
                f"milestone_{ms_tok // 1_000_000}m"
                if (ms_tok >= 1_000_000 and ms_tok % 1_000_000 == 0)
                else f"milestone_{ms_tok}"
            )
            for student, sdir, odir in zip(students, cfg.student_dirs, cfg.output_dirs, strict=True):
                ms_dir = Path(odir) / tag
                _copy_tokenizer_sidecars(Path(sdir), ms_dir)
                student.save_pretrained(ms_dir)
            LOGGER.info("Saved milestone snapshot %s at %d active tokens.", tag, tokens_seen)

        should_save_step = cfg.save_every_steps > 0 and opt_step % cfg.save_every_steps == 0
        should_save_tok = cfg.save_every_tokens > 0 and tokens_seen >= next_save_tokens
        if should_save_step or should_save_tok:
            _save_stage15_checkpoint(
                students,
                optimizers,
                cfg.student_dirs,
                cfg.output_dirs,
                state_path,
                cfg=cfg,
                opt_step=opt_step,
                tokens_seen=tokens_seen,
                active_tokens_by_mode=active_tokens_by_mode,
                rng=rng,
                metrics_acc=metrics_acc,
                loss_history=loss_history,
            )
            if should_save_tok:
                next_save_tokens = ((tokens_seen // cfg.save_every_tokens) + 1) * cfg.save_every_tokens

    _save_stage15_checkpoint(
        students,
        optimizers,
        cfg.student_dirs,
        cfg.output_dirs,
        state_path,
        cfg=cfg,
        opt_step=opt_step,
        tokens_seen=tokens_seen,
        active_tokens_by_mode=active_tokens_by_mode,
        rng=rng,
        metrics_acc=metrics_acc,
        loss_history=loss_history,
    )

    tot_m = max(1, sum(active_tokens_by_mode.values()))
    summary: dict[str, Any] = {
        "config": asdict(cfg),
        "loss_normalization_spec": {
            "token_unit": "active_predicted_target_tokens",
            "desired_target_token_ratios": desired_ratios,
            "realized_target_token_counts": active_tokens_by_mode,
            "realized_target_token_ratios": {
                m: round(active_tokens_by_mode[m] / tot_m, 4) for m in MODE_NAMES
            },
            "task_loss_weights": loss_weights,
            "prose_distill_formula": f"{cfg.alpha_ce}*CE + {1.0 - cfg.alpha_ce}*{cfg.temperature}^2*JSD",
            "grad_accum_normalization": "sum(w_mode * token_loss_sum) / total_active_target_tokens_in_step",
        },
        "oov_map_stats": map_stats,
        "opt_steps": opt_step,
        "tokens_seen": tokens_seen,
        "elapsed_sec": time.monotonic() - start_time,
        "loss_history": loss_history,
        "students": {},
    }
    for si, odir in enumerate(cfg.output_dirs):
        out_path = Path(odir)
        m = metrics_acc[si]
        summary["students"][f"student_{si}"] = {
            "output_dir": str(out_path),
            "prose_ce": m["prose_ce"] / m["prose_n"] if m["prose_n"] > 0 else None,
            "prose_jsd": m["prose_jsd"] / m["prose_n"] if m["prose_n"] > 0 else None,
            "spm_fim_ce": m["fim_ce"] / m["fim_n"] if m["fim_n"] > 0 else None,
            "convert_ce": m["conv_ce"] / m["conv_n"] if m["conv_n"] > 0 else None,
            "last_window": loss_history[-1]["students"][f"student_{si}"] if loss_history else None,
        }

    rendered_summary = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    for odir in cfg.output_dirs:
        (Path(odir) / "stage15_summary.json").write_text(rendered_summary, encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Stage 1.5 token-normalized multi-mode JSD-KD trainer.")
    parser.add_argument("--teacher-model", default="llm-jp/llm-jp-3-7.2b")
    parser.add_argument("--student-dirs", nargs="+", required=True)
    parser.add_argument("--output-dirs", nargs="+", required=True)
    parser.add_argument("--prose-corpus", nargs="*", default=[])
    parser.add_argument("--convert-jsonl", nargs="*", default=[])
    parser.add_argument("--target-tokens", type=int, default=20_000_000)
    parser.add_argument("--max-seq-len", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--aux-batch-size", type=int, default=32)
    parser.add_argument("--micro-steps-per-opt", type=int, default=8)
    parser.add_argument("--no-pack-prose", action="store_true")
    parser.add_argument("--task-target-ratios", nargs=3, type=float, default=[0.65, 0.15, 0.20])
    parser.add_argument("--task-loss-weights", nargs=3, type=float, default=[1.0, 1.0, 1.0])
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--temperature", type=float, default=1.5)
    parser.add_argument("--alpha-ce", type=float, default=0.25)
    parser.add_argument("--lm-head-chunk-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=606)
    parser.add_argument("--log-every-steps", type=int, default=25)
    parser.add_argument("--save-every-tokens", type=int, default=5_000_000)
    parser.add_argument("--save-every-steps", type=int, default=0)
    parser.add_argument("--keep-milestone-tokens", nargs="*", type=int, default=[])
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    cfg = Stage15Config(
        teacher_model=args.teacher_model,
        student_dirs=tuple(args.student_dirs),
        output_dirs=tuple(args.output_dirs),
        prose_corpus_paths=tuple(args.prose_corpus),
        convert_jsonl_paths=tuple(args.convert_jsonl),
        target_tokens=args.target_tokens,
        max_seq_len=args.max_seq_len,
        batch_size=args.batch_size,
        aux_batch_size=args.aux_batch_size,
        micro_steps_per_opt=args.micro_steps_per_opt,
        pack_prose=not args.no_pack_prose,
        task_target_ratios=(
            float(args.task_target_ratios[0]),
            float(args.task_target_ratios[1]),
            float(args.task_target_ratios[2]),
        ),
        task_loss_weights=(
            float(args.task_loss_weights[0]),
            float(args.task_loss_weights[1]),
            float(args.task_loss_weights[2]),
        ),
        lr=args.lr,
        temperature=args.temperature,
        alpha_ce=args.alpha_ce,
        lm_head_chunk_size=args.lm_head_chunk_size,
        seed=args.seed,
        log_every_steps=args.log_every_steps,
        save_every_tokens=args.save_every_tokens,
        save_every_steps=args.save_every_steps,
        keep_milestone_tokens=tuple(int(x) for x in args.keep_milestone_tokens),
        resume=not args.no_resume,
        attn_implementation=args.attn_implementation,
        device_spec=args.device,
    )
    summary = run_stage15_interleaved(cfg)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
