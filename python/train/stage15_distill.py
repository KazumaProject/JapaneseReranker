"""Stage 1.5 interleaved 5:1:1 distillation trainer for Nazuna v3 (Lite + High).

Implements the Draft v4 training contract:
  - Single token-driven cosine LR schedule interleaving 5 PROSE : 1 SPM-FIM : 1 CONVERT per cycle.
  - PROSE (5/7): length-packed sequences (~1,500 real tokens/fwd, <3% pad) distilled from 1-pass
    ``llm-jp-3-7.2b`` forward into 1 or more unified-vocab students sequentially with exact fp32
    chunked ``index_add_`` OOV prefix-marginalization at tau=1.0 followed by tau=1.5 bounded JSD.
  - SPM-FIM (1/7): pure CE on candidate + <END>, 25-30% sentence-initial (L=0, R!=0), right != "".
  - CONVERT (1/7): pure CE on <YOMI_OUT> onward + <END>, target unconditionally ▁=0,
    25% 12-key flick-typo & dakuten-omission noise (only on clean records).
  - FP32 student master weights + ``create_optimizer`` (no weight decay on norms/biases/embeddings)
    with BF16 Tensor Core autocast to avoid BF16 weight-update underflow.
  - Atomic checkpointing + exact teacher-vocab slicing for padded ``lm_head`` rows (99,584 vs 99,574).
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

    # Check if student has raw HF Unigram backend (no add_dummy_prefix, no Metaspace escaping).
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
            # Longest-prefix fallback for synthetic/non-Unigram unit-test tokenizers.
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

    # Hard startup assertions required by Draft v4 §4.3.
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
        # e.g., llm-jp-3 models have config.vocab_size=99,584 vs len(tokenizer)=99,574 (10 padded rows).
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
    """Compute temperature-smoothed teacher target probs ``p_T_tau`` over student vocab in fp32.

    Uses ``torch.no_grad()`` (NOT ``inference_mode()``) so ``p_T_tau`` can safely participate
    in downstream autograd JSD backward without triggering PyTorch inference-tensor errors.
    """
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
) -> tuple[torch.Tensor, float, float]:
    """Compute ``alpha_ce * CE + (1 - alpha_ce) * tau^2 * JSD(p_T_tau || p_S_tau)`` in fp32 chunks."""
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

        # Exact 0 * log(0 / m) = 0 handling for zero-mass teacher entries (e.g. CONTROL tokens).
        p_t_pos = p_t > 0
        log_p_t = torch.where(p_t_pos, torch.log(p_t.clamp_min(1e-30)), torch.zeros_like(p_t))
        kl_t_m = torch.where(p_t_pos, p_t * (log_p_t - log_m), torch.zeros_like(p_t)).sum(dim=-1)
        kl_s_m = (p_s * (log_p_s - log_m)).sum(dim=-1)
        jsd_sum = jsd_sum + 0.5 * (kl_t_m + kl_s_m).sum()

    ce_mean = ce_sum / float(n_active)
    jsd_mean = jsd_sum / float(n_active)
    total = alpha_ce * ce_mean + (1.0 - alpha_ce) * (temperature * temperature) * jsd_mean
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
    loss_scale: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[float, float]:
    """Run one student's PROSE forward + JSD-KD backward inside an isolated scope to free all activations."""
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

    loss, ce_val, jsd_val = compute_student_jsd_ce_loss(
        active_logits,
        targets_active,
        p_t_tau,
        temperature=temperature,
        alpha_ce=alpha_ce,
        chunk_size=chunk_size,
    )
    (loss * loss_scale).backward()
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
            return ce_sum / float(n_active), n_active
        logits = student_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).logits
        active_logits = logits[:, :-1, :][shifted_mask].float()
        return F.cross_entropy(active_logits, targets, reduction="mean"), n_active


def align_prose_batch_for_kd(
    base_seqs: Sequence[Sequence[int]],
    *,
    kept_ids_tensor: torch.Tensor,
    student_pad_id: int,
    teacher_pad_id: int,
    style_token_id: int | None = None,
) -> dict[str, torch.Tensor]:
    """Build causally aligned student & teacher PROSE tensors.

    When ``style_token_id`` is provided, the student receives ``[BOS, STYLE, t_1, ..., t_{L-1}]``
    while the teacher receives ``[BOS_T, map(t_1), ..., map(t_{L-1})]``. Thus
    ``student_logits[:, 1:-1]`` aligns 1-to-1 with ``teacher_logits[:, :-1]`` predicting
    ``[t_1, ..., t_{L-1}]``.
    """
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
                    lbl = int(obj.get("label", 0))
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


@dataclass
class Stage15Config:
    """Hyperparameters for Stage 1.5 5:1:1 interleaved distillation."""

    teacher_model: str
    student_dirs: tuple[str, ...]
    output_dirs: tuple[str, ...]
    prose_corpus_paths: tuple[str, ...]
    convert_jsonl_paths: tuple[str, ...]
    target_tokens: int = 20_000_000
    max_seq_len: int = 192
    batch_size: int = 8  # B * T <= 1536 (strictly <= 2048 for A100-40GB VRAM safety)
    grad_accum_cycles: int = 2  # 1 cycle = 7 micro-steps (5 PROSE + 1 SPM-FIM + 1 CONVERT)
    pack_prose: bool = True  # Pack short corpus lines up to max_seq_len-2 for ~8x A100 utilization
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
    """Exact token-driven linear warmup + cosine decay (unbiased by corpus line length)."""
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
    output_dirs: Sequence[str],
    state_path: Path,
    *,
    opt_step: int,
    tokens_seen: int,
    rng: random.Random,
    metrics_acc: dict[int, dict[str, Any]],
) -> None:
    for student, odir in zip(students, output_dirs, strict=True):
        student.save_pretrained(odir)
    tmp_state = state_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "opt_step": opt_step,
            "tokens_seen": tokens_seen,
            "rng_state": rng.getstate(),
            "metrics_acc": metrics_acc,
            "optimizers": [opt.state_dict() for opt in optimizers],
        },
        tmp_state,
    )
    os.replace(tmp_state, state_path)


def run_stage15_interleaved(cfg: Stage15Config) -> dict[str, Any]:
    """Run 5:1:1 interleaved Stage 1.5 distillation for 1 or more unified-vocab students."""
    if len(cfg.student_dirs) != len(cfg.output_dirs) or not cfg.student_dirs:
        raise ValueError("Provide matching non-empty student_dirs and output_dirs.")
    if cfg.batch_size * cfg.max_seq_len > 2048:
        LOGGER.warning(
            "B*T=%d exceeds 2048 A100-40GB safety target; clamping batch_size to %d.",
            cfg.batch_size * cfg.max_seq_len,
            max(1, 2048 // cfg.max_seq_len),
        )
        cfg.batch_size = max(1, 2048 // cfg.max_seq_len)

    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = select_device(cfg.device_spec)
    compute_dtype = get_default_dtype(device)

    # Load unified student tokenizer & kept_ids from student 0 (verify all students share exact vocab).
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

    # Load teacher tokenizer + model (bf16 on CUDA, frozen) & build verified OOV mapping.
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

    # Load students once in FP32 master weights (loading from output_dir directly on resume to avoid
    # double GPU allocation & Drive I/O) and copy tokenizer/sidecar files upfront so intermediate
    # checkpoints are immediately evaluable.
    state_path = Path(cfg.output_dirs[0]) / "stage15_state.pt"
    ckpt = (
        torch.load(state_path, map_location="cpu", weights_only=False)
        if (cfg.resume and state_path.is_file())
        else None
    )

    students: list[PreTrainedModel] = []
    optimizers: list[torch.optim.Optimizer] = []
    for si, (sdir, odir) in enumerate(zip(cfg.student_dirs, cfg.output_dirs, strict=True)):
        out_path = Path(odir)
        out_path.mkdir(parents=True, exist_ok=True)
        for fname in (
            "tokenizer.json",
            "tokenizer.model",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "kept_ids.json",
            "prune_stats.json",
            "minitron_stats.json",
        ):
            src_f = Path(sdir) / fname
            dst_f = out_path / fname
            if src_f.is_file() and (not dst_f.exists() or src_f.resolve() != dst_f.resolve()):
                dst_f.write_bytes(src_f.read_bytes())

        load_dir = (
            out_path
            if (ckpt is not None and (out_path / "config.json").is_file())
            else Path(sdir)
        )
        model = AutoModelForCausalLM.from_pretrained(
            str(load_dir), **from_pretrained_dtype_kwargs(torch.float32)
        ).to(device)
        model.train()
        opt = create_optimizer(
            model,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            betas=(0.9, 0.95),
        )
        if ckpt is not None:
            opt_sd = ckpt.get("optimizers", [])
            if si < len(opt_sd):
                opt.load_state_dict(opt_sd[si])
        students.append(model)
        optimizers.append(opt)

    prose_lines = _load_lines([Path(p) for p in cfg.prose_corpus_paths])
    if not prose_lines:
        raise ValueError(f"No prose corpus lines loaded from {cfg.prose_corpus_paths}")
    convert_records = _load_convert_records([Path(p) for p in cfg.convert_jsonl_paths])
    if not convert_records:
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
        if teacher_tokenizer.pad_token_id is not None
        else int(teacher_tokenizer.bos_token_id or 0)
    )
    student_vocab_size = len(student_tokenizer)

    micro_steps_per_opt = 7 * cfg.grad_accum_cycles
    tokens_seen = 0
    opt_step = 0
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

    if ckpt is not None:
        opt_step = int(ckpt.get("opt_step", 0))
        tokens_seen = int(ckpt.get("tokens_seen", 0))
        if "rng_state" in ckpt:
            rng.setstate(ckpt["rng_state"])
        if "metrics_acc" in ckpt and len(ckpt["metrics_acc"]) == len(students):
            metrics_acc = ckpt["metrics_acc"]
        LOGGER.info(
            "Resumed Stage 1.5 from %s (step=%d, tokens=%d)", state_path, opt_step, tokens_seen
        )

    session_start_tokens = tokens_seen
    next_save_tokens = (
        ((tokens_seen // cfg.save_every_tokens) + 1) * cfg.save_every_tokens
        if cfg.save_every_tokens > 0
        else 0
    )
    start_time = time.monotonic()

    def _sample_prose_seqs() -> list[list[int]]:
        """Sample ``batch_size`` PROSE sequences, optionally packing multiple lines up to ``max_seq_len - 2``."""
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
                        # Emit packed window if already reasonably full (>= 60%), else top up.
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
        for _ in range(cfg.batch_size):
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
        for _ in range(cfg.batch_size):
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

    cycle_modes = ("prose", "prose", "prose", "prose", "prose", "spm_fim", "convert")
    loss_scale = 1.0 / float(micro_steps_per_opt)

    while tokens_seen < cfg.target_tokens:
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)

        for _ in range(cfg.grad_accum_cycles):
            for mode in cycle_modes:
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
                    tokens_seen += int(targets_active.shape[0])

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
                            loss_scale=loss_scale,
                            device=device,
                            dtype=compute_dtype,
                        )
                        metrics_acc[si]["prose_ce"] += ce_val
                        metrics_acc[si]["prose_jsd"] += jsd_val
                        metrics_acc[si]["prose_n"] += 1
                    del p_t_tau
                else:
                    in_ids, attn_m, shift_m = (
                        _sample_spm_fim_batch() if mode == "spm_fim" else _sample_convert_batch()
                    )
                    in_ids = in_ids.to(device, non_blocking=True)
                    attn_m = attn_m.to(device, non_blocking=True)
                    shift_m = shift_m.to(device, non_blocking=True)
                    tokens_seen += int(attn_m.sum().item())
                    for si, student in enumerate(students):
                        loss, _ = compute_pure_ce_loss(
                            student,
                            in_ids,
                            attn_m,
                            shift_m,
                            device=device,
                            dtype=compute_dtype,
                            chunk_size=cfg.lm_head_chunk_size,
                        )
                        (loss * loss_scale).backward()
                        val = float(loss.detach().item())
                        del loss
                        if mode == "spm_fim":
                            metrics_acc[si]["fim_ce"] += val
                            metrics_acc[si]["fim_n"] += 1
                        else:
                            metrics_acc[si]["conv_ce"] += val
                            metrics_acc[si]["conv_n"] += 1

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
            parts = []
            for si, m in metrics_acc.items():
                p_ce = m["prose_ce"] / max(1, m["prose_n"])
                p_jsd = m["prose_jsd"] / max(1, m["prose_n"])
                f_ce = m["fim_ce"] / max(1, m["fim_n"])
                c_ce = m["conv_ce"] / max(1, m["conv_n"])
                parts.append(
                    f"S{si}(prose={p_ce:.3f},jsd={p_jsd:.4f},fim={f_ce:.3f},conv={c_ce:.3f})"
                )
            print(
                f"[stage1.5] step={opt_step} tok={tokens_seen:,}/{cfg.target_tokens:,} "
                f"lr={lr_now:.2e} {tok_s:,.0f} tok/s | " + " | ".join(parts),
                flush=True,
            )

        should_save_step = cfg.save_every_steps > 0 and opt_step % cfg.save_every_steps == 0
        should_save_tok = cfg.save_every_tokens > 0 and tokens_seen >= next_save_tokens
        if should_save_step or should_save_tok:
            _save_stage15_checkpoint(
                students,
                optimizers,
                cfg.output_dirs,
                state_path,
                opt_step=opt_step,
                tokens_seen=tokens_seen,
                rng=rng,
                metrics_acc=metrics_acc,
            )
            if should_save_tok:
                next_save_tokens = ((tokens_seen // cfg.save_every_tokens) + 1) * cfg.save_every_tokens

    # Final atomic checkpoint + tokenizer/sidecar copy + complete summary written to every student dir.
    _save_stage15_checkpoint(
        students,
        optimizers,
        cfg.output_dirs,
        state_path,
        opt_step=opt_step,
        tokens_seen=tokens_seen,
        rng=rng,
        metrics_acc=metrics_acc,
    )

    summary: dict[str, Any] = {
        "config": asdict(cfg),
        "oov_map_stats": map_stats,
        "opt_steps": opt_step,
        "tokens_seen": tokens_seen,
        "elapsed_sec": time.monotonic() - start_time,
        "students": {},
    }
    for si, odir in enumerate(cfg.output_dirs):
        out_path = Path(odir)
        m = metrics_acc[si]
        summary["students"][f"student_{si}"] = {
            "output_dir": str(out_path),
            "prose_ce": m["prose_ce"] / max(1, m["prose_n"]),
            "prose_jsd": m["prose_jsd"] / max(1, m["prose_n"]),
            "spm_fim_ce": m["fim_ce"] / max(1, m["fim_n"]),
            "convert_ce": m["conv_ce"] / max(1, m["conv_n"]),
        }

    rendered_summary = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    for odir in cfg.output_dirs:
        (Path(odir) / "stage15_summary.json").write_text(rendered_summary, encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Stage 1.5 5:1:1 interleaved JSD-KD trainer.")
    parser.add_argument("--teacher-model", default="llm-jp/llm-jp-3-7.2b")
    parser.add_argument("--student-dirs", nargs="+", required=True)
    parser.add_argument("--output-dirs", nargs="+", required=True)
    parser.add_argument("--prose-corpus", nargs="+", required=True)
    parser.add_argument("--convert-jsonl", nargs="+", required=True)
    parser.add_argument("--target-tokens", type=int, default=20_000_000)
    parser.add_argument("--max-seq-len", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-cycles", type=int, default=2)
    parser.add_argument("--no-pack-prose", action="store_true")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--temperature", type=float, default=1.5)
    parser.add_argument("--alpha-ce", type=float, default=0.25)
    parser.add_argument("--lm-head-chunk-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=606)
    parser.add_argument("--log-every-steps", type=int, default=25)
    parser.add_argument("--save-every-tokens", type=int, default=5_000_000)
    parser.add_argument("--save-every-steps", type=int, default=0)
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
        grad_accum_cycles=args.grad_accum_cycles,
        pack_prose=not args.no_pack_prose,
        lr=args.lr,
        temperature=args.temperature,
        alpha_ce=args.alpha_ce,
        lm_head_chunk_size=args.lm_head_chunk_size,
        seed=args.seed,
        log_every_steps=args.log_every_steps,
        save_every_tokens=args.save_every_tokens,
        save_every_steps=args.save_every_steps,
        resume=not args.no_resume,
        attn_implementation=args.attn_implementation,
        device_spec=args.device,
    )
    summary = run_stage15_interleaved(cfg)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
