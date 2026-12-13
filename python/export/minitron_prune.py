"""RoPE-preserving and QK_K=256-aligned Minitron structured pruning for Nazuna v3.

Implements calibration-driven structured compression of Llama-family models (such as
``llm-jp-3-150m`` and ``llm-jp-3-440m``) while strictly preserving:
  1. RoPE ``head_dim`` (never slicing inside a head's rotary subspace).
  2. ``QK_K = 256`` alignment on ``hidden_size``, ``intermediate_size``, and ``vocab_size``
     so ``llama-quantize`` produces zero fallback tensors.
  3. Balanced cosine-similarity clustering of surviving Q heads into ``num_key_value_heads``
     GQA groups, reordering Q/O head blocks contiguously to match ``repeat_kv``.
  4. Clean instantiation via ``AutoModelForCausalLM.from_config`` + ``load_state_dict(strict=True)``
     so no stale cached attention attributes survive across ``transformers`` versions.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import logging
import shutil
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from python.export.prune_vocab import blend_untied_to_tied_embeddings
from python.utils.device import from_pretrained_dtype_kwargs

LOGGER = logging.getLogger(__name__)

QK_K_ALIGNMENT = 256


@dataclass(frozen=True)
class MinitronPreset:
    """Named Nazuna v3 architectural compression target."""

    name: str
    target_hidden_size: int
    target_intermediate_size: int
    target_num_heads: int
    target_num_kv_heads: int
    keep_layers: tuple[int, ...] | None = None
    tie_embeddings: bool = True


MINITRON_PRESETS: dict[str, MinitronPreset] = {
    # Lite primary (from llm-jp-3-150m: 12L, H=512, Q=8->8, KV=8->2, inter=2048->1280, head_dim=64)
    "L1b": MinitronPreset(
        name="L1b",
        target_hidden_size=512,
        target_intermediate_size=1280,
        target_num_heads=8,
        target_num_kv_heads=2,
        keep_layers=None,
        tie_embeddings=True,
    ),
    # Lite ultra-compact (from llm-jp-3-150m: inter=2048->1024)
    "L1a-256": MinitronPreset(
        name="L1a-256",
        target_hidden_size=512,
        target_intermediate_size=1024,
        target_num_heads=8,
        target_num_kv_heads=2,
        keep_layers=None,
        tie_embeddings=True,
    ),
    # Lite 8L depth ablation (from llm-jp-3-150m: 8L, inter=1792, KV=2)
    "L2": MinitronPreset(
        name="L2",
        target_hidden_size=512,
        target_intermediate_size=1792,
        target_num_heads=8,
        target_num_kv_heads=2,
        keep_layers=(0, 1, 3, 5, 6, 8, 10, 11),
        tie_embeddings=True,
    ),
    # High primary (from llm-jp-3-440m: 16L, H=1024->768, Q=8->6, KV=8->2, head_dim=128, inter=3584->2048)
    "H1-fixed": MinitronPreset(
        name="H1-fixed",
        target_hidden_size=768,
        target_intermediate_size=2048,
        target_num_heads=6,
        target_num_kv_heads=2,
        keep_layers=None,
        tie_embeddings=True,
    ),
    # High reference (from llm-jp-3-150m: unpruned 12L MHA 8:8, H=512, inter=2048)
    "H3": MinitronPreset(
        name="H3",
        target_hidden_size=512,
        target_intermediate_size=2048,
        target_num_heads=8,
        target_num_kv_heads=8,
        keep_layers=None,
        tie_embeddings=True,
    ),
    # High candidate H4-12L (from llm-jp-3-440m: H=1024 & Q=8 UNPRUNED, 12L, KV=8->2, inter=3584->2048, ~81 MiB Q4+Q6)
    "H4-12L": MinitronPreset(
        name="H4-12L",
        target_hidden_size=1024,
        target_intermediate_size=2048,
        target_num_heads=8,
        target_num_kv_heads=2,
        keep_layers=(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 14, 15),
        tie_embeddings=True,
    ),
    # High candidate H4-16L (from llm-jp-3-440m: 16L, H=1024, Q=8 ALL UNPRUNED, only KV=8->2 & inter=3584->2048, ~103 MiB Q4+Q6)
    "H4-16L": MinitronPreset(
        name="H4-16L",
        target_hidden_size=1024,
        target_intermediate_size=2048,
        target_num_heads=8,
        target_num_kv_heads=2,
        keep_layers=None,
        tie_embeddings=True,
    ),
}


def resolve_head_dim(config) -> int:
    head_dim = getattr(config, "head_dim", None)
    if head_dim is not None and int(head_dim) > 0:
        return int(head_dim)
    return int(config.hidden_size) // int(config.num_attention_heads)


def validate_pruning_geometry(
    config,
    *,
    target_hidden_size: int,
    target_intermediate_size: int,
    target_num_heads: int,
    target_num_kv_heads: int,
    keep_layers: Sequence[int] | None = None,
    enforce_qk_k_alignment: bool = True,
) -> int:
    """Validate RoPE head_dim preservation, GQA divisibility, and QK_K=256 alignment."""
    orig_h = int(config.hidden_size)
    orig_inter = int(config.intermediate_size)
    orig_q = int(config.num_attention_heads)
    orig_kv = int(getattr(config, "num_key_value_heads", orig_q))
    orig_layers = int(config.num_hidden_layers)
    vocab_size = int(config.vocab_size)
    head_dim = resolve_head_dim(config)

    if target_hidden_size <= 0 or target_hidden_size > orig_h:
        raise ValueError(f"target_hidden_size={target_hidden_size} out of range (0, {orig_h}].")
    if target_intermediate_size <= 0 or target_intermediate_size > orig_inter:
        raise ValueError(
            f"target_intermediate_size={target_intermediate_size} out of range (0, {orig_inter}]."
        )
    if target_num_heads <= 0 or target_num_heads > orig_q:
        raise ValueError(f"target_num_heads={target_num_heads} out of range (0, {orig_q}].")
    if target_num_kv_heads <= 0 or target_num_kv_heads > orig_kv:
        raise ValueError(f"target_num_kv_heads={target_num_kv_heads} out of range (0, {orig_kv}].")
    if target_num_heads % target_num_kv_heads != 0:
        raise ValueError(
            f"target_num_heads ({target_num_heads}) must be divisible by "
            f"target_num_kv_heads ({target_num_kv_heads})."
        )
    if target_num_heads * head_dim != target_hidden_size:
        raise ValueError(
            f"RoPE head_dim={head_dim} preservation requires "
            f"target_num_heads * head_dim == target_hidden_size, got "
            f"{target_num_heads} * {head_dim} != {target_hidden_size}."
        )
    if keep_layers is not None:
        if not keep_layers:
            raise ValueError("keep_layers must be non-empty when specified.")
        if len(set(keep_layers)) != len(keep_layers):
            raise ValueError(f"keep_layers contains duplicates: {keep_layers}")
        for li in keep_layers:
            if not (0 <= li < orig_layers):
                raise ValueError(f"Layer index {li} out of range [0, {orig_layers}).")

    if enforce_qk_k_alignment:
        for label, val in (
            ("target_hidden_size", target_hidden_size),
            ("target_intermediate_size", target_intermediate_size),
            ("vocab_size", vocab_size),
        ):
            if val % QK_K_ALIGNMENT != 0:
                raise ValueError(
                    f"QK_K alignment violation: {label}={val} is not a multiple of {QK_K_ALIGNMENT}."
                )
    return head_dim


def cluster_heads_balanced(
    head_vectors: torch.Tensor,
    num_groups: int,
) -> list[list[int]]:
    """Partition ``N`` head vectors into ``num_groups`` equal-sized groups maximizing cosine similarity.

    Uses exact partition enumeration when ``N`` is small (all Nazuna v3 models have ``N <= 8``,
    giving at most 35 unique balanced partitions) and falls back to balanced greedy clustering
    for larger ``N``.
    """
    n_heads = int(head_vectors.shape[0])
    if num_groups <= 0 or n_heads % num_groups != 0:
        raise ValueError(f"Cannot partition {n_heads} heads into {num_groups} equal groups.")
    group_size = n_heads // num_groups
    if num_groups == 1:
        return [list(range(n_heads))]
    if group_size == 1:
        return [[i] for i in range(n_heads)]

    normed = F.normalize(head_vectors.float(), p=2, dim=-1, eps=1e-8)
    sim = normed @ normed.T  # [N, N]

    def _enumerate_partitions(remaining: tuple[int, ...], groups_left: int):
        if groups_left == 1:
            yield (remaining,)
            return
        first = remaining[0]
        rest = remaining[1:]
        for comb in itertools.combinations(rest, group_size - 1):
            group = (first, *comb)
            used = set(group)
            rem = tuple(x for x in remaining if x not in used)
            for tail in _enumerate_partitions(rem, groups_left - 1):
                yield (group, *tail)

    # Exact enumeration is tiny for N <= 10 (e.g., 8 heads into 2 groups -> 35 partitions;
    # 6 heads into 2 groups -> 10 partitions; 8 heads into 4 groups -> 105 partitions).
    if n_heads <= 10:
        best_score = -float("inf")
        best_part: tuple[tuple[int, ...], ...] | None = None
        for part in _enumerate_partitions(tuple(range(n_heads)), num_groups):
            score = 0.0
            for grp in part:
                idx = list(grp)
                sub = sim[idx][:, idx]
                score += float(sub.sum().item())
            if score > best_score:
                best_score = score
                best_part = part
        assert best_part is not None
        return [list(grp) for grp in best_part]

    # Deterministic balanced greedy fallback for N > 10.
    unassigned = list(range(n_heads))
    groups: list[list[int]] = []
    for _ in range(num_groups):
        seed_idx = unassigned.pop(0)
        grp = [seed_idx]
        while len(grp) < group_size:
            mean_vec = F.normalize(normed[grp].mean(dim=0, keepdim=True), p=2, dim=-1, eps=1e-8)
            scores = (normed[unassigned] @ mean_vec.T).squeeze(-1)
            pick_pos = int(torch.argmax(scores).item())
            grp.append(unassigned.pop(pick_pos))
        groups.append(sorted(grp))
    return groups


@dataclass
class CalibrationImportance:
    """Activation-based (or weight-norm fallback) structural importance scores."""

    hidden_scores: torch.Tensor  # [orig_H]
    head_scores: list[torch.Tensor]  # [L][orig_Q]
    mlp_scores: list[torch.Tensor]  # [L][orig_inter]
    calibration_tokens: int


def collect_calibration_importance(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase | None,
    calib_texts: Sequence[str],
    *,
    device: torch.device | None = None,
    max_seq_len: int = 192,
    batch_size: int = 16,
) -> CalibrationImportance:
    """Measure global hidden, per-layer Q-head, and per-layer MLP importance via calibration texts."""
    cfg = model.config
    orig_h = int(cfg.hidden_size)
    orig_q = int(cfg.num_attention_heads)
    orig_inter = int(cfg.intermediate_size)
    head_dim = resolve_head_dim(cfg)
    layers = model.model.layers
    n_layers = len(layers)

    if device is None:
        device = next(model.parameters()).device

    if not calib_texts or tokenizer is None:
        LOGGER.warning("No calibration texts provided; falling back to weight L2 norms.")
        with torch.no_grad():
            hidden_sq = model.get_input_embeddings().weight.float().pow(2).mean(dim=0).cpu()
            head_scores: list[torch.Tensor] = []
            mlp_scores: list[torch.Tensor] = []
            for layer in layers:
                o_w = layer.self_attn.o_proj.weight.float()  # [H, Q*head_dim]
                head_sq = o_w.view(orig_h, orig_q, head_dim).pow(2).sum(dim=(0, 2)).cpu()
                head_scores.append(head_sq.sqrt())
                d_w = layer.mlp.down_proj.weight.float()  # [H, inter]
                mlp_scores.append(d_w.pow(2).sum(dim=0).cpu().sqrt())
        return CalibrationImportance(
            hidden_scores=hidden_sq.sqrt(),
            head_scores=head_scores,
            mlp_scores=mlp_scores,
            calibration_tokens=0,
        )

    hidden_sq = torch.zeros(orig_h, dtype=torch.float64, device=device)
    head_sq_list = [torch.zeros(orig_q, dtype=torch.float64, device=device) for _ in range(n_layers)]
    mlp_sq_list = [torch.zeros(orig_inter, dtype=torch.float64, device=device) for _ in range(n_layers)]

    handles = []
    active_mask_ref: list[torch.Tensor | None] = [None]

    def _masked_flat(tensor: torch.Tensor) -> torch.Tensor:
        mask = active_mask_ref[0]
        if mask is not None and tensor.dim() == 3:
            return tensor[mask].float()
        return tensor.reshape(-1, tensor.shape[-1]).float()

    def _make_norm_hook():
        def _hook(_mod, _inp, out):
            x = out[0] if isinstance(out, tuple) else out
            flat = _masked_flat(x)
            hidden_sq.add_(flat.pow(2).sum(dim=0, dtype=torch.float64))

        return _hook

    def _make_oproj_pre_hook(li: int):
        def _hook(_mod, inp):
            x = inp[0]
            flat = _masked_flat(x)  # [N_tok, Q * head_dim]
            per_head = flat.view(-1, orig_q, head_dim).pow(2).sum(dim=(0, 2), dtype=torch.float64)
            head_sq_list[li].add_(per_head)

        return _hook

    def _make_downproj_pre_hook(li: int):
        def _hook(_mod, inp):
            x = inp[0]
            flat = _masked_flat(x)  # [N_tok, inter]
            mlp_sq_list[li].add_(flat.pow(2).sum(dim=0, dtype=torch.float64))

        return _hook

    for li, layer in enumerate(layers):
        handles.append(layer.input_layernorm.register_forward_hook(_make_norm_hook()))
        handles.append(layer.post_attention_layernorm.register_forward_hook(_make_norm_hook()))
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(_make_oproj_pre_hook(li)))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(_make_downproj_pre_hook(li)))
    handles.append(model.model.norm.register_forward_hook(_make_norm_hook()))

    pad_id = (
        int(tokenizer.pad_token_id)
        if tokenizer.pad_token_id is not None
        else (int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else 0)
    )
    total_tokens = 0
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for start in range(0, len(calib_texts), batch_size):
                batch_texts = [t for t in calib_texts[start : start + batch_size] if t.strip()]
                if not batch_texts:
                    continue
                encoded_seqs = [
                    tokenizer.encode(t, add_special_tokens=True)[:max_seq_len] for t in batch_texts
                ]
                encoded_seqs = [s for s in encoded_seqs if s]
                if not encoded_seqs:
                    continue
                max_len = max(len(s) for s in encoded_seqs)
                input_ids = torch.full((len(encoded_seqs), max_len), pad_id, dtype=torch.long)
                attn_mask = torch.zeros((len(encoded_seqs), max_len), dtype=torch.long)
                for row_i, seq in enumerate(encoded_seqs):
                    input_ids[row_i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                    attn_mask[row_i, : len(seq)] = 1
                    total_tokens += len(seq)
                input_ids = input_ids.to(device)
                attn_mask = attn_mask.to(device)
                active_mask_ref[0] = attn_mask.bool()
                model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
    finally:
        active_mask_ref[0] = None
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    return CalibrationImportance(
        hidden_scores=hidden_sq.sqrt().float().cpu(),
        head_scores=[s.sqrt().float().cpu() for s in head_sq_list],
        mlp_scores=[s.sqrt().float().cpu() for s in mlp_sq_list],
        calibration_tokens=total_tokens,
    )


def _select_top_sorted(scores: torch.Tensor, k: int) -> torch.Tensor:
    if k >= scores.numel():
        return torch.arange(scores.numel(), dtype=torch.long)
    top_idx = torch.topk(scores, k=k, largest=True, sorted=False).indices
    return torch.sort(top_idx).values.to(torch.long)


def _prune_kv_and_q_for_layer(
    layer,
    *,
    head_scores: torch.Tensor,
    hidden_idx: torch.Tensor,
    orig_q: int,
    orig_kv: int,
    head_dim: int,
    target_q: int,
    target_kv: int,
) -> dict[str, torch.Tensor]:
    """Prune Q/K/V/O projections for one layer with balanced K/V cosine-similarity clustering."""
    attn = layer.self_attn
    orig_group = orig_q // orig_kv

    # 1. Select surviving Q heads (top-target_q by calibration importance).
    surv_q = _select_top_sorted(head_scores, target_q).tolist()

    # 2. Build combined K+V direction vector per surviving Q head for similarity clustering.
    k_w = attn.k_proj.weight.detach().cpu()  # [orig_kv * head_dim, orig_H]
    v_w = attn.v_proj.weight.detach().cpu()  # [orig_kv * head_dim, orig_H]
    q_w = attn.q_proj.weight.detach().cpu()  # [orig_q * head_dim, orig_H]
    o_w = attn.o_proj.weight.detach().cpu()  # [orig_H, orig_q * head_dim]

    k_blocks = k_w.view(orig_kv, head_dim, -1)[:, :, hidden_idx]
    v_blocks = v_w.view(orig_kv, head_dim, -1)[:, :, hidden_idx]
    q_blocks = q_w.view(orig_q, head_dim, -1)[:, :, hidden_idx]
    o_blocks = o_w[hidden_idx, :].view(hidden_idx.numel(), orig_q, head_dim)

    head_vecs = []
    for q_idx in surv_q:
        kv_idx = q_idx // orig_group
        vec = torch.cat([k_blocks[kv_idx].float().reshape(-1), v_blocks[kv_idx].float().reshape(-1)])
        head_vecs.append(vec)
    head_mat = torch.stack(head_vecs, dim=0)

    clusters_local = cluster_heads_balanced(head_mat, target_kv)
    # Reorder surviving Q heads so each KV cluster occupies contiguous Q head positions.
    ordered_q: list[int] = []
    new_k_list: list[torch.Tensor] = []
    new_v_list: list[torch.Tensor] = []

    k_bias = attn.k_proj.bias.detach().cpu().view(orig_kv, head_dim) if attn.k_proj.bias is not None else None
    v_bias = attn.v_proj.bias.detach().cpu().view(orig_kv, head_dim) if attn.v_proj.bias is not None else None
    q_bias = attn.q_proj.bias.detach().cpu().view(orig_q, head_dim) if attn.q_proj.bias is not None else None
    o_bias = attn.o_proj.bias.detach().cpu()[hidden_idx] if attn.o_proj.bias is not None else None

    new_k_bias_list: list[torch.Tensor] = []
    new_v_bias_list: list[torch.Tensor] = []

    for cluster in clusters_local:
        cluster_q = [surv_q[local_i] for local_i in cluster]
        ordered_q.extend(cluster_q)
        cluster_kv = [q_i // orig_group for q_i in cluster_q]
        new_k_list.append(k_blocks[cluster_kv].float().mean(dim=0).to(k_w.dtype))
        new_v_list.append(v_blocks[cluster_kv].float().mean(dim=0).to(v_w.dtype))
        if k_bias is not None:
            new_k_bias_list.append(k_bias[cluster_kv].float().mean(dim=0).to(k_bias.dtype))
        if v_bias is not None:
            new_v_bias_list.append(v_bias[cluster_kv].float().mean(dim=0).to(v_bias.dtype))

    ordered_q_t = torch.tensor(ordered_q, dtype=torch.long)
    out: dict[str, torch.Tensor] = {
        "q_proj.weight": q_blocks[ordered_q_t].reshape(target_q * head_dim, hidden_idx.numel()).contiguous(),
        "k_proj.weight": torch.stack(new_k_list, dim=0)
        .reshape(target_kv * head_dim, hidden_idx.numel())
        .contiguous(),
        "v_proj.weight": torch.stack(new_v_list, dim=0)
        .reshape(target_kv * head_dim, hidden_idx.numel())
        .contiguous(),
        "o_proj.weight": o_blocks[:, ordered_q_t, :]
        .reshape(hidden_idx.numel(), target_q * head_dim)
        .contiguous(),
    }
    if q_bias is not None:
        out["q_proj.bias"] = q_bias[ordered_q_t].reshape(target_q * head_dim).contiguous()
    if k_bias is not None:
        out["k_proj.bias"] = torch.stack(new_k_bias_list, dim=0).reshape(target_kv * head_dim).contiguous()
    if v_bias is not None:
        out["v_proj.bias"] = torch.stack(new_v_bias_list, dim=0).reshape(target_kv * head_dim).contiguous()
    if o_bias is not None:
        out["o_proj.bias"] = o_bias.contiguous()
    return out


def prune_model_minitron(
    model: PreTrainedModel,
    *,
    target_hidden_size: int,
    target_intermediate_size: int,
    target_num_heads: int,
    target_num_kv_heads: int,
    keep_layers: Sequence[int] | None = None,
    tie_embeddings: bool = True,
    importance: CalibrationImportance | None = None,
    enforce_qk_k_alignment: bool = True,
) -> tuple[PreTrainedModel, dict]:
    """Return a newly instantiated, cleanly pruned ``PreTrainedModel`` and pruning metadata."""
    cfg = model.config
    head_dim = validate_pruning_geometry(
        cfg,
        target_hidden_size=target_hidden_size,
        target_intermediate_size=target_intermediate_size,
        target_num_heads=target_num_heads,
        target_num_kv_heads=target_num_kv_heads,
        keep_layers=keep_layers,
        enforce_qk_k_alignment=enforce_qk_k_alignment,
    )

    if importance is None:
        importance = collect_calibration_importance(model, None, [])

    orig_q = int(cfg.num_attention_heads)
    orig_kv = int(getattr(cfg, "num_key_value_heads", orig_q))
    selected_layers = (
        list(keep_layers) if keep_layers is not None else list(range(int(cfg.num_hidden_layers)))
    )

    hidden_idx = _select_top_sorted(importance.hidden_scores, target_hidden_size)
    param_dtype = next(model.parameters()).dtype

    # Build fresh config so rotary_emb, head_dim, and num_key_value_groups are 100% consistent.
    new_cfg = copy.deepcopy(cfg)
    new_cfg.hidden_size = int(target_hidden_size)
    new_cfg.intermediate_size = int(target_intermediate_size)
    new_cfg.num_attention_heads = int(target_num_heads)
    new_cfg.num_key_value_heads = int(target_num_kv_heads)
    new_cfg.head_dim = int(head_dim)
    new_cfg.num_hidden_layers = len(selected_layers)
    new_cfg.tie_word_embeddings = bool(tie_embeddings)

    new_model = AutoModelForCausalLM.from_config(new_cfg)
    new_model = new_model.to(dtype=param_dtype)

    new_sd: dict[str, torch.Tensor] = {}

    with torch.no_grad():
        old_emb = model.get_input_embeddings().weight.detach().cpu()[:, hidden_idx].clone()
        old_head = model.get_output_embeddings().weight.detach().cpu()[:, hidden_idx].clone()
        was_tied = bool(cfg.tie_word_embeddings) or (
            model.get_input_embeddings().weight.data_ptr()
            == model.get_output_embeddings().weight.data_ptr()
        )
        if tie_embeddings and not was_tied:
            blended = blend_untied_to_tied_embeddings(old_emb, old_head)
            old_emb = blended
            old_head = blended

        new_sd["model.embed_tokens.weight"] = old_emb.to(param_dtype).contiguous()
        new_sd["lm_head.weight"] = old_head.to(param_dtype).contiguous()
        if (
            model.get_output_embeddings().bias is not None
            and "lm_head.bias" in new_model.state_dict()
        ):
            new_sd["lm_head.bias"] = (
                model.get_output_embeddings().bias.detach().cpu().to(param_dtype).contiguous()
            )
        new_sd["model.norm.weight"] = (
            model.model.norm.weight.detach().cpu()[hidden_idx].to(param_dtype).contiguous()
        )

        for new_li, orig_li in enumerate(selected_layers):
            layer = model.model.layers[orig_li]
            prefix = f"model.layers.{new_li}"

            new_sd[f"{prefix}.input_layernorm.weight"] = (
                layer.input_layernorm.weight.detach().cpu()[hidden_idx].to(param_dtype).contiguous()
            )
            new_sd[f"{prefix}.post_attention_layernorm.weight"] = (
                layer.post_attention_layernorm.weight.detach()
                .cpu()[hidden_idx]
                .to(param_dtype)
                .contiguous()
            )

            attn_tensors = _prune_kv_and_q_for_layer(
                layer,
                head_scores=importance.head_scores[orig_li],
                hidden_idx=hidden_idx,
                orig_q=orig_q,
                orig_kv=orig_kv,
                head_dim=head_dim,
                target_q=target_num_heads,
                target_kv=target_num_kv_heads,
            )
            for k, v in attn_tensors.items():
                new_sd[f"{prefix}.self_attn.{k}"] = v.to(param_dtype)

            mlp_idx = _select_top_sorted(importance.mlp_scores[orig_li], target_intermediate_size)
            gate_w = layer.mlp.gate_proj.weight.detach().cpu()[mlp_idx][:, hidden_idx]
            up_w = layer.mlp.up_proj.weight.detach().cpu()[mlp_idx][:, hidden_idx]
            down_w = layer.mlp.down_proj.weight.detach().cpu()[hidden_idx][:, mlp_idx]
            new_sd[f"{prefix}.mlp.gate_proj.weight"] = gate_w.to(param_dtype).contiguous()
            new_sd[f"{prefix}.mlp.up_proj.weight"] = up_w.to(param_dtype).contiguous()
            new_sd[f"{prefix}.mlp.down_proj.weight"] = down_w.to(param_dtype).contiguous()

    # Preserve non-persistent rotary buffers if present in target state_dict.
    target_keys = set(new_model.state_dict().keys())
    for extra_key in target_keys - set(new_sd.keys()):
        new_sd[extra_key] = new_model.state_dict()[extra_key]

    new_model.load_state_dict(new_sd, strict=True)
    if tie_embeddings:
        new_model.tie_weights()
        if new_model.get_input_embeddings().weight is not new_model.get_output_embeddings().weight:
            raise RuntimeError("Failed to tie embed_tokens and lm_head weights after Minitron pruning.")

    # Verify forward pass geometry on a minimal dummy batch.
    with torch.inference_mode():
        dummy = torch.tensor([[0, 1]], dtype=torch.long)
        out = new_model(input_ids=dummy, use_cache=False)
        if out.logits.shape != (1, 2, int(new_cfg.vocab_size)):
            raise RuntimeError(f"Unexpected pruned logits shape: {tuple(out.logits.shape)}")

    total_params = sum(p.numel() for p in new_model.parameters())
    stats = {
        "orig_hidden_size": int(cfg.hidden_size),
        "orig_intermediate_size": int(cfg.intermediate_size),
        "orig_num_attention_heads": orig_q,
        "orig_num_key_value_heads": orig_kv,
        "orig_num_hidden_layers": int(cfg.num_hidden_layers),
        "hidden_size": int(new_cfg.hidden_size),
        "intermediate_size": int(new_cfg.intermediate_size),
        "num_attention_heads": int(new_cfg.num_attention_heads),
        "num_key_value_heads": int(new_cfg.num_key_value_heads),
        "head_dim": int(head_dim),
        "num_hidden_layers": int(new_cfg.num_hidden_layers),
        "vocab_size": int(new_cfg.vocab_size),
        "keep_layers": selected_layers,
        "tie_word_embeddings": bool(new_cfg.tie_word_embeddings),
        "calibration_tokens": int(importance.calibration_tokens),
        "total_params": int(total_params),
        "qk_k_aligned": (
            new_cfg.hidden_size % QK_K_ALIGNMENT == 0
            and new_cfg.intermediate_size % QK_K_ALIGNMENT == 0
            and new_cfg.vocab_size % QK_K_ALIGNMENT == 0
        ),
    }
    return new_model, stats


def _copy_tokenizer_and_sidecars(src_dir: Path, dst_dir: Path) -> None:
    """Copy tokenizer artifacts and ``kept_ids.json`` from a vocab-pruned source directory."""
    for name in (
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "kept_ids.json",
        "prune_stats.json",
    ):
        src_file = src_dir / name
        if src_file.is_file():
            shutil.copy2(src_file, dst_dir / name)


def _load_calib_texts(paths: Sequence[Path], max_samples: int) -> list[str]:
    texts: list[str] = []
    for p in paths:
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                if s.startswith("{") and p.suffix == ".jsonl":
                    obj = json.loads(s)
                    cand = ""
                    cands = obj.get("candidates")
                    if isinstance(cands, list) and cands:
                        lbl = int(obj.get("label", 0))
                        cand = str(cands[lbl] if 0 <= lbl < len(cands) else cands[0])
                    s = f"{obj.get('left', '')}{cand}{obj.get('right', '')}".strip()
                if s:
                    texts.append(s)
                if len(texts) >= max_samples:
                    return texts
    return texts


def prune_checkpoint_minitron(
    model_dir: str | Path,
    output_dir: str | Path,
    *,
    preset: str | None = None,
    target_hidden_size: int | None = None,
    target_intermediate_size: int | None = None,
    target_num_heads: int | None = None,
    target_num_kv_heads: int | None = None,
    keep_layers: Sequence[int] | None = None,
    tie_embeddings: bool | None = None,
    calib_files: Sequence[Path] = (),
    max_calib_samples: int = 1000,
    calib_max_seq_len: int = 192,
    calib_batch_size: int = 16,
    device_spec: str | None = None,
    enforce_qk_k_alignment: bool = True,
) -> dict:
    """Load an HF checkpoint, run Minitron calibration pruning, and save the compressed checkpoint."""
    src_path = Path(model_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if preset is not None:
        if preset not in MINITRON_PRESETS:
            raise ValueError(f"Unknown preset {preset!r}; choose from {sorted(MINITRON_PRESETS)}.")
        spec = MINITRON_PRESETS[preset]
        target_hidden_size = target_hidden_size or spec.target_hidden_size
        target_intermediate_size = target_intermediate_size or spec.target_intermediate_size
        target_num_heads = target_num_heads or spec.target_num_heads
        target_num_kv_heads = target_num_kv_heads or spec.target_num_kv_heads
        if keep_layers is None:
            keep_layers = spec.keep_layers
        if tie_embeddings is None:
            tie_embeddings = spec.tie_embeddings
    resolved_tie = True if tie_embeddings is None else bool(tie_embeddings)

    if None in (target_hidden_size, target_intermediate_size, target_num_heads, target_num_kv_heads):
        raise ValueError("Specify --preset or all target dimensions.")

    device = (
        torch.device(device_spec)
        if device_spec
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    LOGGER.info("Loading source model %s on %s (%s)...", src_path, device, dtype)
    tokenizer = AutoTokenizer.from_pretrained(str(src_path))
    model = AutoModelForCausalLM.from_pretrained(
        str(src_path), **from_pretrained_dtype_kwargs(dtype)
    ).to(device)
    model.eval()

    calib_texts = _load_calib_texts(calib_files, max_calib_samples)
    LOGGER.info("Collecting calibration importance on %d texts...", len(calib_texts))
    importance = collect_calibration_importance(
        model,
        tokenizer,
        calib_texts,
        device=device,
        max_seq_len=calib_max_seq_len,
        batch_size=calib_batch_size,
    )

    pruned_model, stats = prune_model_minitron(
        model,
        target_hidden_size=int(target_hidden_size),
        target_intermediate_size=int(target_intermediate_size),
        target_num_heads=int(target_num_heads),
        target_num_kv_heads=int(target_num_kv_heads),
        keep_layers=keep_layers,
        tie_embeddings=resolved_tie,
        importance=importance,
        enforce_qk_k_alignment=enforce_qk_k_alignment,
    )
    if preset is not None:
        stats["preset"] = preset
        stats["preset_spec"] = asdict(MINITRON_PRESETS[preset])

    pruned_model.save_pretrained(out_path)
    if src_path.is_dir():
        _copy_tokenizer_and_sidecars(src_path, out_path)
    else:
        tokenizer.save_pretrained(out_path)

    (out_path / "minitron_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    LOGGER.info(
        "Saved Minitron-pruned checkpoint to %s (%.2fM params, %dL, H=%d, Q=%d, KV=%d, inter=%d)",
        out_path,
        stats["total_params"] / 1e6,
        stats["num_hidden_layers"],
        stats["hidden_size"],
        stats["num_attention_heads"],
        stats["num_key_value_heads"],
        stats["intermediate_size"],
    )
    return stats


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="RoPE-safe QK_K-aligned Minitron pruning.")
    parser.add_argument("--model-dir", required=True, help="Vocab-pruned HF checkpoint directory.")
    parser.add_argument("--output-dir", required=True, help="Output directory for pruned model.")
    parser.add_argument("--preset", choices=sorted(MINITRON_PRESETS), default=None)
    parser.add_argument("--target-hidden-size", type=int, default=None)
    parser.add_argument("--target-intermediate-size", type=int, default=None)
    parser.add_argument("--target-num-heads", type=int, default=None)
    parser.add_argument("--target-num-kv-heads", type=int, default=None)
    parser.add_argument("--keep-layers", type=str, default=None)
    parser.add_argument("--no-tie-embeddings", action="store_true")
    parser.add_argument("--calib-files", type=Path, nargs="*", default=[])
    parser.add_argument("--max-calib-samples", type=int, default=1000)
    parser.add_argument("--calib-max-seq-len", type=int, default=192)
    parser.add_argument("--calib-batch-size", type=int, default=16)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    keep_layers = (
        [int(x.strip()) for x in args.keep_layers.split(",") if x.strip()]
        if args.keep_layers
        else None
    )
    stats = prune_checkpoint_minitron(
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        preset=args.preset,
        target_hidden_size=args.target_hidden_size,
        target_intermediate_size=args.target_intermediate_size,
        target_num_heads=args.target_num_heads,
        target_num_kv_heads=args.target_num_kv_heads,
        keep_layers=keep_layers,
        tie_embeddings=False if args.no_tie_embeddings else None,
        calib_files=args.calib_files,
        max_calib_samples=args.max_calib_samples,
        calib_max_seq_len=args.calib_max_seq_len,
        calib_batch_size=args.calib_batch_size,
        device_spec=args.device,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
