"""Strict-superset vocabulary expansion with Ridge-aligned embedding grafting for Nazuna v2.

Expands a compact trained checkpoint (e.g. ``v6_xsmall``, 16k tied vocab) to a larger
kanji-complete vocabulary (e.g. 18k) by:
1. Preserving 100% of existing student tokens and copying their exact trained weights.
2. Adding all missing JIS X 0208 Level 1 bare single kanji and Japanese punctuation.
3. Filling remaining budget with top corpus-frequency missing JIS Level 2 bare single
   kanji (up to ``max_jis2_kanji``) and top-frequency Japanese tokens from the full
   base SentencePiece Unigram vocabulary.
4. Initializing newly grafted token embeddings via regularized Ridge projection from
   donor ``[embed_tokens, lm_head]`` into the student embedding space (preferring a
   trained wider donor such as ``v6_small`` when available, falling back to the base
   ``llm-jp-3-150m`` donor).
5. Updating ``tokenizer.json``, ``tokenizer_config.json``, and synthesizing a matching
   SentencePiece ``tokenizer.model`` protobuf for exact ``llama.cpp`` GGUF parity.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from python.export.prune_vocab import (
    _PROTECTED_SINGLE_CHAR_RE,
    build_sentencepiece_model_proto,
    count_corpus_tokens,
    is_jis1_kanji,
    is_jis2_kanji,
)

LOGGER = logging.getLogger(__name__)

_JAPANESE_TOKEN_RE = re.compile(r"[\u3000-\u30FF\u3400-\u4DBF\u4E00-\u9FFF々ヶヵ]")


def fit_ridge_projection(
    src_features: torch.Tensor,
    dst_targets: torch.Tensor,
    *,
    ridge_lambda: float = 1.0,
    seed: int = 42,
) -> tuple[torch.Tensor, float, float]:
    """Fit a linear Ridge map ``src_features @ W ~= dst_targets`` in float64.

    Returns ``(W_float32, val_cosine_mean, pred_to_target_norm_ratio)``.
    """
    n, d_in = src_features.shape
    if n < 8:
        raise ValueError(f"Need at least 8 shared tokens for Ridge alignment, got {n}.")
    X = src_features.to(torch.float64)
    Y = dst_targets.to(torch.float64)

    # Hold out 10% (capped at 2000) to report held-out alignment quality.
    val_n = min(2000, max(1, n // 10))
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    va_idx, tr_idx = perm[:val_n], perm[val_n:]

    def _solve(X_fit: torch.Tensor, Y_fit: torch.Tensor) -> torch.Tensor:
        xtx = X_fit.T @ X_fit
        xtx.diagonal().add_(ridge_lambda)
        return torch.linalg.solve(xtx, X_fit.T @ Y_fit)

    W_val = _solve(X[tr_idx], Y[tr_idx])
    pred_va = X[va_idx] @ W_val
    val_cos = float(torch.nn.functional.cosine_similarity(pred_va, Y[va_idx], dim=1).mean().item())
    norm_ratio = float(
        (pred_va.norm(dim=1).median() / Y[va_idx].norm(dim=1).median().clamp_min(1e-8)).item()
    )

    # Refit on 100% of shared tokens for final grafting.
    W_full = _solve(X, Y).to(torch.float32)
    return W_full, val_cos, norm_ratio


def _load_tokenizer_json(
    model_id_or_dir: str, staging_dir: Path, *, local_files_only: bool = False
) -> tuple[Any, dict[str, Any]]:
    tok = AutoTokenizer.from_pretrained(model_id_or_dir, local_files_only=local_files_only)
    staging_dir.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(staging_dir)
    tj = json.loads((staging_dir / "tokenizer.json").read_text(encoding="utf-8"))
    if tj.get("model", {}).get("type") != "Unigram":
        raise ValueError(f"Expected Unigram tokenizer for {model_id_or_dir}")
    return tok, tj


def select_expanded_base_ids(
    base_vocab: list[list],
    existing_pieces: set[str],
    token_counts: Counter[int],
    *,
    target_vocab_size: int,
    max_jis2_kanji: int = 800,
) -> tuple[list[int], dict[str, int]]:
    """Select ``target_vocab_size`` IDs in ``base_vocab`` forming a strict superset of ``existing_pieces``."""
    base_piece_to_id = {str(piece): idx for idx, (piece, _score) in enumerate(base_vocab)}
    missing_from_base = [p for p in existing_pieces if p not in base_piece_to_id]
    if missing_from_base:
        raise ValueError(
            f"{len(missing_from_base)} existing pieces are absent from base_vocab: {missing_from_base[:5]}"
        )

    kept_set: set[int] = {base_piece_to_id[p] for p in existing_pieces}
    if len(kept_set) > target_vocab_size:
        raise ValueError(
            f"Existing vocab size ({len(kept_set)}) exceeds target_vocab_size ({target_vocab_size})."
        )

    added_jis1 = 0
    added_punct = 0
    for idx, (piece, _score) in enumerate(base_vocab):
        if idx in kept_set:
            continue
        if is_jis1_kanji(piece):
            kept_set.add(idx)
            added_jis1 += 1
        elif _PROTECTED_SINGLE_CHAR_RE.match(piece):
            kept_set.add(idx)
            added_punct += 1

    if len(kept_set) > target_vocab_size:
        raise ValueError(
            f"Mandatory kept tokens ({len(kept_set)}) exceed target_vocab_size ({target_vocab_size})."
        )

    # Add top corpus-frequency missing bare JIS Level 2 kanji.
    jis2_candidates = [
        idx
        for idx, (piece, _score) in enumerate(base_vocab)
        if idx not in kept_set and is_jis2_kanji(piece)
    ]
    jis2_candidates.sort(
        key=lambda idx: (token_counts.get(idx, 0), float(base_vocab[idx][1])),
        reverse=True,
    )
    jis2_budget = min(max_jis2_kanji, target_vocab_size - len(kept_set))
    chosen_jis2 = jis2_candidates[:jis2_budget]
    kept_set.update(chosen_jis2)

    # Fill any remaining slots with highest-frequency missing Japanese tokens first, then general tokens.
    remaining_budget = target_vocab_size - len(kept_set)
    added_other_ja = 0
    if remaining_budget > 0:
        ja_candidates = [
            idx
            for idx, (piece, _score) in enumerate(base_vocab)
            if idx not in kept_set and _JAPANESE_TOKEN_RE.search(str(piece))
        ]
        ja_candidates.sort(
            key=lambda idx: (token_counts.get(idx, 0), float(base_vocab[idx][1])),
            reverse=True,
        )
        chosen_ja = ja_candidates[:remaining_budget]
        kept_set.update(chosen_ja)
        added_other_ja = len(chosen_ja)
        remaining_budget = target_vocab_size - len(kept_set)

    if remaining_budget > 0:
        fallback = [idx for idx in range(len(base_vocab)) if idx not in kept_set]
        fallback.sort(
            key=lambda idx: (token_counts.get(idx, 0), float(base_vocab[idx][1])),
            reverse=True,
        )
        kept_set.update(fallback[:remaining_budget])

    counts_summary = {
        "existing_kept": len(existing_pieces),
        "added_jis1_kanji": added_jis1,
        "added_protected_punct": added_punct,
        "added_jis2_kanji": len(chosen_jis2),
        "added_other_ja_tokens": added_other_ja,
        "total_vocab_size": len(kept_set),
    }
    return sorted(kept_set), counts_summary


def expand_model_vocab(
    student_model_dir: Path,
    base_donor_id: str,
    corpus_paths: list[Path],
    output_dir: Path,
    *,
    primary_donor_dir: Path | None = None,
    target_vocab_size: int = 18_000,
    max_jis2_kanji: int = 800,
    max_lines_per_file: int = 300_000,
    ridge_lambda: float = 1.0,
    match_norm: bool = True,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Build an expanded-vocabulary HF checkpoint warm-started from ``student_model_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    staging_base = output_dir / "_base_tok_tmp"

    LOGGER.info("Loading base tokenizer (%s) and student tokenizer (%s)...", base_donor_id, student_model_dir)
    base_tok, base_tj = _load_tokenizer_json(base_donor_id, staging_base, local_files_only=local_files_only)
    student_tj = json.loads((student_model_dir / "tokenizer.json").read_text(encoding="utf-8"))

    base_vocab: list[list] = base_tj["model"]["vocab"]
    student_vocab: list[list] = student_tj["model"]["vocab"]
    student_piece_to_id = {str(p): i for i, (p, _s) in enumerate(student_vocab)}

    token_counts, total_tokens = count_corpus_tokens(
        base_tok,
        corpus_paths,
        max_lines_per_file=max_lines_per_file,
    )

    kept_base_ids, selection_counts = select_expanded_base_ids(
        base_vocab,
        existing_pieces=set(student_piece_to_id.keys()),
        token_counts=token_counts,
        target_vocab_size=target_vocab_size,
        max_jis2_kanji=max_jis2_kanji,
    )
    base_to_new = {base_id: new_id for new_id, base_id in enumerate(kept_base_ids)}
    new_vocab = [(str(base_vocab[i][0]), float(base_vocab[i][1])) for i in kept_base_ids]

    # Remap tokenizer.json, tokenizer_config.json, and synthesize SentencePiece tokenizer.model.
    added_tokens: list[dict] = base_tj.get("added_tokens", [])
    special_ids = {int(t["id"]) for t in added_tokens if t.get("special")}
    unk_id = int(base_tj["model"].get("unk_id", 0))
    special_ids.add(unk_id)

    base_tj["model"]["vocab"] = [[p, s] for p, s in new_vocab]
    base_tj["model"]["unk_id"] = base_to_new[unk_id]
    new_added_tokens = []
    for tok in added_tokens:
        old_id = int(tok["id"])
        if old_id in base_to_new:
            tok_copy = dict(tok)
            tok_copy["id"] = base_to_new[old_id]
            new_added_tokens.append(tok_copy)
    base_tj["added_tokens"] = new_added_tokens

    pp = base_tj.get("post_processor")
    if isinstance(pp, dict) and isinstance(pp.get("special_tokens"), dict):
        for entry in pp["special_tokens"].values():
            if isinstance(entry, dict) and "ids" in entry:
                entry["ids"] = [base_to_new[int(i)] for i in entry["ids"]]

    # Copy tokenizer files from staging_base to output_dir and update JSONs.
    for fname in ("tokenizer_config.json", "special_tokens_map.json"):
        src_f = staging_base / fname
        if src_f.is_file():
            (output_dir / fname).write_bytes(src_f.read_bytes())

    (output_dir / "tokenizer.json").write_text(
        json.dumps(base_tj, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    tc_path = output_dir / "tokenizer_config.json"
    if tc_path.is_file():
        tc = json.loads(tc_path.read_text(encoding="utf-8"))
        if isinstance(tc.get("added_tokens_decoder"), dict):
            tc["added_tokens_decoder"] = {
                str(base_to_new[int(k)]): v
                for k, v in tc["added_tokens_decoder"].items()
                if int(k) in base_to_new
            }
        tc.pop("is_local", None)
        tc.pop("local_files_only", None)
        tc_path.write_text(json.dumps(tc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    bos_id = base_to_new[int(base_tok.bos_token_id)]
    eos_id = base_to_new[int(base_tok.eos_token_id)]
    pad_id = base_to_new[int(base_tok.pad_token_id)] if base_tok.pad_token_id is not None else -1
    new_special_ids = {base_to_new[i] for i in special_ids}

    mp = build_sentencepiece_model_proto(
        new_vocab,
        unk_id=base_to_new[unk_id],
        bos_id=bos_id,
        eos_id=eos_id,
        pad_id=pad_id,
        special_ids=new_special_ids,
        byte_fallback=bool(base_tj["model"].get("byte_fallback", True)),
        add_dummy_prefix=True,
    )
    (output_dir / "tokenizer.model").write_bytes(mp.SerializeToString())

    # Clean up staging dir.
    for child in staging_base.iterdir():
        child.unlink()
    staging_base.rmdir()

    # Load student and donors on CPU for exact Ridge grafting.
    LOGGER.info("Loading student model %s...", student_model_dir)
    student = AutoModelForCausalLM.from_pretrained(str(student_model_dir), local_files_only=True, dtype=torch.bfloat16)
    tied = bool(student.config.tie_word_embeddings)
    student_E = student.get_input_embeddings().weight.data.float().clone()
    student_H = student.get_output_embeddings().weight.data.float().clone()
    hidden_size = student_E.shape[1]

    # Target reference norm for newly grafted kanji/Japanese rows.
    existing_kanji_ids = [
        idx for idx, (piece, _s) in enumerate(student_vocab) if is_jis1_kanji(piece) or is_jis2_kanji(piece)
    ]
    kanji_ref_norm = float(
        student_E[torch.tensor(existing_kanji_ids, dtype=torch.long)].norm(dim=1).median().item()
        if existing_kanji_ids
        else student_E.norm(dim=1).median().item()
    )

    def _fit_donor(donor_id_or_dir: str) -> tuple[dict[str, int], torch.Tensor, torch.Tensor, torch.Tensor | None, float]:
        LOGGER.info("Loading donor model %s for Ridge alignment...", donor_id_or_dir)
        d_model = AutoModelForCausalLM.from_pretrained(donor_id_or_dir, local_files_only=local_files_only, dtype=torch.float32)
        d_tok = AutoTokenizer.from_pretrained(donor_id_or_dir, local_files_only=local_files_only)
        d_vocab = d_tok.get_vocab()
        d_E = d_model.get_input_embeddings().weight.data
        d_H = d_model.get_output_embeddings().weight.data
        d_feat = torch.cat([d_E, d_H], dim=1)

        shared_pairs = [(d_vocab[p], s_id) for p, s_id in student_piece_to_id.items() if p in d_vocab]
        src_idx = torch.tensor([a for a, _ in shared_pairs], dtype=torch.long)
        dst_idx = torch.tensor([b for _, b in shared_pairs], dtype=torch.long)

        W_E, val_cos_E, ratio_E = fit_ridge_projection(
            d_feat[src_idx], student_E[dst_idx], ridge_lambda=ridge_lambda
        )
        W_H: torch.Tensor | None = None
        if not tied:
            W_H, _val_cos_H, _ratio_H = fit_ridge_projection(
                d_feat[src_idx], student_H[dst_idx], ridge_lambda=ridge_lambda
            )
        LOGGER.info(
            "Donor %s alignment: shared=%d, val_cos=%.4f, pred/target norm ratio=%.4f",
            donor_id_or_dir,
            len(shared_pairs),
            val_cos_E,
            ratio_E,
        )
        del d_model
        return d_vocab, d_feat, W_E, W_H, val_cos_E

    primary_bundle = _fit_donor(str(primary_donor_dir)) if primary_donor_dir is not None else None
    base_bundle = _fit_donor(base_donor_id)

    new_E = torch.empty((len(new_vocab), hidden_size), dtype=torch.float32)
    new_H = torch.empty((len(new_vocab), hidden_size), dtype=torch.float32) if not tied else None

    grafted_new_ids: list[int] = []
    grafted_from_primary = 0
    grafted_from_base = 0

    for new_id, (piece, _score) in enumerate(new_vocab):
        if piece in student_piece_to_id:
            s_id = student_piece_to_id[piece]
            new_E[new_id].copy_(student_E[s_id])
            if new_H is not None:
                new_H[new_id].copy_(student_H[s_id])
            continue

        grafted_new_ids.append(new_id)
        if primary_bundle is not None and piece in primary_bundle[0]:
            d_vocab, d_feat, W_E, W_H, _ = primary_bundle
            feat = d_feat[d_vocab[piece]]
            vec_E = feat @ W_E
            vec_H = (feat @ W_H) if (W_H is not None) else None
            grafted_from_primary += 1
        else:
            d_vocab, d_feat, W_E, W_H, _ = base_bundle
            feat = d_feat[d_vocab[piece]]
            vec_E = feat @ W_E
            vec_H = (feat @ W_H) if (W_H is not None) else None
            grafted_from_base += 1

        if match_norm:
            cur_norm = float(vec_E.norm().item())
            if cur_norm > 1e-8:
                vec_E = vec_E * (kanji_ref_norm / cur_norm)
        new_E[new_id].copy_(vec_E)
        if new_H is not None and vec_H is not None:
            new_H[new_id].copy_(vec_H)

    if not torch.isfinite(new_E).all():
        raise RuntimeError("Non-finite values detected in expanded embedding matrix.")

    orig_dtype = student.get_input_embeddings().weight.dtype
    with torch.no_grad():
        emb_layer = torch.nn.Embedding(len(new_vocab), hidden_size, dtype=orig_dtype)
        emb_layer.weight.data.copy_(new_E.to(orig_dtype))
        student.set_input_embeddings(emb_layer)

        old_head = student.get_output_embeddings()
        head_layer = torch.nn.Linear(
            hidden_size,
            len(new_vocab),
            bias=old_head.bias is not None,
            dtype=orig_dtype,
        )
        if tied:
            student.set_output_embeddings(head_layer)
            student.config.tie_word_embeddings = True
            student.tie_weights()
            if student.get_input_embeddings().weight is not student.get_output_embeddings().weight:
                raise RuntimeError("Failed to preserve tied input/output embeddings after expansion.")
        else:
            assert new_H is not None
            head_layer.weight.data.copy_(new_H.to(orig_dtype))
            student.set_output_embeddings(head_layer)

    student.config.vocab_size = len(new_vocab)
    student.config.bos_token_id = bos_id
    student.config.eos_token_id = eos_id
    if pad_id >= 0:
        student.config.pad_token_id = pad_id

    student.save_pretrained(output_dir)

    stats: dict[str, Any] = {
        "student_model": str(student_model_dir),
        "primary_donor": str(primary_donor_dir) if primary_donor_dir else None,
        "base_donor": base_donor_id,
        "selection": selection_counts,
        "grafted_count": len(grafted_new_ids),
        "grafted_from_primary": grafted_from_primary,
        "grafted_from_base": grafted_from_base,
        "primary_val_cosine": primary_bundle[4] if primary_bundle is not None else None,
        "base_val_cosine": base_bundle[4],
        "kanji_ref_norm": kanji_ref_norm,
        "match_norm": match_norm,
        "tie_word_embeddings": tied,
        "total_params": sum(p.numel() for p in student.parameters()),
        "corpus_tokens_counted": total_tokens,
    }
    (output_dir / "graft_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "grafted_token_ids.json").write_text(
        json.dumps(grafted_new_ids), encoding="utf-8"
    )
    return stats


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student-model", type=Path, required=True)
    parser.add_argument("--primary-donor", type=Path, default=None)
    parser.add_argument("--base-donor", default="llm-jp/llm-jp-3-150m")
    parser.add_argument("--corpus", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-vocab-size", type=int, default=18_000)
    parser.add_argument("--max-jis2-kanji", type=int, default=800)
    parser.add_argument("--max-lines-per-file", type=int, default=300_000)
    parser.add_argument("--ridge-lambda", type=float, default=1.0)
    parser.add_argument("--no-match-norm", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    stats = expand_model_vocab(
        student_model_dir=args.student_model,
        base_donor_id=args.base_donor,
        corpus_paths=args.corpus,
        output_dir=args.output_dir,
        primary_donor_dir=args.primary_donor,
        target_vocab_size=args.target_vocab_size,
        max_jis2_kanji=args.max_jis2_kanji,
        max_lines_per_file=args.max_lines_per_file,
        ridge_lambda=args.ridge_lambda,
        match_norm=not args.no_match_norm,
        local_files_only=args.local_files_only,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
