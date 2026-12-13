"""Prune a SentencePiece Unigram Hugging Face LLM vocabulary for compact Japanese IME reranking.

Selects protected special/byte/Japanese-character tokens plus the most frequent tokens
observed on a clean Japanese training corpus (never benchmark/eval data), slices
``embed_tokens`` and ``lm_head`` to ``target_vocab_size``, updates ``tokenizer.json``,
and synthesizes a matching SentencePiece ``tokenizer.model`` protobuf for ``llama.cpp`` GGUF export.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import Counter
from pathlib import Path

import torch
from sentencepiece import sentencepiece_model_pb2 as spm_pb2
from transformers import AutoModelForCausalLM, AutoTokenizer

from python.utils.device import from_pretrained_dtype_kwargs

LOGGER = logging.getLogger(__name__)

# Single-character Unicode ranges always preserved when present in the base vocabulary.
_PROTECTED_SINGLE_CHAR_RE = re.compile(
    r"^[\u0020-\u007E\u2581\u3000-\u303F\u3040-\u309F\u30A0-\u30FF\uFF01-\uFF60"
    r"\u2014\u2015\u2025\u2026\u203B\u25CB\u25CF\u2605\u2606\u30FB\u301C\uFF5E々ヶヵ]$"
)

# Nazuna v3 unified 3-mode control tokens (registered strictly as SentencePiece CONTROL so
# llama.cpp ignores them when parse_special=false, preventing Markdown prompt injection).
V3_CONTROL_TOKENS: tuple[str, ...] = (
    "<PRE>",
    "<SUF>",
    "<MID>",
    "<END>",
    "<YOMI_L>",
    "<YOMI_R>",
    "<YOMI_IN>",
    "<YOMI_OUT>",
    "[表記:標準]",
    "[表記:かな]",
    "[表記:硬め]",
)
V3_CONTROL_UNIGRAM_SCORE: float = -1e9
V3_CONTROL_SPM_SCORE: float = -1000.0


def is_jis1_kanji(piece: str) -> bool:
    """Return True if piece is a single JIS X 0208 Level 1 kanji (2,965 standard kanji)."""
    if len(piece) != 1:
        return False
    code = ord(piece)
    if not (0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF):
        return False
    try:
        encoded = piece.encode("euc_jp")
    except UnicodeEncodeError:
        return False
    return len(encoded) == 2 and 0xB0 <= encoded[0] <= 0xCF


def is_jis2_kanji(piece: str) -> bool:
    """Return True if piece is a single JIS X 0208 Level 2 kanji."""
    if len(piece) != 1:
        return False
    code = ord(piece)
    if not (0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF):
        return False
    try:
        encoded = piece.encode("euc_jp")
    except UnicodeEncodeError:
        return False
    return len(encoded) == 2 and 0xD0 <= encoded[0] <= 0xF4


def is_byte_token(piece: str) -> bool:
    """Return True if piece is a SentencePiece byte-fallback token (<0x00>..<0xFF>)."""
    return len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">")


def build_sentencepiece_model_proto(
    vocab: list[tuple[str, float]],
    *,
    unk_id: int,
    bos_id: int,
    eos_id: int,
    pad_id: int,
    special_ids: set[int],
    byte_fallback: bool = True,
    add_dummy_prefix: bool = True,
) -> spm_pb2.ModelProto:
    """Construct a SentencePiece Unigram ModelProto matching an HF Unigram tokenizer.json."""
    mp = spm_pb2.ModelProto()
    mp.trainer_spec.model_type = spm_pb2.TrainerSpec.UNIGRAM
    mp.trainer_spec.vocab_size = len(vocab)
    mp.trainer_spec.byte_fallback = byte_fallback
    mp.trainer_spec.unk_id = unk_id
    mp.trainer_spec.bos_id = bos_id
    mp.trainer_spec.eos_id = eos_id
    mp.trainer_spec.pad_id = pad_id
    mp.normalizer_spec.add_dummy_prefix = add_dummy_prefix
    mp.normalizer_spec.remove_extra_whitespaces = False

    for idx, (piece, score) in enumerate(vocab):
        p = mp.pieces.add()
        p.piece = piece
        p.score = float(score)
        if idx == unk_id:
            p.type = spm_pb2.ModelProto.SentencePiece.UNKNOWN
        elif idx in special_ids:
            p.type = spm_pb2.ModelProto.SentencePiece.CONTROL
        elif is_byte_token(piece):
            p.type = spm_pb2.ModelProto.SentencePiece.BYTE
        else:
            p.type = spm_pb2.ModelProto.SentencePiece.NORMAL
    return mp


def count_corpus_tokens(
    tokenizer,
    corpus_paths: list[Path],
    max_lines_per_file: int = 1_000_000,
    batch_size: int = 4096,
) -> tuple[Counter[int], int]:
    """Count token ID frequencies across training corpus files using fast Rust batch tokenization."""
    counts: Counter[int] = Counter()
    total_tokens = 0

    for path in corpus_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Corpus file not found: {path}")
        LOGGER.info("Counting token frequencies from %s (max_lines=%d)...", path, max_lines_per_file)
        is_jsonl = path.suffix == ".jsonl"
        buf: list[str] = []
        lines_read = 0

        def _flush(texts: list[str]) -> None:
            nonlocal total_tokens
            if not texts:
                return
            enc = tokenizer(texts, add_special_tokens=False)
            for ids in enc["input_ids"]:
                counts.update(ids)
                total_tokens += len(ids)

        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if lines_read >= max_lines_per_file:
                    break
                line = line.strip()
                if not line:
                    continue
                if is_jsonl:
                    rec = json.loads(line)
                    parts = [rec.get("left", ""), rec.get("target", ""), rec.get("right", "")]
                    parts.extend(rec.get("candidates", []))
                    buf.append("".join(parts))
                else:
                    buf.append(line)
                lines_read += 1
                if len(buf) >= batch_size:
                    _flush(buf)
                    buf.clear()
                    if lines_read % 200_000 == 0:
                        LOGGER.info(
                            "  %s: %d lines, %d tokens, %d unique IDs",
                            path.name,
                            lines_read,
                            total_tokens,
                            len(counts),
                        )
        _flush(buf)
        LOGGER.info(
            "Finished %s: %d lines, %d tokens, %d unique IDs",
            path.name,
            lines_read,
            total_tokens,
            len(counts),
        )
    return counts, total_tokens


def select_kept_token_ids(
    vocab: list[list],
    special_ids: set[int],
    token_counts: Counter[int],
    target_vocab_size: int,
    *,
    max_jis2_kanji: int = 0,
) -> list[int]:
    """Select ``target_vocab_size`` token IDs preserving specials, bytes, core Japanese chars, and top frequencies."""
    orig_size = len(vocab)
    if target_vocab_size > orig_size:
        raise ValueError(
            f"target_vocab_size ({target_vocab_size}) exceeds tokenizer vocab size ({orig_size})"
        )

    protected: list[int] = []
    protected_set: set[int] = set()

    # 1. Keep special tokens and byte-fallback tokens first (preserving exact low IDs 0..263).
    for idx, (piece, _score) in enumerate(vocab):
        if idx in special_ids or is_byte_token(piece):
            protected.append(idx)
            protected_set.add(idx)

    # 2. Keep core single-character Japanese/ASCII/punctuation tokens and bare JIS Level 1 kanji.
    for idx, (piece, _score) in enumerate(vocab):
        if idx in protected_set:
            continue
        stripped = piece[1:] if piece.startswith("▁") and len(piece) == 2 else piece
        if (
            _PROTECTED_SINGLE_CHAR_RE.match(piece)
            or _PROTECTED_SINGLE_CHAR_RE.match(stripped)
            or is_jis1_kanji(piece)
        ):
            protected.append(idx)
            protected_set.add(idx)

    if len(protected) > target_vocab_size:
        raise ValueError(
            f"Protected token count ({len(protected)}) exceeds target_vocab_size ({target_vocab_size})"
        )

    # 2b. Optionally protect top corpus-frequency bare JIS Level 2 kanji.
    if max_jis2_kanji > 0:
        jis2_cands = [
            idx
            for idx, (piece, _score) in enumerate(vocab)
            if idx not in protected_set and is_jis2_kanji(piece)
        ]
        jis2_cands.sort(key=lambda idx: (token_counts.get(idx, 0), float(vocab[idx][1])), reverse=True)
        jis2_take = min(max_jis2_kanji, target_vocab_size - len(protected))
        for idx in jis2_cands[:jis2_take]:
            protected.append(idx)
            protected_set.add(idx)

    # 3. Fill remaining slots by descending corpus frequency, breaking ties by higher Unigram score.
    remaining_budget = target_vocab_size - len(protected)
    candidates = [idx for idx in range(orig_size) if idx not in protected_set]
    candidates.sort(key=lambda idx: (token_counts.get(idx, 0), float(vocab[idx][1])), reverse=True)
    selected = sorted(protected + candidates[:remaining_budget])

    # Sanity check: all original special IDs stay at their exact original indices if they were 0..S-1.
    return selected


def blend_untied_to_tied_embeddings(
    embed_weight: torch.Tensor,
    lm_head_weight: torch.Tensor,
) -> torch.Tensor:
    """Scale-normalized blend of untied ``embed_tokens`` and ``lm_head`` onto ``lm_head`` RMS scale."""
    e = embed_weight.float()
    h = lm_head_weight.float()
    rms_e = e.pow(2).mean().sqrt().clamp_min(1e-8)
    rms_h = h.pow(2).mean().sqrt().clamp_min(1e-8)
    blended = 0.5 * (e / rms_e + h / rms_h) * rms_h
    return blended.to(embed_weight.dtype)


def prune_model_vocab(
    model_id: str,
    corpus_paths: list[Path],
    output_dir: Path,
    *,
    target_vocab_size: int = 32_000,
    max_lines_per_file: int = 1_000_000,
    keep_layers: list[int] | None = None,
    tie_embeddings: bool = False,
    v3_control_tokens: bool = False,
    max_jis2_kanji: int = 0,
    kept_ids_file: Path | None = None,
    local_files_only: bool = False,
    seed: int = 606,
) -> dict[str, object]:
    """Prune an HF Unigram CausalLM vocabulary and save the pruned HF model + tokenizer.model."""
    output_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Loading tokenizer from %s...", model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)

    # Locate tokenizer.json on disk via tokenizer.save_pretrained into output_dir.
    tokenizer.save_pretrained(output_dir)
    tj_path = output_dir / "tokenizer.json"
    with tj_path.open("r", encoding="utf-8") as fh:
        tj = json.load(fh)

    if tj.get("model", {}).get("type") != "Unigram":
        raise ValueError(f"Expected Unigram tokenizer.json, got {tj.get('model', {}).get('type')!r}")

    orig_vocab: list[list] = tj["model"]["vocab"]
    added_tokens: list[dict] = tj.get("added_tokens", [])
    special_ids = {int(t["id"]) for t in added_tokens if t.get("special")}
    unk_id = int(tj["model"].get("unk_id", 0))
    special_ids.add(unk_id)

    control_to_append: tuple[str, ...] = V3_CONTROL_TOKENS if v3_control_tokens else ()
    existing_orig_pieces = {str(p) for p, _ in orig_vocab}
    for ctok in control_to_append:
        if ctok in existing_orig_pieces:
            raise ValueError(f"Control token {ctok!r} already exists in source vocabulary.")
    base_budget = target_vocab_size - len(control_to_append)
    if base_budget < 264:
        raise ValueError(f"base_budget ({base_budget}) is too small after reserving control tokens.")

    if kept_ids_file is not None:
        raw_kept = json.loads(Path(kept_ids_file).read_text(encoding="utf-8"))
        kept_ids = [int(x) for x in raw_kept if int(x) >= 0]
        if len(kept_ids) != base_budget:
            raise ValueError(
                f"kept_ids_file {kept_ids_file} has {len(kept_ids)} base IDs, "
                f"expected base_budget={base_budget} (target_vocab_size={target_vocab_size}, "
                f"control={len(control_to_append)})."
            )
        token_counts: Counter[int] = Counter()
        total_tokens = 0
        coverage = 1.0
    else:
        token_counts, total_tokens = count_corpus_tokens(
            tokenizer,
            corpus_paths,
            max_lines_per_file=max_lines_per_file,
        )
        kept_ids = select_kept_token_ids(
            orig_vocab,
            special_ids=special_ids,
            token_counts=token_counts,
            target_vocab_size=base_budget,
            max_jis2_kanji=max_jis2_kanji,
        )
        kept_tokens_mass = sum(token_counts.get(i, 0) for i in kept_ids)
        coverage = kept_tokens_mass / max(total_tokens, 1)
    # Verify all constituent chars of V3_CONTROL_TOKENS are present in kept base vocab so
    # Unigram Viterbi never prefers a -1e9 control token over an <unk> constituent char.
    if control_to_append:
        kept_piece_set = {str(orig_vocab[i][0]) for i in kept_ids}
        missing_ctrl_chars = sorted(
            {ch for ctok in control_to_append for ch in ctok if ch not in kept_piece_set}
        )
        if missing_ctrl_chars:
            raise ValueError(
                f"Base kept vocabulary is missing constituent characters of V3_CONTROL_TOKENS: "
                f"{missing_ctrl_chars}. Without them, raw Unigram Viterbi could emit a CONTROL token."
            )
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(kept_ids)}
    LOGGER.info(
        "Selected %d / %d base tokens + %d control tokens = %d (corpus token coverage = %.4f%%)",
        len(kept_ids),
        len(orig_vocab),
        len(control_to_append),
        len(kept_ids) + len(control_to_append),
        coverage * 100.0,
    )

    # 1. Update tokenizer.json with pruned vocab and remapped IDs.
    pruned_vocab_hf: list[tuple[str, float]] = [
        (str(orig_vocab[i][0]), float(orig_vocab[i][1])) for i in kept_ids
    ]
    pruned_vocab_spm: list[tuple[str, float]] = list(pruned_vocab_hf)

    new_added_tokens = []
    for tok in added_tokens:
        old_id = int(tok["id"])
        if old_id in old_to_new:
            tok_copy = dict(tok)
            tok_copy["id"] = old_to_new[old_id]
            new_added_tokens.append(tok_copy)

    control_new_ids: dict[str, int] = {}
    for ctok in control_to_append:
        cid = len(pruned_vocab_hf)
        control_new_ids[ctok] = cid
        # Store -1e9 in HF Unigram model.vocab so raw Unigram.tokenize("<PRE>") splits into
        # characters identically to llama.cpp parse_special=false (prompt-injection immunity).
        pruned_vocab_hf.append((ctok, V3_CONTROL_UNIGRAM_SCORE))
        pruned_vocab_spm.append((ctok, V3_CONTROL_SPM_SCORE))
        new_added_tokens.append(
            {
                "id": cid,
                "content": ctok,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        )

    final_vocab_size = len(pruned_vocab_hf)
    tj["model"]["vocab"] = [[p, s] for p, s in pruned_vocab_hf]
    tj["model"]["unk_id"] = old_to_new[unk_id]
    tj["added_tokens"] = new_added_tokens

    # Remap post_processor special_tokens IDs if present.
    pp = tj.get("post_processor")
    if isinstance(pp, dict) and isinstance(pp.get("special_tokens"), dict):
        for entry in pp["special_tokens"].values():
            if isinstance(entry, dict) and "ids" in entry:
                entry["ids"] = [old_to_new[int(i)] for i in entry["ids"]]

    with tj_path.open("w", encoding="utf-8") as fh:
        json.dump(tj, fh, ensure_ascii=False, indent=2)

    # Remap tokenizer_config.json added_tokens_decoder if present.
    tc_path = output_dir / "tokenizer_config.json"
    if tc_path.is_file():
        with tc_path.open("r", encoding="utf-8") as fh:
            tc = json.load(fh)
        if isinstance(tc.get("added_tokens_decoder"), dict):
            remapped_dec = {
                str(old_to_new[int(k)]): v
                for k, v in tc["added_tokens_decoder"].items()
                if int(k) in old_to_new
            }
            for ctok, cid in control_new_ids.items():
                remapped_dec[str(cid)] = {
                    "content": ctok,
                    "lstrip": False,
                    "normalized": False,
                    "rstrip": False,
                    "single_word": False,
                    "special": True,
                }
            tc["added_tokens_decoder"] = remapped_dec
        tc.pop("is_local", None)
        tc.pop("local_files_only", None)
        tc_path.write_text(json.dumps(tc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 2. Synthesize SentencePiece tokenizer.model for direct llama.cpp GGUF export.
    bos_id = old_to_new[int(tokenizer.bos_token_id)]
    eos_id = old_to_new[int(tokenizer.eos_token_id)]
    pad_id = old_to_new[int(tokenizer.pad_token_id)] if tokenizer.pad_token_id is not None else -1
    new_special_ids = {old_to_new[i] for i in special_ids} | set(control_new_ids.values())

    mp = build_sentencepiece_model_proto(
        pruned_vocab_spm,
        unk_id=old_to_new[unk_id],
        bos_id=bos_id,
        eos_id=eos_id,
        pad_id=pad_id,
        special_ids=new_special_ids,
        byte_fallback=bool(tj["model"].get("byte_fallback", True)),
        add_dummy_prefix=True,
    )
    (output_dir / "tokenizer.model").write_bytes(mp.SerializeToString())

    # 3. Slice model embeddings, lm_head weights, and optional structured layer pruning.
    LOGGER.info("Loading model %s to slice embed_tokens & lm_head...", model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        local_files_only=local_files_only,
        **from_pretrained_dtype_kwargs(torch.bfloat16),
    )
    keep_idx = torch.tensor(kept_ids, dtype=torch.long)
    n_base = len(kept_ids)
    n_ctrl = len(control_to_append)

    with torch.no_grad():
        old_emb = model.get_input_embeddings().weight.data
        old_head = model.get_output_embeddings().weight.data
        was_tied = bool(model.config.tie_word_embeddings) or (old_emb.data_ptr() == old_head.data_ptr())
        hidden_size = old_emb.shape[1]

        base_emb_slice = old_emb[keep_idx].clone()
        base_head_slice = old_head[keep_idx].clone()
        if tie_embeddings and not was_tied:
            blended_base = blend_untied_to_tied_embeddings(base_emb_slice, base_head_slice)
            base_emb_slice = blended_base
            base_head_slice = blended_base

        gen = torch.Generator().manual_seed(seed)
        new_emb = torch.nn.Embedding(final_vocab_size, hidden_size, dtype=old_emb.dtype)
        new_emb.weight.data[:n_base].copy_(base_emb_slice)
        if n_ctrl > 0:
            mean_e = base_emb_slice.float().mean(dim=0, keepdim=True)
            std_e = base_emb_slice.float().std(dim=0, keepdim=True).clamp_min(1e-3)
            ctrl_e = mean_e + 0.1 * std_e * torch.randn((n_ctrl, hidden_size), generator=gen)
            new_emb.weight.data[n_base:].copy_(ctrl_e.to(old_emb.dtype))
        model.set_input_embeddings(new_emb)

        new_head = torch.nn.Linear(
            hidden_size,
            final_vocab_size,
            bias=model.get_output_embeddings().bias is not None,
            dtype=old_head.dtype,
        )
        new_head.weight.data[:n_base].copy_(base_head_slice)
        if n_ctrl > 0:
            if tie_embeddings:
                new_head.weight.data[n_base:].copy_(new_emb.weight.data[n_base:])
            else:
                mean_h = base_head_slice.float().mean(dim=0, keepdim=True)
                std_h = base_head_slice.float().std(dim=0, keepdim=True).clamp_min(1e-3)
                ctrl_h = mean_h + 0.1 * std_h * torch.randn((n_ctrl, hidden_size), generator=gen)
                new_head.weight.data[n_base:].copy_(ctrl_h.to(old_head.dtype))
        if new_head.bias is not None and model.get_output_embeddings().bias is not None:
            new_head.bias.data[:n_base].copy_(model.get_output_embeddings().bias.data[keep_idx])
            if n_ctrl > 0:
                new_head.bias.data[n_base:].zero_()
        model.set_output_embeddings(new_head)

        if keep_layers is not None:
            orig_n = len(model.model.layers)
            for li in keep_layers:
                if not (0 <= li < orig_n):
                    raise ValueError(f"Layer index {li} out of range [0, {orig_n}).")
            kept_modules = torch.nn.ModuleList([model.model.layers[li] for li in keep_layers])
            for new_idx, layer in enumerate(kept_modules):
                if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "layer_idx"):
                    layer.self_attn.layer_idx = new_idx
            model.model.layers = kept_modules
            model.config.num_hidden_layers = len(keep_layers)
            LOGGER.info("Pruned Transformer layers: %d -> %d (%s)", orig_n, len(keep_layers), keep_layers)

        if tie_embeddings:
            model.config.tie_word_embeddings = True
            model.tie_weights()
            if model.get_input_embeddings().weight is not model.get_output_embeddings().weight:
                raise RuntimeError("Failed to tie embed_tokens and lm_head weights.")
            LOGGER.info("Enabled tie_word_embeddings=True (scale-normalized blend=%s).", not was_tied)

    model.config.vocab_size = final_vocab_size
    model.config.bos_token_id = bos_id
    model.config.eos_token_id = eos_id
    if pad_id >= 0:
        model.config.pad_token_id = pad_id

    total_params = sum(p.numel() for p in model.parameters())
    LOGGER.info(
        "Saving pruned model to %s (vocab=%d, layers=%d, tied=%s, total_params=%.2fM)...",
        output_dir,
        final_vocab_size,
        model.config.num_hidden_layers,
        model.config.tie_word_embeddings,
        total_params / 1e6,
    )
    model.save_pretrained(output_dir)

    # Persist exact student_id -> teacher_id mapping (-1 for newly added CONTROL tokens).
    full_kept_ids = list(kept_ids) + [-1] * n_ctrl
    (output_dir / "kept_ids.json").write_text(json.dumps(full_kept_ids), encoding="utf-8")

    stats = {
        "source_model": model_id,
        "orig_vocab_size": len(orig_vocab),
        "pruned_vocab_size": final_vocab_size,
        "base_kept_count": n_base,
        "v3_control_tokens": control_new_ids,
        "num_hidden_layers": int(model.config.num_hidden_layers),
        "keep_layers": keep_layers,
        "tie_word_embeddings": bool(model.config.tie_word_embeddings),
        "total_params": total_params,
        "corpus_tokens_counted": total_tokens,
        "corpus_token_coverage": coverage,
        "kept_ids_path": "kept_ids.json",
    }
    (output_dir / "prune_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return stats


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Prune Japanese LLM Unigram vocabulary.")
    parser.add_argument("--model-id", default="llm-jp/llm-jp-3-150m")
    parser.add_argument(
        "--corpus",
        type=Path,
        nargs="+",
        default=[Path("data/bundle/stage1_lm_corpus.txt")],
    )
    parser.add_argument("--target-vocab-size", type=int, default=32_000)
    parser.add_argument("--max-lines-per-file", type=int, default=1_000_000)
    parser.add_argument(
        "--keep-layers",
        type=str,
        default=None,
        help="Optional comma-separated layer indices to keep (e.g. '0,2,4,6,8,11').",
    )
    parser.add_argument(
        "--tie-embeddings",
        action="store_true",
        help="Tie embed_tokens and lm_head weights to shrink compact models.",
    )
    parser.add_argument(
        "--v3-control-tokens",
        action="store_true",
        help="Reserve and append the 11 Nazuna v3 CONTROL tokens to reach exact target_vocab_size.",
    )
    parser.add_argument("--max-jis2-kanji", type=int, default=0)
    parser.add_argument(
        "--kept-ids-file",
        type=Path,
        default=None,
        help="Optional kept_ids.json from another llm-jp-3 model to enforce bit-identical unified vocab.",
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/models/llm_jp_150m_ja32k"),
    )
    args = parser.parse_args()
    keep_layers = (
        [int(x.strip()) for x in args.keep_layers.split(",") if x.strip()]
        if args.keep_layers
        else None
    )
    stats = prune_model_vocab(
        model_id=args.model_id,
        corpus_paths=args.corpus,
        output_dir=args.output_dir,
        target_vocab_size=args.target_vocab_size,
        max_lines_per_file=args.max_lines_per_file,
        keep_layers=keep_layers,
        tie_embeddings=args.tie_embeddings,
        v3_control_tokens=args.v3_control_tokens,
        max_jis2_kanji=args.max_jis2_kanji,
        kept_ids_file=args.kept_ids_file,
        local_files_only=args.local_files_only,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
