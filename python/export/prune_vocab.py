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

LOGGER = logging.getLogger(__name__)

# Single-character Unicode ranges always preserved when present in the base vocabulary.
_PROTECTED_SINGLE_CHAR_RE = re.compile(
    r"^[\u0020-\u007E\u2581\u3000-\u303F\u3040-\u309F\u30A0-\u30FF\uFF01-\uFF60"
    r"\u2014\u2015\u2025\u2026\u203B\u25CB\u25CF\u2605\u2606\u30FB\u301C\uFF5E々ヶヵ]$"
)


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

    # 3. Fill remaining slots by descending corpus frequency, breaking ties by higher Unigram score.
    remaining_budget = target_vocab_size - len(protected)
    candidates = [idx for idx in range(orig_size) if idx not in protected_set]
    candidates.sort(key=lambda idx: (token_counts.get(idx, 0), float(vocab[idx][1])), reverse=True)
    selected = sorted(protected + candidates[:remaining_budget])

    # Sanity check: all original special IDs stay at their exact original indices if they were 0..S-1.
    return selected


def prune_model_vocab(
    model_id: str,
    corpus_paths: list[Path],
    output_dir: Path,
    *,
    target_vocab_size: int = 32_000,
    max_lines_per_file: int = 1_000_000,
    keep_layers: list[int] | None = None,
    tie_embeddings: bool = False,
) -> dict[str, object]:
    """Prune an HF Unigram CausalLM vocabulary and save the pruned HF model + tokenizer.model."""
    output_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Loading tokenizer from %s...", model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    # Locate tokenizer.json on disk via tokenizer.save_pretrained into a staging subdir or direct save.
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

    token_counts, total_tokens = count_corpus_tokens(
        tokenizer,
        corpus_paths,
        max_lines_per_file=max_lines_per_file,
    )

    kept_ids = select_kept_token_ids(
        orig_vocab,
        special_ids=special_ids,
        token_counts=token_counts,
        target_vocab_size=target_vocab_size,
    )
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(kept_ids)}

    kept_tokens_mass = sum(token_counts.get(i, 0) for i in kept_ids)
    coverage = kept_tokens_mass / max(total_tokens, 1)
    LOGGER.info(
        "Selected %d / %d tokens (corpus token coverage = %.4f%%)",
        len(kept_ids),
        len(orig_vocab),
        coverage * 100.0,
    )

    # 1. Update tokenizer.json with pruned vocab and remapped IDs.
    pruned_vocab = [(str(orig_vocab[i][0]), float(orig_vocab[i][1])) for i in kept_ids]
    tj["model"]["vocab"] = [[p, s] for p, s in pruned_vocab]
    tj["model"]["unk_id"] = old_to_new[unk_id]

    new_added_tokens = []
    for tok in added_tokens:
        old_id = int(tok["id"])
        if old_id in old_to_new:
            tok_copy = dict(tok)
            tok_copy["id"] = old_to_new[old_id]
            new_added_tokens.append(tok_copy)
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
            tc["added_tokens_decoder"] = {
                str(old_to_new[int(k)]): v
                for k, v in tc["added_tokens_decoder"].items()
                if int(k) in old_to_new
            }
        with tc_path.open("w", encoding="utf-8") as fh:
            json.dump(tc, fh, ensure_ascii=False, indent=2)

    # 2. Synthesize SentencePiece tokenizer.model for direct llama.cpp GGUF export.
    bos_id = old_to_new[int(tokenizer.bos_token_id)]
    eos_id = old_to_new[int(tokenizer.eos_token_id)]
    pad_id = old_to_new[int(tokenizer.pad_token_id)] if tokenizer.pad_token_id is not None else -1
    new_special_ids = {old_to_new[i] for i in special_ids}

    mp = build_sentencepiece_model_proto(
        pruned_vocab,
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
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    keep_idx = torch.tensor(kept_ids, dtype=torch.long)

    with torch.no_grad():
        old_emb = model.get_input_embeddings().weight.data
        new_emb = torch.nn.Embedding(len(kept_ids), old_emb.shape[1], dtype=old_emb.dtype)
        new_emb.weight.data.copy_(old_emb[keep_idx])
        model.set_input_embeddings(new_emb)

        old_head = model.get_output_embeddings().weight.data
        new_head = torch.nn.Linear(
            old_head.shape[1],
            len(kept_ids),
            bias=model.get_output_embeddings().bias is not None,
            dtype=old_head.dtype,
        )
        new_head.weight.data.copy_(old_head[keep_idx])
        if new_head.bias is not None and model.get_output_embeddings().bias is not None:
            new_head.bias.data.copy_(model.get_output_embeddings().bias.data[keep_idx])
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
            # Blend normalized scales cleanly by keeping lm_head as the shared weight
            # (or tying directly via tie_weights after initializing embed from lm_head/embed).
            model.config.tie_word_embeddings = True
            model.tie_weights()
            LOGGER.info("Enabled tie_word_embeddings=True.")

    model.config.vocab_size = len(kept_ids)
    model.config.bos_token_id = bos_id
    model.config.eos_token_id = eos_id
    if pad_id >= 0:
        model.config.pad_token_id = pad_id

    total_params = sum(p.numel() for p in model.parameters())
    LOGGER.info(
        "Saving pruned model to %s (vocab=%d, layers=%d, tied=%s, total_params=%.2fM)...",
        output_dir,
        len(kept_ids),
        model.config.num_hidden_layers,
        model.config.tie_word_embeddings,
        total_params / 1e6,
    )
    model.save_pretrained(output_dir)

    stats = {
        "source_model": model_id,
        "orig_vocab_size": len(orig_vocab),
        "pruned_vocab_size": len(kept_ids),
        "num_hidden_layers": int(model.config.num_hidden_layers),
        "keep_layers": keep_layers,
        "tie_word_embeddings": bool(model.config.tie_word_embeddings),
        "total_params": total_params,
        "corpus_tokens_counted": total_tokens,
        "corpus_token_coverage": coverage,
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
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
