"""Bidirectional prose tokenization utilities for shared-prefix causal reranking.

Implements exact conditional log-likelihood inputs for:
    log P(c_k + right | left) = log P(c_k | left) + log P(right | left, c_k)

For SentencePiece Unigram tokenizers (such as ``llm-jp-3`` and its pruned variants),
prefix tokens are encoded with a leading ``▁`` (matching ``llama.cpp`` UGM ``t5``
with ``add_space_prefix=False`` on ``" " + left``), while candidate continuations
following a non-empty ``left`` are encoded WITHOUT a leading ``▁`` (matching
``llama.cpp`` UGM ``t5`` on ``candidate + right``). This guarantees 100% token-ID
parity between PyTorch training and C++ ``llama.cpp`` shared-KV-cache inference.
"""

from __future__ import annotations

from transformers import PreTrainedTokenizerBase

from python.train.style import normalize_style_prefix

DEFAULT_PROSE_MAX_LEFT_CHARS = 64
DEFAULT_PROSE_MAX_RIGHT_CHARS = 24


def clip_prose_left(text: str, max_chars: int = DEFAULT_PROSE_MAX_LEFT_CHARS) -> str:
    """Keep the rightmost ``max_chars`` codepoints of ``left`` context."""
    if max_chars <= 0 or not text:
        return ""
    return text[-max_chars:] if len(text) > max_chars else text


def clip_prose_right(text: str, max_chars: int = DEFAULT_PROSE_MAX_RIGHT_CHARS) -> str:
    """Keep the leftmost ``max_chars`` codepoints of ``right`` context."""
    if max_chars <= 0 or not text:
        return ""
    return text[:max_chars] if len(text) > max_chars else text


def resolve_prose_bos_id(tokenizer: PreTrainedTokenizerBase) -> int:
    """Resolve the BOS anchor token ID for prose sequences."""
    if tokenizer.bos_token_id is not None:
        return int(tokenizer.bos_token_id)
    if tokenizer.eos_token_id is not None:
        return int(tokenizer.eos_token_id)
    if tokenizer.pad_token_id is not None:
        return int(tokenizer.pad_token_id)
    raise ValueError("Tokenizer must define bos_token_id, eos_token_id, or pad_token_id.")


def _has_unigram_backend(tokenizer: PreTrainedTokenizerBase) -> bool:
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        return False
    model = getattr(backend, "model", None)
    if model is None or not hasattr(model, "tokenize"):
        return False
    return type(model).__name__ == "Unigram"


def encode_prose_segment(
    tokenizer: PreTrainedTokenizerBase,
    text: str,
    *,
    with_dummy_prefix: bool,
) -> list[int]:
    """Encode a prose segment with exact control over leading SentencePiece ``▁``.

    When ``tokenizer`` is a Hugging Face ``PreTrainedTokenizerFast`` backed by a
    SentencePiece ``Unigram`` model, this invokes the Unigram Viterbi DP directly on
    ``("▁" if with_dummy_prefix else "") + text.replace(" ", "▁")``, matching
    ``llama.cpp`` ``t5`` tokenization with ``add_space_prefix=False`` identically.
    """
    if not text:
        return []
    if _has_unigram_backend(tokenizer):
        escaped = text.replace(" ", "▁")
        if with_dummy_prefix:
            escaped = "▁" + escaped
        return [int(tok.id) for tok in tokenizer.backend_tokenizer.model.tokenize(escaped)]

    # Generic fallback for non-Unigram tokenizers (e.g., BPE or synthetic unit-test tokenizers).
    return [int(i) for i in tokenizer.encode(text, add_special_tokens=False)]


def _is_v3_control_style_tokenizer(tokenizer: PreTrainedTokenizerBase) -> bool:
    """Return True if tokenizer contains Nazuna v3 dedicated CONTROL tokens."""
    vocab = tokenizer.get_vocab()
    return (
        "<PRE>" in vocab
        and "<MID>" in vocab
        and "[表記:標準]" in vocab
        and "[表記:かな]" in vocab
        and "[表記:硬め]" in vocab
    )


def build_prose_style_prefix_ids(
    tokenizer: PreTrainedTokenizerBase,
    style: str = "",
) -> list[int]:
    """Encode an optional extensible style prefix tag (e.g. ``[表記:標準]``).

    Matches C++ ``reranker.cpp:900-912`` identically:
      - On v3 models (with dedicated CONTROL tokens), built-in style tags map to their single
        CONTROL token ID and unknown custom tags tokenize without a dummy prefix.
      - On non-v3 models (e.g. v6 xsmall/small), style tags tokenize with a leading ``▁``.
    """
    norm_style = normalize_style_prefix(style)
    if not norm_style:
        return []
    if _is_v3_control_style_tokenizer(tokenizer):
        vocab = tokenizer.get_vocab()
        if norm_style in vocab:
            return [int(vocab[norm_style])]
        return encode_prose_segment(tokenizer, norm_style, with_dummy_prefix=False)
    return encode_prose_segment(tokenizer, norm_style, with_dummy_prefix=True)


def build_prose_prefix_ids(
    tokenizer: PreTrainedTokenizerBase,
    left: str,
    *,
    max_left_chars: int = DEFAULT_PROSE_MAX_LEFT_CHARS,
    style: str = "",
) -> tuple[list[int], bool]:
    """Build ``[BOS] + style_ids + encode(clipped_left)`` and return ``(prefix_ids, has_left)``.

    ``left`` is clipped BEFORE prepending ``style`` so long left context never truncates
    the style tag. ``style`` and ``left`` are tokenized independently with leading ``▁``
    so token boundaries are invariant and match C++ ``llama.cpp`` inference identically.
    """
    bos_id = resolve_prose_bos_id(tokenizer)
    style_ids = build_prose_style_prefix_ids(tokenizer, style)
    clipped_left = clip_prose_left(left, max_left_chars)
    if not clipped_left:
        return [bos_id, *style_ids], False
    left_ids = encode_prose_segment(tokenizer, clipped_left, with_dummy_prefix=True)
    return [bos_id, *style_ids, *left_ids], True


def build_prose_candidate_ids(
    tokenizer: PreTrainedTokenizerBase,
    candidate: str,
    right: str,
    *,
    has_left: bool,
    max_right_chars: int = DEFAULT_PROSE_MAX_RIGHT_CHARS,
) -> list[int]:
    """Encode ``candidate`` and ``clipped_right`` SEPARATELY then concatenate.

    Matches C++ ``reranker.cpp:927-935`` bit-for-bit so characters across the cursor boundary
    never fuse into unrelated tokens (e.g. ``この先`` + ``生き残るには`` fusing ``先``+``生``).
    """
    cand_ids = encode_prose_segment(tokenizer, candidate, with_dummy_prefix=not has_left)
    clipped_right = clip_prose_right(right, max_right_chars)
    right_ids = (
        encode_prose_segment(tokenizer, clipped_right, with_dummy_prefix=False)
        if clipped_right
        else []
    )
    ids = cand_ids + right_ids
    if not ids:
        unk_id = tokenizer.unk_token_id if tokenizer.unk_token_id is not None else 0
        return [int(unk_id)]
    return ids


def truncate_prose_prefix_for_candidate(
    prefix_ids: list[int],
    cand_len: int,
    seq_len: int,
    bos_id: int,
    *,
    pinned_prefix_len: int = 1,
) -> list[int]:
    """Keep pinned front tokens (``[BOS, *style_ids]``) and rightmost left-context tokens."""
    if len(prefix_ids) + cand_len <= seq_len:
        return prefix_ids
    budget = seq_len - cand_len
    if budget < 1:
        raise ValueError(
            f"Candidate token length {cand_len} leaves insufficient room within seq_len={seq_len}."
        )
    if budget == 1:
        return [bos_id]
    pinned = max(1, min(pinned_prefix_len, len(prefix_ids), budget))
    if prefix_ids and prefix_ids[0] == bos_id:
        tail_budget = budget - pinned
        if tail_budget <= 0:
            return prefix_ids[:budget]
        return [*prefix_ids[:pinned], *prefix_ids[-tail_budget:]]
    return prefix_ids[-budget:]
