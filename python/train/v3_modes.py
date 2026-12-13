"""Unified 3-mode tokenization contract and flick-typo synthesis for Nazuna v3.

Strict token-ID assembly rules shared between Stage 1.5, Stage 2, evaluation, and C++ ``llama.cpp``:
  - Mode 1 (PROSE):
      [BOS] [STYLE?] tok(left, ▁=1) tok(cand, ▁=(left==""))
  - Mode 3 (SPM-FIM):
      [BOS] [STYLE?] <SUF> tok(right, ▁=0) <PRE> tok(left, ▁=1) <MID> tok(cand, ▁=(left=="")) <END>
      (token_lengths / byte_fb exclude <END>; truncation trims ONLY left of left_ids)
  - Mode 2 (CONVERT):
      [BOS] [STYLE?] <YOMI_L> tok(left_24, ▁=1) <YOMI_R> tok(right_12, ▁=0)
      <YOMI_IN> tok(reading, ▁=1) <YOMI_OUT> tok(target, ▁=0) <END>
      (target ALWAYS uses ▁=0 regardless of whether left is empty!)

All 11 control tokens are injected strictly by integer ID; user text is always encoded with
``encode_prose_segment`` (raw Unigram Viterbi where control tokens carry score ``-1e9``),
matching ``llama.cpp`` ``parse_special=false`` identically.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from transformers import PreTrainedTokenizerBase

from python.export.prune_vocab import V3_CONTROL_TOKENS
from python.train.prose import (
    DEFAULT_PROSE_MAX_LEFT_CHARS,
    DEFAULT_PROSE_MAX_RIGHT_CHARS,
    clip_prose_left,
    clip_prose_right,
    encode_prose_segment,
    resolve_prose_bos_id,
)

V3_CONVERT_MAX_LEFT_CHARS = 24
V3_CONVERT_MAX_RIGHT_CHARS = 12

STYLE_ALIAS_TO_CONTROL: dict[str, str | None] = {
    "": None,
    "none": None,
    "standard": "[表記:標準]",
    "[表記:標準]": "[表記:標準]",
    "kana": "[表記:かな]",
    "[表記:かな]": "[表記:かな]",
    "formal": "[表記:硬め]",
    "[表記:硬め]": "[表記:硬め]",
}

# 12-key Japanese flick keyboard rows (center + 4 directions) for realistic typo noise.
_FLICK_GROUPS: tuple[str, ...] = (
    "あいうえお",
    "かきくけこ",
    "さしすせそ",
    "たちつてと",
    "なにぬねの",
    "はひふへほ",
    "まみむめも",
    "やゆよ",
    "らりるれろ",
    "わをんー",
)
_CHAR_TO_FLICK_ROW: dict[str, str] = {
    ch: row for row in _FLICK_GROUPS for ch in row
}
_DAKUTEN_DROP: dict[str, str] = {
    "が": "か", "ぎ": "き", "ぐ": "く", "げ": "け", "ご": "こ",
    "ざ": "さ", "じ": "し", "ず": "す", "ぜ": "せ", "ぞ": "そ",
    "だ": "た", "ぢ": "ち", "づ": "つ", "で": "て", "ど": "と",
    "ば": "は", "び": "ひ", "ぶ": "ふ", "べ": "へ", "ぼ": "ほ",
    "ぱ": "は", "ぴ": "ひ", "ぷ": "ふ", "ぺ": "へ", "ぽ": "ほ",
    "ぁ": "あ", "ぃ": "い", "ぅ": "う", "ぇ": "え", "ぉ": "お",
    "ゃ": "や", "ゅ": "ゆ", "ょ": "よ", "っ": "つ",
}


@dataclass(frozen=True)
class V3ControlIds:
    """Resolved integer IDs for the 11 Nazuna v3 CONTROL tokens."""

    bos: int
    pre: int
    suf: int
    mid: int
    end: int
    yomi_l: int
    yomi_r: int
    yomi_in: int
    yomi_out: int
    style_standard: int
    style_kana: int
    style_formal: int

    def style_token_ids(self, style: str = "none") -> list[int]:
        key = style.strip()
        if key not in STYLE_ALIAS_TO_CONTROL:
            raise ValueError(
                f"Unsupported Nazuna v3 style {style!r}; expected one of {sorted(STYLE_ALIAS_TO_CONTROL)}."
            )
        tok = STYLE_ALIAS_TO_CONTROL[key]
        if tok is None:
            return []
        if tok == "[表記:標準]":
            return [self.style_standard]
        if tok == "[表記:かな]":
            return [self.style_kana]
        return [self.style_formal]

    def all_control_ids(self) -> set[int]:
        return {
            self.pre,
            self.suf,
            self.mid,
            self.end,
            self.yomi_l,
            self.yomi_r,
            self.yomi_in,
            self.yomi_out,
            self.style_standard,
            self.style_kana,
            self.style_formal,
        }


def resolve_v3_control_ids(tokenizer: PreTrainedTokenizerBase) -> V3ControlIds:
    """Resolve all 11 Nazuna v3 CONTROL token IDs directly from tokenizer vocabulary."""
    vocab = tokenizer.get_vocab()
    missing = [tok for tok in V3_CONTROL_TOKENS if tok not in vocab]
    if missing:
        raise ValueError(f"Tokenizer is missing Nazuna v3 CONTROL tokens: {missing}")
    return V3ControlIds(
        bos=resolve_prose_bos_id(tokenizer),
        pre=int(vocab["<PRE>"]),
        suf=int(vocab["<SUF>"]),
        mid=int(vocab["<MID>"]),
        end=int(vocab["<END>"]),
        yomi_l=int(vocab["<YOMI_L>"]),
        yomi_r=int(vocab["<YOMI_R>"]),
        yomi_in=int(vocab["<YOMI_IN>"]),
        yomi_out=int(vocab["<YOMI_OUT>"]),
        style_standard=int(vocab["[表記:標準]"]),
        style_kana=int(vocab["[表記:かな]"]),
        style_formal=int(vocab["[表記:硬め]"]),
    )


def build_v3_prose_ids(
    tokenizer: PreTrainedTokenizerBase,
    ctrl: V3ControlIds,
    left: str,
    candidate: str,
    *,
    style: str = "none",
    max_left_chars: int = DEFAULT_PROSE_MAX_LEFT_CHARS,
    max_seq_len: int = 192,
) -> tuple[list[int], list[bool]]:
    """Mode 1 (PROSE): ``[BOS] [STYLE?] tok(left, ▁=1) tok(cand, ▁=(left==""))``.

    Returns ``(input_ids, shifted_target_mask)`` where ``shifted_target_mask[i]`` is True iff
    logit at position ``i`` predicts a candidate token ``input_ids[i + 1]``.
    """
    style_ids = ctrl.style_token_ids(style)
    clipped_left = clip_prose_left(left, max_left_chars)
    has_left = bool(clipped_left)
    left_ids = encode_prose_segment(tokenizer, clipped_left, with_dummy_prefix=True) if has_left else []
    cand_ids = encode_prose_segment(tokenizer, candidate, with_dummy_prefix=not has_left)
    if not cand_ids:
        cand_ids = [int(tokenizer.unk_token_id or 0)]

    pinned = [ctrl.bos, *style_ids]
    max_cand = max(1, max_seq_len - len(pinned))
    cand_ids = cand_ids[:max_cand]
    left_budget = max_seq_len - len(pinned) - len(cand_ids)
    if len(left_ids) > left_budget:
        left_ids = left_ids[-left_budget:] if left_budget > 0 else []

    prefix = [*pinned, *left_ids]
    ids = [*prefix, *cand_ids]
    mask = [False] * (len(prefix) - 1) + [True] * len(cand_ids)
    return ids, mask


def build_v3_spm_fim_ids(
    tokenizer: PreTrainedTokenizerBase,
    ctrl: V3ControlIds,
    left: str,
    candidate: str,
    right: str,
    *,
    style: str = "none",
    max_left_chars: int = DEFAULT_PROSE_MAX_LEFT_CHARS,
    max_right_chars: int = DEFAULT_PROSE_MAX_RIGHT_CHARS,
    max_seq_len: int = 192,
) -> tuple[list[int], list[bool], int]:
    """Mode 3 (SPM-FIM): ``[BOS] [STYLE?] <SUF> tok(right, ▁=0) <PRE> tok(left, ▁=1) <MID> tok(cand, ▁=(left=="")) <END>``.

    Truncation strictly preserves ``[BOS, STYLE?, <SUF>, tok(right), <PRE>]`` and trims ONLY
    the left side of ``tok(left)``. Returns ``(input_ids, shifted_target_mask, raw_cand_len)``
    where ``shifted_target_mask`` includes ``cand`` AND ``<END>`` while ``raw_cand_len`` excludes ``<END>``.
    """
    style_ids = ctrl.style_token_ids(style)
    clipped_left = clip_prose_left(left, max_left_chars)
    clipped_right = clip_prose_right(right, max_right_chars)
    has_left = bool(clipped_left)

    right_ids = (
        encode_prose_segment(tokenizer, clipped_right, with_dummy_prefix=False)
        if clipped_right
        else []
    )
    left_ids = (
        encode_prose_segment(tokenizer, clipped_left, with_dummy_prefix=True) if has_left else []
    )
    cand_ids = encode_prose_segment(tokenizer, candidate, with_dummy_prefix=not has_left)
    if not cand_ids:
        cand_ids = [int(tokenizer.unk_token_id or 0)]

    # Reserve space for BOS + style + <SUF> + <PRE> + <MID> + >=1 cand token + <END> (6 + len(style)).
    max_right_budget = max(0, max_seq_len - (len(style_ids) + 6))
    if len(right_ids) > max_right_budget:
        right_ids = right_ids[:max_right_budget]
    pinned_head = [ctrl.bos, *style_ids, ctrl.suf, *right_ids, ctrl.pre]

    max_cand = max(1, max_seq_len - len(pinned_head) - 2)  # -2 for <MID> and <END>
    cand_ids = cand_ids[:max_cand]
    left_budget = max_seq_len - len(pinned_head) - len(cand_ids) - 2
    if len(left_ids) > left_budget:
        left_ids = left_ids[-left_budget:] if left_budget > 0 else []

    prefix = [*pinned_head, *left_ids, ctrl.mid]
    target = [*cand_ids, ctrl.end]
    ids = [*prefix, *target]
    mask = [False] * (len(prefix) - 1) + [True] * len(target)
    return ids, mask, len(cand_ids)


def build_v3_convert_ids(
    tokenizer: PreTrainedTokenizerBase,
    ctrl: V3ControlIds,
    left: str,
    right: str,
    reading: str,
    target: str,
    *,
    style: str = "none",
    max_left_chars: int = V3_CONVERT_MAX_LEFT_CHARS,
    max_right_chars: int = V3_CONVERT_MAX_RIGHT_CHARS,
    max_seq_len: int = 192,
) -> tuple[list[int], list[bool]]:
    """Mode 2 (CONVERT): ``[BOS] [STYLE?] <YOMI_L> L(▁=1) <YOMI_R> R(▁=0) <YOMI_IN> reading(▁=1) <YOMI_OUT> target(▁=0) <END>``.

    ``target`` is unconditionally encoded with ``with_dummy_prefix=False`` (``▁=0``) so generated
    surfaces never emit leading spaces when ``left == ""``.
    """
    style_ids = ctrl.style_token_ids(style)
    clipped_left = clip_prose_left(left, max_left_chars)
    clipped_right = clip_prose_right(right, max_right_chars)

    left_ids = (
        encode_prose_segment(tokenizer, clipped_left, with_dummy_prefix=True)
        if clipped_left
        else []
    )
    right_ids = (
        encode_prose_segment(tokenizer, clipped_right, with_dummy_prefix=False)
        if clipped_right
        else []
    )
    reading_ids = (
        encode_prose_segment(tokenizer, reading, with_dummy_prefix=True) if reading else []
    )
    target_ids = encode_prose_segment(tokenizer, target, with_dummy_prefix=False)
    if not target_ids:
        target_ids = [int(tokenizer.unk_token_id or 0)]

    # Truncate left_ids first, then right_ids, while preserving reading and target.
    overhead = 1 + len(style_ids) + 4 + 1  # BOS + style + 4 YOMI controls + END
    budget_for_content = max(1, max_seq_len - overhead)
    if len(target_ids) >= budget_for_content:
        target_ids = target_ids[: max(1, budget_for_content // 2)]
    rem = max(0, budget_for_content - len(target_ids))
    if len(reading_ids) > rem:
        reading_ids = reading_ids[:rem]
    rem = max(0, rem - len(reading_ids))
    if len(right_ids) > rem:
        right_ids = right_ids[:rem]
    rem = max(0, rem - len(right_ids))
    if len(left_ids) > rem:
        left_ids = left_ids[-rem:] if rem > 0 else []

    prefix = [
        ctrl.bos,
        *style_ids,
        ctrl.yomi_l,
        *left_ids,
        ctrl.yomi_r,
        *right_ids,
        ctrl.yomi_in,
        *reading_ids,
        ctrl.yomi_out,
    ]
    out_toks = [*target_ids, ctrl.end]
    ids = [*prefix, *out_toks]
    mask = [False] * (len(prefix) - 1) + [True] * len(out_toks)
    return ids, mask


def build_v3_convert_prompt_ids(
    tokenizer: PreTrainedTokenizerBase,
    ctrl: V3ControlIds,
    left: str,
    right: str,
    reading: str,
    *,
    style: str = "none",
    max_left_chars: int = V3_CONVERT_MAX_LEFT_CHARS,
    max_right_chars: int = V3_CONVERT_MAX_RIGHT_CHARS,
    max_seq_len: int = 192,
    reserve_gen_tokens: int = 32,
) -> tuple[list[int], int]:
    """Build gold-free Mode 2 (CONVERT) inference prompt ``[BOS][STYLE?]<YOMI_L>L<YOMI_R>R<YOMI_IN>reading<YOMI_OUT>``.

    Reserves output budget strictly from ``reading`` / ``reserve_gen_tokens`` (never inspecting
    ground-truth ``target``), returning ``(prompt_ids, max_gen_tokens)``.
    """
    style_ids = ctrl.style_token_ids(style)
    clipped_left = clip_prose_left(left, max_left_chars)
    clipped_right = clip_prose_right(right, max_right_chars)

    left_ids = (
        encode_prose_segment(tokenizer, clipped_left, with_dummy_prefix=True)
        if clipped_left
        else []
    )
    right_ids = (
        encode_prose_segment(tokenizer, clipped_right, with_dummy_prefix=False)
        if clipped_right
        else []
    )
    reading_ids = (
        encode_prose_segment(tokenizer, reading, with_dummy_prefix=True) if reading else []
    )

    overhead = 1 + len(style_ids) + 4 + 1  # BOS + style + 4 YOMI controls + END
    budget_for_content = max(2, max_seq_len - overhead)
    max_gen = min(max(4, len(reading) + 4), max(1, reserve_gen_tokens), max(1, budget_for_content // 2))
    rem = max(0, budget_for_content - max_gen)
    if len(reading_ids) > rem:
        reading_ids = reading_ids[:rem]
    rem = max(0, rem - len(reading_ids))
    if len(right_ids) > rem:
        right_ids = right_ids[:rem]
    rem = max(0, rem - len(right_ids))
    if len(left_ids) > rem:
        left_ids = left_ids[-rem:] if rem > 0 else []

    prompt_ids = [
        ctrl.bos,
        *style_ids,
        ctrl.yomi_l,
        *left_ids,
        ctrl.yomi_r,
        *right_ids,
        ctrl.yomi_in,
        *reading_ids,
        ctrl.yomi_out,
    ]
    return prompt_ids, max(1, min(max_gen, max_seq_len - len(prompt_ids)))


def inject_flick_typo(reading: str, rng: random.Random, *, max_edits: int = 2) -> str:
    """Apply 1..max_edits realistic 12-key Japanese flick or dakuten-omission errors to ``reading``."""
    chars = list(reading)
    if len(chars) < 2:
        return reading
    n_edits = 1 if len(chars) <= 4 else rng.randint(1, min(max_edits, max(1, len(chars) // 3)))
    positions = rng.sample(range(len(chars)), k=min(n_edits, len(chars)))
    for pos in positions:
        ch = chars[pos]
        if ch in _DAKUTEN_DROP:
            base = _DAKUTEN_DROP[ch]
            if rng.random() < 0.55:
                chars[pos] = base
            elif base in _CHAR_TO_FLICK_ROW:
                alts = [c for c in _CHAR_TO_FLICK_ROW[base] if c != base]
                chars[pos] = rng.choice(alts) if alts else base
            else:
                chars[pos] = base
        elif ch in _CHAR_TO_FLICK_ROW:
            row = _CHAR_TO_FLICK_ROW[ch]
            alts = [c for c in row if c != ch]
            if alts:
                chars[pos] = rng.choice(alts)
    return "".join(chars)
