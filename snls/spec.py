"""Bit-exact architectural constants, UTF-16 hashing, and token rules for SNLS v1.

Every constant, hash function, fixed-point shift, and context tokenizer in this module
is mirrored 1:1 in C++ (`snls_native.h` / `snls_native.cpp`) and Kotlin (`NeuralLatticeScorer.kt`).
"""

from __future__ import annotations

from typing import Sequence

MAGIC = b"SNLS"
MAGIC_U32_LE = 0x534C4E53  # "SNLS" little-endian
FORMAT_VERSION = 1

# Sequence & vocabulary capacities
MAX_LEFT_CTX = 24
MAX_RIGHT_CTX = 16
MAX_CHAR_VOCAB = 4096      # 0 = PAD, 1..4095 = top UTF-16 code units
CHAR_HASH_BUCKETS = 1024   # 4096..5119 = hashed fallback for unseen UTF-16 chars
TOTAL_CHAR_EMB = MAX_CHAR_VOCAB + CHAR_HASH_BUCKETS  # 5120

MAX_WORD_VOCAB = 40960     # Top frequent lattice surfaces
BIGRAM_BUCKETS = 2048      # Hashed UTF-16 char-bigram buckets for OOV MLP
POS_ID_CAP = 2656          # Mozc connection ID range [0..2655], 2655 = external/unknown sentinel
EXT_POS_SENTINEL = 2655
SHAPE_BUCKETS = 64         # (len_bin[0..7] << 3) | script_mask[0..7]

# Neural dimensions (all inner dot-product dims are exact multiples of 16 for ARM NEON vdotq_s32)
CHAR_DIM = 64
CONV_LAYERS = 4
CONV_KERNEL = 5
CONV_DILATIONS: tuple[int, ...] = (1, 2, 4, 8)  # +/- 30 chars = 61-char bidirectional window

SPAN_DIM = 32              # u[32] . h_span[32]
ADJ_DIM = 16               # p_adj[16] . q_adj[16] (1-hop immediate morpheme coherence)
SKIP_DIM = 16              # p_skip[16] . q_skip[16] (skip-particle content-word coherence)
TOTAL_NODE_VEC_DIM = SPAN_DIM + ADJ_DIM + SKIP_DIM + ADJ_DIM + SKIP_DIM  # 32+16+16+16+16 = 96!
# Layout of 96-byte node vector:
#   [0..32)  : u_span   (int8[32])
#   [32..48) : q_adj    (int8[16])
#   [48..64) : q_skip   (int8[16])
#   [64..80) : p_adj    (int8[16])
#   [80..96) : p_skip   (int8[16])

OOV_HIDDEN_DIM = 96        # OOV Compositional MLP: 64 -> 96 (ReLU) -> 96 + b_uni

# Node bit-flags (shared across Python shards, C++, and Kotlin)
NODE_FLAG_IS_CONTENT = 1 << 0
NODE_FLAG_IS_BRIDGE = 1 << 1
NODE_FLAG_HARD_BOUNDARY = 1 << 2
NODE_FLAG_NOISY = 1 << 3

# Score clamp bounds (in Mozc Viterbi cost units, ~500 = log(2))
MAX_NODE_BONUS = 1600
MAX_NODE_PENALTY = 1600
MAX_EDGE_BONUS = 1400
MAX_EDGE_PENALTY = 1400
MAX_UNI_BIAS = 900
HOP2_WEIGHT_Q10 = 560      # ~0.55x decay on 2nd preceding content word

BRIDGE_TOKENS: frozenset[str] = frozenset({
    "は", "が", "を", "に", "で", "の", "と", "て", "も", "へ", "や", "な", "か",
    "まで", "から", "より", "ので", "のに", "には", "では", "へと", "にて", "って",
    "だ", "です", "ます", "た", "てい", "てる", "たい", "ない", "れる", "られる",
})

STOP_CONTENT_SURFACES: frozenset[str] = frozenset({
    "、", "。", "・", "「", "」", "（", "）", "？", "！",
})

HARD_DELIMITER_CHARS: frozenset[str] = frozenset(
    "。\n\r！？!?「」『』（）()【】[]；;："
)


def str_to_utf16_units(s: str) -> list[int]:
    units: list[int] = []
    for ch in s:
        cp = ord(ch)
        if cp <= 0xFFFF:
            units.append(cp)
        else:
            cp -= 0x10000
            units.append(0xD800 | (cp >> 10))
            units.append(0xDC00 | (cp & 0x3FF))
    return units


def fnv1a_64_utf16(s: str) -> int:
    """Bit-exact match with Kotlin/C++ UTF-16 64-bit FNV-1a (0 -> 1 sentinel)."""
    h = 0xCBF29CE484222325
    for u in str_to_utf16_units(s):
        h ^= u
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return 1 if h == 0 else h


def char_hash_index(u16: int) -> int:
    """Deterministic fallback embedding index in [MAX_CHAR_VOCAB, TOTAL_CHAR_EMB)."""
    bucket = (((u16 * 0x9E37) & 0xFFFF) >> 6) & (CHAR_HASH_BUCKETS - 1)
    return MAX_CHAR_VOCAB + bucket


def char_bigram_bucket(u0: int, u1: int) -> int:
    """Deterministic char-bigram hash bucket in [0, BIGRAM_BUCKETS)."""
    mix = ((u0 * 31337) ^ (u1 * 0x9E37)) & 0xFFFFFFFF
    return (mix >> 4) & (BIGRAM_BUCKETS - 1)


def compute_shape_id(u16_seq: Sequence[int]) -> int:
    """6-bit shape ID: (len_bin[0..7] << 3) | script_mask[0..7]."""
    n = len(u16_seq)
    len_bin = 0 if n <= 1 else min(n - 1, 7)
    mask = 0
    for u in u16_seq:
        if (0x4E00 <= u <= 0x9FFF) or u == 0x3005:
            mask |= 1
        elif (0x30A1 <= u <= 0x30FA) or u == 0x30FC:
            mask |= 2
        elif 0x3041 <= u <= 0x3096:
            mask |= 4
    return (len_bin << 3) | mask


def is_hard_boundary_surface(surface: str) -> bool:
    return any(ch in HARD_DELIMITER_CHARS for ch in surface)


def is_bridge_surface(surface: str) -> bool:
    return len(surface) <= 4 and surface in BRIDGE_TOKENS


def is_content_surface(surface: str) -> bool:
    if not surface or is_hard_boundary_surface(surface) or is_bridge_surface(surface):
        return False
    if surface in STOP_CONTENT_SURFACES:
        return False
    if len(surface) == 1:
        u = ord(surface[0])
        # 1-char hiragana grammatical particle/inflection is non-content; 1-char kanji/katakana/alnum is content
        if 0x3041 <= u <= 0x3096:
            return False
    return True


def classify_node_flags(surface: str, corr_mask: int) -> int:
    flags = 0
    if is_hard_boundary_surface(surface):
        flags |= NODE_FLAG_HARD_BOUNDARY
    elif is_bridge_surface(surface):
        flags |= NODE_FLAG_IS_BRIDGE
    elif is_content_surface(surface):
        flags |= NODE_FLAG_IS_CONTENT
    if (corr_mask & 3) != 0:
        flags |= NODE_FLAG_NOISY
    return flags


def clip_left_after_boundary(left: str, max_chars: int = MAX_LEFT_CTX) -> str:
    if not left:
        return ""
    start = 0
    for i, ch in enumerate(left):
        if ch in HARD_DELIMITER_CHARS:
            start = i + 1
    sub = left[start:].rstrip()
    return sub[-max_chars:] if len(sub) > max_chars else sub


def clip_right_before_boundary(right: str, max_chars: int = MAX_RIGHT_CTX) -> str:
    if not right:
        return ""
    sub = right.lstrip()
    for i, ch in enumerate(sub):
        if ch in HARD_DELIMITER_CHARS:
            sub = sub[:i]
            break
    return sub[:max_chars]


def tokenize_left_external_ids(
    left: str,
    word_to_id: dict[str, int],
) -> tuple[int, int, int]:
    """Greedy backward longest-match (max 8 chars) returning (bos_adj_id, bos_skip1_id, bos_skip2_id).

    Matches C++ & Kotlin runtime bit-for-bit using the SNLS surface vocabulary.
    Returns -1 for absent slots.
    """
    sub = clip_left_after_boundary(left, MAX_LEFT_CTX)
    if not sub:
        return -1, -1, -1
    pos = len(sub)
    bos_adj_id = -1
    skip_ids: list[int] = []
    steps = 0
    while pos > 0 and (bos_adj_id < 0 or len(skip_ids) < 2) and steps < 12:
        steps += 1
        matched_len = 0
        matched_id = -1
        matched_surf = ""
        for length in range(min(8, pos), 0, -1):
            cand = sub[pos - length : pos]
            wid = word_to_id.get(cand, -1)
            if wid >= 0 or (length <= 2 and cand in BRIDGE_TOKENS):
                matched_len = length
                matched_id = wid
                matched_surf = cand
                break
        if matched_len == 0:
            pos -= 1
            continue
        if pos == len(sub) and matched_id >= 0:
            bos_adj_id = matched_id
        if matched_id >= 0 and is_content_surface(matched_surf):
            if not skip_ids or skip_ids[-1] != matched_id:
                skip_ids.append(matched_id)
        pos -= matched_len
    s1 = skip_ids[0] if len(skip_ids) >= 1 else -1
    s2 = skip_ids[1] if len(skip_ids) >= 2 else -1
    return bos_adj_id, s1, s2


def tokenize_right_external_ids(
    right: str,
    word_to_id: dict[str, int],
) -> tuple[int, int]:
    """Greedy forward longest-match (max 8 chars) returning (eos_adj_id, eos_skip1_id)."""
    sub = clip_right_before_boundary(right, MAX_RIGHT_CTX)
    if not sub:
        return -1, -1
    pos = 0
    n = len(sub)
    eos_adj_id = -1
    eos_skip_id = -1
    steps = 0
    while pos < n and (eos_adj_id < 0 or eos_skip_id < 0) and steps < 8:
        steps += 1
        matched_len = 0
        matched_id = -1
        matched_surf = ""
        for length in range(min(8, n - pos), 0, -1):
            cand = sub[pos : pos + length]
            wid = word_to_id.get(cand, -1)
            if wid >= 0 or (length <= 2 and cand in BRIDGE_TOKENS):
                matched_len = length
                matched_id = wid
                matched_surf = cand
                break
        if matched_len == 0:
            pos += 1
            continue
        if pos == 0 and matched_id >= 0:
            eos_adj_id = matched_id
        if eos_skip_id < 0 and matched_id >= 0 and is_content_surface(matched_surf):
            eos_skip_id = matched_id
        pos += matched_len
    return eos_adj_id, eos_skip_id
