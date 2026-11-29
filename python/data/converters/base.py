"""Base interface for kana-kanji IME converters and reading normalization helpers."""

from __future__ import annotations

import re
import unicodedata
from abc import ABC, abstractmethod
from collections.abc import Sequence

_HALFWIDTH_KANA_RE = re.compile(r"[\uff65-\uff9f]+")
_VALID_HIRAGANA_READING_RE = re.compile(r"^[\u3041-\u3096\u309d\u309e\u30fc]+$")
_KANA_ONLY_SURFACE_RE = re.compile(
    r"^[\u3041-\u3096\u309d\u309e\u30a1-\u30f6\u30fd\u30fe\u30fc]+$"
)


def normalize_reading(text: str) -> str:
    """Normalize a Japanese reading to Hiragana while preserving the prolonged sound mark ``ー``.

    - Converts half-width katakana (e.g. ``ﾗｰﾒﾝ``) to full-width first, then to hiragana.
    - Converts full-width katakana (``ァ``..``ヶ``, including ``ヴ`` -> ``ゔ``) to hiragana.
    - Preserves ``ー`` (U+30FC) unchanged.
    """
    if not text:
        return ""

    # Normalize only half-width katakana spans so other characters (like full-width digits)
    # are not unexpectedly altered.
    normalized = _HALFWIDTH_KANA_RE.sub(lambda m: unicodedata.normalize("NFKC", m.group(0)), text)

    chars: list[str] = []
    for ch in normalized:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:  # ァ..ヶ -> ぁ..ゖ
            chars.append(chr(code - 0x60))
        elif ch == "\u30fd":  # ヽ -> ゝ
            chars.append("\u309d")
        elif ch == "\u30fe":  # ヾ -> ゞ
            chars.append("\u309e")
        else:
            chars.append(ch)
    return "".join(chars)


def hiragana_to_katakana(text: str) -> str:
    """Convert Hiragana characters in ``text`` to Katakana while preserving ``ー``."""
    chars: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0x3041 <= code <= 0x3096:  # ぁ..ゖ -> ァ..ヶ
            chars.append(chr(code + 0x60))
        else:
            chars.append(ch)
    return "".join(chars)


def is_valid_hiragana_reading(text: str) -> bool:
    """Return True if ``text`` is a non-empty valid hiragana reading (including ``ー``)."""
    return bool(text) and bool(_VALID_HIRAGANA_READING_RE.match(text))


def is_kana_only(text: str) -> bool:
    """Return True if ``text`` consists purely of Hiragana and/or Katakana (including ``ー``)."""
    return bool(text) and bool(_KANA_ONLY_SURFACE_RE.match(text))


def deduplicate_preserve_order(items: Sequence[str]) -> list[str]:
    """Return unique items preserving their first-seen order."""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


class BaseIMEConverter(ABC):
    """Abstract interface for Japanese kana-kanji N-best converters."""

    @abstractmethod
    def convert_nbest(self, reading: str, n: int = 10) -> list[str]:
        """Return up to ``n`` ranked conversion candidates for ``reading``."""

    def convert_batch(self, readings: Sequence[str], n: int = 10) -> dict[str, list[str]]:
        """Convert multiple readings and return a mapping from normalized reading to candidates."""
        results: dict[str, list[str]] = {}
        for reading in readings:
            norm = normalize_reading(reading)
            if not norm or norm in results:
                continue
            results[norm] = self.convert_nbest(norm, n=n)
        return results
