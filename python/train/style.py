"""Extensible orthography style prefixes and Japanese orthography normalization rules.

Supports natural-language prefix tags such as ``[表記:標準]``, ``[表記:かな]``, and
``[表記:硬め]`` (as well as arbitrary future extensions like ``[分野:IT]`` or
combined tags ``[表記:かな][分野:IT]``) without modifying model vocabularies or GGUF
structure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

STYLE_STANDARD = "[表記:標準]"
STYLE_KANA = "[表記:かな]"
STYLE_FORMAL = "[表記:硬め]"
STYLE_NONE = ""

BUILTIN_STYLE_PREFIXES: tuple[str, ...] = (
    STYLE_STANDARD,
    STYLE_KANA,
    STYLE_FORMAL,
)

STYLE_ALIASES: dict[str, str] = {
    "": STYLE_NONE,
    "none": STYLE_NONE,
    "default": STYLE_NONE,
    "neutral": STYLE_NONE,
    "なし": STYLE_NONE,
    "standard": STYLE_STANDARD,
    "std": STYLE_STANDARD,
    "modern": STYLE_STANDARD,
    "標準": STYLE_STANDARD,
    "表記:標準": STYLE_STANDARD,
    "[表記:標準]": STYLE_STANDARD,
    "kana": STYLE_KANA,
    "soft": STYLE_KANA,
    "casual": STYLE_KANA,
    "かな": STYLE_KANA,
    "ひらがな": STYLE_KANA,
    "表記:かな": STYLE_KANA,
    "[表記:かな]": STYLE_KANA,
    "formal": STYLE_FORMAL,
    "kanji": STYLE_FORMAL,
    "hard": STYLE_FORMAL,
    "硬め": STYLE_FORMAL,
    "漢字": STYLE_FORMAL,
    "表記:硬め": STYLE_FORMAL,
    "[表記:硬め]": STYLE_FORMAL,
}


def normalize_style_prefix(style: str | None) -> str:
    """Normalize a style name, alias, or arbitrary custom prefix tag.

    - ``None``, ``""``, ``"none"``, ``"default"`` -> ``""`` (untagged neutral mode).
    - Built-in aliases (``"standard"`` / ``"標準"``, ``"kana"`` / ``"かな"``,
      ``"formal"`` / ``"硬め"``) -> canonical ``[表記:...]`` prefix.
    - Any custom bracketed tag (e.g. ``"[分野:IT]"`` or ``"[表記:かな][分野:IT]"``)
      is preserved verbatim for forward compatibility.
    - Any other non-empty plain label (e.g. ``"分野:IT"``) is wrapped in ``[...]``.
    """
    if style is None:
        return STYLE_NONE
    cleaned = style.strip()
    if not cleaned:
        return STYLE_NONE
    lowered = cleaned.lower()
    if lowered in STYLE_ALIASES:
        return STYLE_ALIASES[lowered]
    if cleaned in STYLE_ALIASES:
        return STYLE_ALIASES[cleaned]
    if cleaned.startswith(("[", "【", "<")) and cleaned.endswith(("]", "】", ">")):
        return cleaned
    return f"[{cleaned}]"


@dataclass(frozen=True)
class OrthographyRule:
    """Single orthography equivalence rule mapping across the 3 built-in styles.

    Attributes:
        rule_id: Unique rule identifier (used for balanced per-rule sampling).
        tier: Category name (``tier1_func``, ``tier2_adj``, ``tier4_kata``, ``tier5_okuri``).
        kana: Surface form preferred under ``[表記:かな]``.
        standard: Surface form preferred under ``[表記:標準]``.
        formal: Surface form preferred under ``[表記:硬め]``.
        no_adjacent_kanji: When True, skip matches where the matched span is
            immediately preceded or followed by a CJK ideograph (protects kanji
            compounds such as ``事柄``, ``物語``, ``住所``, ``時間``).
        require_prev_chars: Optional regex character class/pattern that must match
            immediately before the target (including end of ``left`` when at index 0),
            used to protect grammatical boundaries (e.g., adjective ``無い`` vs
            verbal negation ``食べない``).
    """

    rule_id: str
    tier: str
    kana: str
    standard: str
    formal: str
    no_adjacent_kanji: bool = False
    require_prev_re: str | None = None

    def form_for_style(self, style_prefix: str) -> str:
        norm = normalize_style_prefix(style_prefix)
        if norm == STYLE_KANA:
            return self.kana
        if norm == STYLE_FORMAL:
            return self.formal
        return self.standard

    def distinct_forms(self) -> tuple[str, ...]:
        seen: list[str] = []
        for form in (self.kana, self.standard, self.formal):
            if form not in seen:
                seen.append(form)
        return tuple(seen)


_KANJI_RE = re.compile(r"[\u4e00-\u9fff々]")

# Preceding context where 無い/無く/無し is a standalone adjective/noun rather than verbal negation.
_NAI_PREV_RE = r"(?:^|[がはもので、。！？「（\s]|じゃ|では|しか|全く|まったく|関係|意味|問題|仕方|興味|時間|お金|気|無理|間違い|申し訳|容赦|遠慮|躊躇|関係|必要)$"

ORTHOGRAPHY_RULES: tuple[OrthographyRule, ...] = (
    # ------------------------------------------------------------------
    # Tier 1: Formal nouns, auxiliary verbs, adverbs & conjunctions
    #         かな=ひらがな, 標準=ひらがな, 硬め=漢字
    # ------------------------------------------------------------------
    OrthographyRule("koto", "tier1_func", "こと", "こと", "事", no_adjacent_kanji=True),
    OrthographyRule("mono", "tier1_func", "もの", "もの", "物", no_adjacent_kanji=True),
    OrthographyRule("tame", "tier1_func", "ため", "ため", "為", no_adjacent_kanji=True),
    OrthographyRule("tokoro", "tier1_func", "ところ", "ところ", "所", no_adjacent_kanji=True),
    OrthographyRule("wake", "tier1_func", "わけ", "わけ", "訳", no_adjacent_kanji=True),
    OrthographyRule("hodo", "tier1_func", "ほど", "ほど", "程", no_adjacent_kanji=True),
    OrthographyRule("dekiru", "tier1_func", "できる", "できる", "出来る"),
    OrthographyRule("dekita", "tier1_func", "できた", "できた", "出来た"),
    OrthographyRule("dekite", "tier1_func", "できて", "できて", "出来て"),
    OrthographyRule("dekinai", "tier1_func", "できない", "できない", "出来ない"),
    OrthographyRule("dekimasu", "tier1_func", "できます", "できます", "出来ます"),
    OrthographyRule("dekimashita", "tier1_func", "できました", "できました", "出来ました"),
    OrthographyRule("dekimasen", "tier1_func", "できません", "できません", "出来ません"),
    OrthographyRule("dekireba", "tier1_func", "できれば", "できれば", "出来れば"),
    OrthographyRule("kudasai", "tier1_func", "ください", "ください", "下さい"),
    OrthographyRule("itadaku", "tier1_func", "いただく", "いただく", "頂く"),
    OrthographyRule("itadaki", "tier1_func", "いただき", "いただき", "頂き"),
    OrthographyRule("itadaita", "tier1_func", "いただいた", "いただいた", "頂いた"),
    OrthographyRule("itadaite", "tier1_func", "いただいて", "いただいて", "頂いて"),
    OrthographyRule("morau", "tier1_func", "もらう", "もらう", "貰う"),
    OrthographyRule("moratta", "tier1_func", "もらった", "もらった", "貰った"),
    OrthographyRule("moratte", "tier1_func", "もらって", "もらって", "貰って"),
    OrthographyRule("moraeru", "tier1_func", "もらえる", "もらえる", "貰える"),
    OrthographyRule("hoshii", "tier1_func", "ほしい", "ほしい", "欲しい"),
    OrthographyRule("hoshiku", "tier1_func", "ほしく", "ほしく", "欲しく"),
    OrthographyRule("nai", "tier1_func", "ない", "ない", "無い", require_prev_re=_NAI_PREV_RE),
    OrthographyRule("naku", "tier1_func", "なく", "なく", "無く", require_prev_re=_NAI_PREV_RE),
    OrthographyRule("nashi", "tier1_func", "なし", "なし", "無し", no_adjacent_kanji=True),
    OrthographyRule("temiru", "tier1_func", "てみる", "てみる", "て見る"),
    OrthographyRule("temita", "tier1_func", "てみた", "てみた", "て見た"),
    OrthographyRule("temite", "tier1_func", "てみて", "てみて", "て見て"),
    OrthographyRule("teiku", "tier1_func", "ていく", "ていく", "て行く"),
    OrthographyRule("teitta", "tier1_func", "ていった", "ていった", "て行った"),
    OrthographyRule("tekuru", "tier1_func", "てくる", "てくる", "て来る"),
    OrthographyRule("tekita", "tier1_func", "てきた", "てきた", "て来た"),
    OrthographyRule("teoku", "tier1_func", "ておく", "ておく", "て置く"),
    OrthographyRule("teoita", "tier1_func", "ておいた", "ておいた", "て置いた"),
    OrthographyRule("teshimau", "tier1_func", "てしまう", "てしまう", "て仕舞う"),
    OrthographyRule("teiru", "tier1_func", "ている", "ている", "て居る"),
    OrthographyRule("subete", "tier1_func", "すべて", "すべて", "全て"),
    OrthographyRule("sudeni", "tier1_func", "すでに", "すでに", "既に"),
    OrthographyRule("zehi", "tier1_func", "ぜひ", "ぜひ", "是非"),
    OrthographyRule("sarani", "tier1_func", "さらに", "さらに", "更に"),
    OrthographyRule("hotondo", "tier1_func", "ほとんど", "ほとんど", "殆ど"),
    OrthographyRule("mattaku", "tier1_func", "まったく", "まったく", "全く"),
    OrthographyRule("tabun", "tier1_func", "たぶん", "たぶん", "多分"),
    OrthographyRule("umaku", "tier1_func", "うまく", "うまく", "上手く"),
    OrthographyRule("arigatou", "tier1_func", "ありがとう", "ありがとう", "有難う"),
    OrthographyRule("yoroshiku", "tier1_func", "よろしく", "よろしく", "宜しく"),
    OrthographyRule("oyobi", "tier1_func", "および", "および", "及び"),
    OrthographyRule("tadashi", "tier1_func", "ただし", "ただし", "但し"),
    OrthographyRule("youyaku", "tier1_func", "ようやく", "ようやく", "漸く"),
    # ------------------------------------------------------------------
    # Tier 2: Common adjectives, soft verbs & greetings
    #         かな=ひらがな, 標準=常用漢字, 硬め=漢字
    # ------------------------------------------------------------------
    OrthographyRule("ii", "tier2_adj", "いい", "良い", "良い"),
    OrthographyRule("yoku", "tier2_adj", "よく", "良く", "良く"),
    OrthographyRule("wakaru", "tier2_adj", "わかる", "分かる", "分かる"),
    OrthographyRule("wakatta", "tier2_adj", "わかった", "分かった", "分かった"),
    OrthographyRule("wakari", "tier2_adj", "わかり", "分かり", "分かり"),
    OrthographyRule("kirei", "tier2_adj", "きれい", "綺麗", "綺麗"),
    OrthographyRule("oishii", "tier2_adj", "おいしい", "美味しい", "美味しい"),
    OrthographyRule("kawaii", "tier2_adj", "かわいい", "可愛い", "可愛い"),
    OrthographyRule("sugoi", "tier2_adj", "すごい", "凄い", "凄い"),
    OrthographyRule("ureshii", "tier2_adj", "うれしい", "嬉しい", "嬉しい"),
    OrthographyRule("tanoshii", "tier2_adj", "たのしい", "楽しい", "楽しい"),
    OrthographyRule("yasashii", "tier2_adj", "やさしい", "優しい", "優しい"),
    OrthographyRule("muzukashii", "tier2_adj", "むずかしい", "難しい", "難しい"),
    OrthographyRule("omoshiroi", "tier2_adj", "おもしろい", "面白い", "面白い"),
    OrthographyRule("taihen", "tier2_adj", "たいへん", "大変", "大変"),
    OrthographyRule("daijoubu", "tier2_adj", "だいじょうぶ", "大丈夫", "大丈夫"),
    OrthographyRule("onegai", "tier2_adj", "おねがい", "お願い", "お願い"),
    OrthographyRule("aisatsu", "tier2_adj", "あいさつ", "挨拶", "挨拶"),
    OrthographyRule("osusume", "tier2_adj", "おすすめ", "お勧め", "お勧め"),
    # ------------------------------------------------------------------
    # Tier 4: Katakana vs rare kanji everyday words
    #         かな=カタカナ/かな, 標準=カタカナ, 硬め=漢字
    # ------------------------------------------------------------------
    OrthographyRule("kaban", "tier4_kata", "カバン", "カバン", "鞄"),
    OrthographyRule("hige", "tier4_kata", "ヒゲ", "ヒゲ", "髭"),
    OrthographyRule("dame", "tier4_kata", "ダメ", "ダメ", "駄目"),
    OrthographyRule("megane", "tier4_kata", "メガネ", "メガネ", "眼鏡"),
    OrthographyRule("uso", "tier4_kata", "ウソ", "ウソ", "嘘"),
    OrthographyRule("uwasa", "tier4_kata", "ウワサ", "ウワサ", "噂"),
    OrthographyRule("mazui", "tier4_kata", "マズい", "まずい", "不味い"),
    OrthographyRule("tabako", "tier4_kata", "タバコ", "タバコ", "煙草"),
    OrthographyRule("koohii", "tier4_kata", "コーヒー", "コーヒー", "珈琲"),
    # ------------------------------------------------------------------
    # Tier 5: Okurigana / mixed kana-kanji standardization
    #         かな=ひらがな寄り, 標準=標準送り仮名, 硬め=漢字本則
    # ------------------------------------------------------------------
    OrthographyRule("katazukeru", "tier5_okuri", "片づける", "片付ける", "片付ける"),
    OrthographyRule("katazuke", "tier5_okuri", "片づけ", "片付け", "片付け"),
    OrthographyRule("sukima", "tier5_okuri", "すき間", "隙間", "隙間"),
    OrthographyRule("tsumekiri", "tier5_okuri", "爪きり", "爪切り", "爪切り"),
    OrthographyRule("oritatamu", "tier5_okuri", "折りたたむ", "折りたたむ", "折り畳む"),
    OrthographyRule("oritatande", "tier5_okuri", "折りたたんで", "折りたたんで", "折り畳んで"),
    OrthographyRule("wakariyasui", "tier5_okuri", "わかりやすい", "分かりやすい", "分かりやすい"),
    OrthographyRule("wakariyasuku", "tier5_okuri", "わかりやすく", "分かりやすく", "分かりやすく"),
    OrthographyRule("wakarinikui", "tier5_okuri", "わかりにくい", "分かりにくい", "分かりにくい"),
    OrthographyRule("kumiawase", "tier5_okuri", "組み合わせ", "組み合わせ", "組合せ"),
    OrthographyRule("torikumi", "tier5_okuri", "取り組み", "取り組み", "取組"),
    OrthographyRule("toiawase", "tier5_okuri", "問い合わせ", "問い合わせ", "問合せ"),
    OrthographyRule("tetsuzuki", "tier5_okuri", "手続き", "手続き", "手続"),
    OrthographyRule("moushikomi", "tier5_okuri", "申し込み", "申し込み", "申込"),
    OrthographyRule("toriatsukai", "tier5_okuri", "取り扱い", "取り扱い", "取扱"),
    OrthographyRule("uchiawase", "tier5_okuri", "打ち合わせ", "打ち合わせ", "打合せ"),
)

# Tier 3: Arabic vs Kanji numerals with explicit measurement/unit counters.
# Excludes idiomatic kanji compounds (一人/二人/一日/一時/一番/一度/一部/一般/一緒).
_NUMERAL_COUNTERS = (
    r"台|週間|か月|ヶ月|カ月|箇月|年間|年|時間|分間|分|秒|回目|回|個|本|枚|冊|件|社|名|円|ドル|万円|万|億|度|階|歳|才|割|軒|匹|頭|羽|杯|袋|箱|足|着|曲|話|章|ページ|km|cm|mm|kg|%"
)
_ARABIC_TO_KANJI_SINGLE = {
    "1": "一",
    "2": "二",
    "3": "三",
    "4": "四",
    "5": "五",
    "6": "六",
    "7": "七",
    "8": "八",
    "9": "九",
    "10": "十",
}
_KANJI_TO_ARABIC_SINGLE = {v: k for k, v in _ARABIC_TO_KANJI_SINGLE.items()}

_ARABIC_NUM_RE = re.compile(rf"(?<![0-9])(10|[1-9])({_NUMERAL_COUNTERS})")
_KANJI_NUM_RE = re.compile(rf"(?<![〇一二三四五六七八九十百千万億])([一二三四五六七八九十])({_NUMERAL_COUNTERS})")


def _is_boundary_safe(
    text: str,
    start: int,
    end: int,
    left: str,
    right: str,
    *,
    no_adjacent_kanji: bool,
    require_prev_re: str | None,
) -> bool:
    if no_adjacent_kanji:
        prev_ch = text[start - 1] if start > 0 else (left[-1] if left else "")
        next_ch = text[end] if end < len(text) else (right[0] if right else "")
        if prev_ch and _KANJI_RE.match(prev_ch):
            return False
        if next_ch and _KANJI_RE.match(next_ch):
            return False
    if require_prev_re is not None:
        prefix_ctx = (left[-8:] if left else "") + text[:start]
        if not re.search(require_prev_re, prefix_ctx):
            return False
    return True


@dataclass(frozen=True)
class MatchedOrthographyGroup:
    """Orthography variants discovered inside a single real candidate list."""

    rule_id: str
    tier: str
    style_to_cand_idx: dict[str, int]


@dataclass(frozen=True)
class CanonicalOrthographyGroup:
    """Multi-rule canonical orthography mapping anchored on ``candidates[gold_index]``.

    Unlike single-rule matching, every style form in ``style_to_cand_idx`` applies ALL
    matching orthography rules simultaneously, eliminating contradictory labels when
    multiple style-sensitive words co-occur in the same candidate.
    """

    rule_ids: tuple[str, ...]
    tiers: tuple[str, ...]
    style_to_cand_idx: dict[str, int]
    all_variant_indices: frozenset[int]


# Pre-index all lexical rule forms longest-first for greedy non-overlapping canonicalization.
_LEXICAL_FORM_ENTRIES: tuple[tuple[str, OrthographyRule], ...] = tuple(
    sorted(
        ((form, rule) for rule in ORTHOGRAPHY_RULES for form in rule.distinct_forms()),
        key=lambda item: (-len(item[0]), item[1].rule_id),
    )
)

# High-signal style markers used to detect Style-Bait traps where a semantically wrong
# candidate happens to contain a surface preferred by a style prefix.
_STYLE_BAIT_MARKERS: dict[str, tuple[str, ...]] = {
    STYLE_FORMAL: (
        "下さい",
        "頂く",
        "頂き",
        "頂い",
        "貰う",
        "貰っ",
        "出来る",
        "出来て",
        "出来た",
        "出来ない",
        "無い",
        "無く",
        "無し",
        "良い",
        "良く",
        "事",
        "物",
        "為",
        "所",
        "全て",
        "既に",
        "是非",
        "多分",
        "珈琲",
        "鞄",
        "髭",
        "駄目",
    ),
    STYLE_STANDARD: (
        "なくなった",
        "なく",
        "ない",
        "こと",
        "もの",
        "ため",
        "できる",
        "ください",
        "いただく",
        "2台",
        "3重",
        "1本",
        "2週間",
        "カバン",
        "コーヒー",
    ),
    STYLE_KANA: (
        "なくなった",
        "いい",
        "よく",
        "わかる",
        "おいしい",
        "きれい",
        "かわいい",
        "すごい",
        "うれしい",
        "たのしい",
        "おねがい",
        "あいさつ",
        "ない",
        "こと",
        "もの",
        "できる",
        "ください",
        "2台",
        "3重",
    ),
}


def canonicalize_text_for_style(
    text: str,
    left: str,
    right: str,
    style_prefix: str,
) -> tuple[str, list[tuple[str, str]]]:
    """Apply ALL boundary-safe orthography rules simultaneously to ``text``.

    Returns ``(canonical_text, matched_rules)`` where each item in ``matched_rules`` is
    ``(rule_id, tier)``. Uses non-overlapping longest-first span matching so nested rules
    (e.g. ``片付ける`` vs ``片付け``, ``分かりやすい`` vs ``分かり``) never conflict.
    """
    norm_style = normalize_style_prefix(style_prefix)
    if not norm_style or not text:
        return text, []

    spans: list[tuple[int, int, str, str, str]] = []  # (start, end, replacement, rule_id, tier)
    occupied = [False] * len(text)

    # 1. Lexical / okurigana / katakana rules (longest-first).
    for form, rule in _LEXICAL_FORM_ENTRIES:
        search_from = 0
        flen = len(form)
        while search_from <= len(text) - flen:
            pos = text.find(form, search_from)
            if pos < 0:
                break
            search_from = pos + 1
            if any(occupied[pos : pos + flen]):
                continue
            if not _is_boundary_safe(
                text,
                pos,
                pos + flen,
                left,
                right,
                no_adjacent_kanji=rule.no_adjacent_kanji,
                require_prev_re=rule.require_prev_re,
            ):
                continue
            desired = rule.form_for_style(norm_style)
            spans.append((pos, pos + flen, desired, rule.rule_id, rule.tier))
            for idx in range(pos, pos + flen):
                occupied[idx] = True

    # 2. Tier 3: Arabic <-> Kanji numerals with unit counters.
    for m in _ARABIC_NUM_RE.finditer(text):
        if m.group(1) == "1" and m.group(2) == "度":
            continue
        s_idx, e_idx = m.start(1), m.end(1)
        if any(occupied[s_idx:e_idx]):
            continue
        if norm_style == STYLE_FORMAL:
            repl = _ARABIC_TO_KANJI_SINGLE.get(m.group(1), m.group(1))
        else:
            repl = m.group(1)
        spans.append((s_idx, e_idx, repl, "numeral_unit", "tier3_num"))
        for idx in range(s_idx, e_idx):
            occupied[idx] = True

    for m in _KANJI_NUM_RE.finditer(text):
        if m.group(1) == "一" and m.group(2) == "度":
            continue
        s_idx, e_idx = m.start(1), m.end(1)
        if any(occupied[s_idx:e_idx]):
            continue
        if norm_style == STYLE_FORMAL:
            repl = m.group(1)
        else:
            repl = _KANJI_TO_ARABIC_SINGLE.get(m.group(1), m.group(1))
        spans.append((s_idx, e_idx, repl, "numeral_unit", "tier3_num"))
        for idx in range(s_idx, e_idx):
            occupied[idx] = True

    if not spans:
        return text, []

    spans.sort(key=lambda item: item[0])
    out_parts: list[str] = []
    matched_rules: list[tuple[str, str]] = []
    cursor = 0
    for s_idx, e_idx, repl, rule_id, tier in spans:
        out_parts.append(text[cursor:s_idx])
        out_parts.append(repl)
        matched_rules.append((rule_id, tier))
        cursor = e_idx
    out_parts.append(text[cursor:])
    return "".join(out_parts), matched_rules


def find_canonical_orthography_group(
    left: str,
    right: str,
    candidates: list[str],
    gold_index: int,
) -> CanonicalOrthographyGroup | None:
    """Find a conflict-free multi-rule orthography group inside ``candidates``.

    Only includes a style ``S`` if the FULLY canonicalized form ``canon(gold, S)``
    actually appears in ``candidates``. Returns ``None`` unless at least two styles map
    to distinct candidate indices.
    """
    if not (0 <= gold_index < len(candidates)):
        return None
    gold = candidates[gold_index]
    cand_to_idx = {cand: idx for idx, cand in enumerate(candidates)}

    style_to_idx: dict[str, int] = {}
    rule_ids_seen: list[str] = []
    tiers_seen: list[str] = []
    canon_forms: set[str] = {gold}

    for style in BUILTIN_STYLE_PREFIXES:
        canon_text, rules = canonicalize_text_for_style(gold, left, right, style)
        canon_forms.add(canon_text)
        for rid, tier in rules:
            if rid not in rule_ids_seen:
                rule_ids_seen.append(rid)
            if tier not in tiers_seen:
                tiers_seen.append(tier)
        if canon_text in cand_to_idx:
            style_to_idx[style] = cand_to_idx[canon_text]

    if len(set(style_to_idx.values())) < 2:
        return None

    # Also collect any intermediate single-rule variants present in candidates so the
    # margin-capped trainer treats all semantically equivalent spellings as orthography alts
    # rather than false semantic negatives.
    variant_indices: set[int] = {gold_index, *style_to_idx.values()}
    for single in find_orthography_matches(left, right, candidates, gold_index):
        variant_indices.update(single.style_to_cand_idx.values())

    return CanonicalOrthographyGroup(
        rule_ids=tuple(rule_ids_seen),
        tiers=tuple(tiers_seen),
        style_to_cand_idx=style_to_idx,
        all_variant_indices=frozenset(variant_indices),
    )


_HIRAGANA_ONLY_RE = re.compile(r"^[\u3041-\u3096ー]+$")


def _is_unruled_kanji_to_kana_bait(gold: str, cand: str) -> bool:
    """Return True when ``gold`` contains kanji (e.g. content verb/noun like ``言った``, ``拭く``,
    ``着る``, ``行く``) and ``cand`` is a pure-hiragana form that is NOT a valid Tier 1–5
    orthography variant. Protects IME content verbs from being downgraded to hiragana under
    ``[表記:標準]``.
    """
    if not gold or not cand or gold == cand:
        return False
    if not _KANJI_RE.search(gold):
        return False
    if not _HIRAGANA_ONLY_RE.match(cand):
        return False
    # Ignore very short 1-char kana or long multi-clause hiragana echoes (>10 chars).
    return 2 <= len(cand) <= 10


def find_style_bait_styles(
    left: str,
    right: str,
    candidates: list[str],
    gold_index: int,
) -> list[str]:
    """Detect styles where a semantically WRONG candidate acts as a Style-Bait trap.

    Example: ``gold="回答してください"`` while ``candidates`` contains ``"解凍して下さい"``
    (wrong homophone + ``[表記:硬め]`` marker ``下さい``) without ``"回答して下さい"``, or
    ``gold="亡くなった年まで"`` while ``candidates`` contains ``"なくなった年まで"`` under
    ``[表記:標準]``, or a kanji content verb (``言った`` / ``拭く`` / ``着る``) competing
    against a pure-hiragana candidate (``いった`` / ``ふく`` / ``きる``) under ``[表記:標準]``.
    Teaching the model to keep ``gold`` on these rows enforces ``semantics > orthography style``.
    """
    if not (0 <= gold_index < len(candidates)):
        return []
    gold = candidates[gold_index]
    cand_to_idx = {cand: idx for idx, cand in enumerate(candidates)}

    # Collect indices of semantically-valid orthography variants so we never mistake them
    # for semantic wrong candidates.
    valid_variant_idxs: set[int] = {gold_index}
    for style in BUILTIN_STYLE_PREFIXES:
        canon_text, _ = canonicalize_text_for_style(gold, left, right, style)
        if canon_text in cand_to_idx:
            valid_variant_idxs.add(cand_to_idx[canon_text])
    for single in find_orthography_matches(left, right, candidates, gold_index):
        valid_variant_idxs.update(single.style_to_cand_idx.values())

    trapped_styles: list[str] = []
    for style in BUILTIN_STYLE_PREFIXES:
        canon_text, _ = canonicalize_text_for_style(gold, left, right, style)
        # Only a trap if gold itself MUST win under this style (either gold IS canonical
        # or the canonical variant is missing from candidates).
        if canon_text != gold and canon_text in cand_to_idx:
            continue
        markers = _STYLE_BAIT_MARKERS.get(style, ())
        has_bait = False
        for idx, cand in enumerate(candidates):
            if idx in valid_variant_idxs:
                continue
            for marker in markers:
                if marker in cand and marker not in gold:
                    has_bait = True
                    break
            if not has_bait and style == STYLE_STANDARD and _is_unruled_kanji_to_kana_bait(gold, cand):
                has_bait = True
            if has_bait:
                break
        if has_bait:
            trapped_styles.append(style)
    return trapped_styles


def find_orthography_matches(
    left: str,
    right: str,
    candidates: list[str],
    gold_index: int,
) -> list[MatchedOrthographyGroup]:
    """Find orthography variant groups anchored on ``candidates[gold_index]``.

    Only emits a match when at least TWO distinct style forms (anchored on the true
    gold candidate so semantic meaning and reading are preserved) coexist inside
    ``candidates``.
    """
    if not (0 <= gold_index < len(candidates)):
        return []
    gold = candidates[gold_index]
    cand_to_idx = {cand: idx for idx, cand in enumerate(candidates)}
    matches: list[MatchedOrthographyGroup] = []

    # 1. Explicit lexical/okurigana/katakana rules (Tiers 1, 2, 4, 5).
    for rule in ORTHOGRAPHY_RULES:
        forms = rule.distinct_forms()
        if len(forms) < 2:
            continue
        matched_form: str | None = None
        matched_pos = -1
        for form in forms:
            pos = gold.find(form)
            if pos >= 0 and _is_boundary_safe(
                gold,
                pos,
                pos + len(form),
                left,
                right,
                no_adjacent_kanji=rule.no_adjacent_kanji,
                require_prev_re=rule.require_prev_re,
            ):
                matched_form = form
                matched_pos = pos
                break
        if matched_form is None:
            continue

        style_to_idx: dict[str, int] = {}
        for style in BUILTIN_STYLE_PREFIXES:
            desired_form = rule.form_for_style(style)
            target_cand = (
                gold[:matched_pos] + desired_form + gold[matched_pos + len(matched_form) :]
            )
            if target_cand in cand_to_idx:
                style_to_idx[style] = cand_to_idx[target_cand]

        # Must have at least 2 styles pointing to DIFFERENT candidate indices.
        if len(set(style_to_idx.values())) >= 2:
            matches.append(
                MatchedOrthographyGroup(
                    rule_id=rule.rule_id,
                    tier=rule.tier,
                    style_to_cand_idx=style_to_idx,
                )
            )

    # 2. Tier 3: Arabic <-> Kanji numeral pairs with unit counters.
    m_ar = _ARABIC_NUM_RE.search(gold)
    if m_ar is not None and not (m_ar.group(1) == "1" and m_ar.group(2) == "度"):
        kanji_num = _ARABIC_TO_KANJI_SINGLE.get(m_ar.group(1))
        if kanji_num is not None:
            kanji_cand = gold[: m_ar.start(1)] + kanji_num + gold[m_ar.end(1) :]
            if kanji_cand in cand_to_idx and kanji_cand != gold:
                matches.append(
                    MatchedOrthographyGroup(
                        rule_id="numeral_unit",
                        tier="tier3_num",
                        style_to_cand_idx={
                            STYLE_KANA: gold_index,
                            STYLE_STANDARD: gold_index,
                            STYLE_FORMAL: cand_to_idx[kanji_cand],
                        },
                    )
                )
    else:
        m_kj = _KANJI_NUM_RE.search(gold)
        if m_kj is not None and not (m_kj.group(1) == "一" and m_kj.group(2) == "度"):
            arabic_num = _KANJI_TO_ARABIC_SINGLE.get(m_kj.group(1))
            if arabic_num is not None:
                arabic_cand = gold[: m_kj.start(1)] + arabic_num + gold[m_kj.end(1) :]
                if arabic_cand in cand_to_idx and arabic_cand != gold:
                    matches.append(
                        MatchedOrthographyGroup(
                            rule_id="numeral_unit",
                            tier="tier3_num",
                            style_to_cand_idx={
                                STYLE_KANA: cand_to_idx[arabic_cand],
                                STYLE_STANDARD: cand_to_idx[arabic_cand],
                                STYLE_FORMAL: gold_index,
                            },
                        )
                    )

    return matches
