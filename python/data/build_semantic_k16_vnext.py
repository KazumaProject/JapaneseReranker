"""Build the Nazuna Semantic-K16 vNext 4.5M+ 100%-OSS dataset (Design Final v3).

Implements ALL 17 design-review guarantees:
  1. Hard-asserted official benchmark leak exclusion (AJIMEE v1=200, AJIMEE v2 ALL=628, Anthy=1747).
  2. Document/sentence-level split FIRST (96.0% Train / 2.5% Dev Val / 1.5% Untouched Holdout Val),
     followed by a 15-char substring LeakFilter built from ALL Dev+Holdout full source sentences
     applied across Stage 1.5 AND Stage 2 Train (explicitly including B5 sumire_k16_replay),
     PLUS zero reading overlap across Train / Dev / Holdout for BOTH clean and noisy readings.
  3. Unified 3-dictionary lexical engine (100% OSS):
       - Japanese Wiktionary (kaikki.org/jawiktionary, CC BY-SA 4.0 / GFDL): native modern definitions,
         examples, synonyms, antonyms, and homophone contrasts.
       - JMdict (edrdg.org/JMdict_e.gz, CC BY-SA 4.0): 49k+ homophone readings & 9.6k+ `uk` kana-preferred
         words (filtered to modern non-archaic entries).
       - Japanese WordNet v1.1 (NICT WordNet License): strictly filtered modern definitions & hypernyms
         (zero English-translation fragments or archaic lemmas).
  4. High-purity Japanese prose filtering across FineWeb2-HQ (ODC-By), Wikipedia (CC BY-SA), and
     local OSS corpora (zero SEO spam, zero space-separated noun lists, zero archaic/URL/bullet noise).
  5. Bayes-consistent B3 zero_ctx_short_k16 using a corpus-wide reading->surface prior table
     (w_zero_ctx = 0.0 on B1 & B2; Val zero_ctx is 100% teacher-independent).
  6. Strict B4 hiragana_guard_k16 (JMdict `uk` + auxiliary/function words ONLY; 0.00% furigana/paren noise).
  7. Strict style hygiene (non-B7 rows NEVER get [表記:かな]/[表記:硬め]; STYLE_STANDARD only when
     canonicalize_text_for_style agrees).
  8. Explicit `distill_tier` (1=14B+13B, 2=7B T=1.7, 3=0 CU masked) and `teacher_tier_weight` columns.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import os
import random
import re
import sqlite3
import subprocess
import tempfile
import time
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from python.data.converters.base import is_valid_hiragana_reading, normalize_reading
from python.data.generate_fim import DEFAULT_MIN_LEAK_MATCH_CHARS, LeakFilter
from python.data.generate_v6_generalization import (
    DEFAULT_FLICK_TYPO_PENALTY_RANGE,
    DEFAULT_OMISSION_PENALTY,
    generate_flick_typo_reading,
    strip_kana_modifiers,
)
from python.train.style import (
    STYLE_FORMAL,
    STYLE_KANA,
    STYLE_NONE,
    STYLE_STANDARD,
    canonicalize_text_for_style,
    find_canonical_orthography_group,
    find_style_bait_styles,
)

LOGGER = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Strict Japanese Purity & Anti-Noise Regexes
# ---------------------------------------------------------------------------
_KANJI_RE = re.compile(r"[\u4e00-\u9fff々]")
_HIRAGANA_RE = re.compile(r"[\u3041-\u3096]")
_PURE_HIRAGANA_RE = re.compile(r"^[\u3041-\u3096ー]+$")
_PURE_KATAKANA_RE = re.compile(r"^[\u30a1-\u30f6ー]+$")
_KATAKANA_RE = re.compile(r"[\u30a1-\u30f6ー]")
_JA_CHAR_RE = re.compile(
    r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff\u3005\u30fc\u3001\u3002\uff01\uff1f「」『』（）]"
)
_BAD_SURFACE_RE = re.compile(
    r"[a-zA-Z0-9\s\u3000\[\]{}<>（）()「」『』、。！？!?,.:;/\\|_~`@#$%^&*+=]"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?])\s*")
_WIKI_PAREN_RE = re.compile(r"（[^（）]{1,90}）|\([^()]{1,90}\)")
_MULTI_SPACE_RE = re.compile(r"[ \t\u3000]+")
_URL_EMAIL_RE = re.compile(r"https?://|www\.|@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}|#\S+")
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*・●○■□◆◇▶▷★☆※#>]|\d+[.)．、]\s)")
_REPEAT_SYM_RE = re.compile(r"[=\-*_/~#|]{3,}|[!?！？]{3,}|w{3,}|笑{2,}")
_ARCHAIC_RE = re.compile(
    r"[ゐゑヰヱ]|(?:思ふ|言ふ|云ふ|給ふ|候ふ|てふ|けふ|きのふ|ゐる|ゐた|なりけり|べからず|たるべし|せしむ|ごとし)"
)
_SPAM_KEYWORDS_RE = re.compile(
    r"(?:出会い系|出会い喫茶|バイナリーオプション|アフィリエイト|オンラインカジノ|無料登録|"
    r"クリックはこちら|相互リンク|副業で稼ぐ|エロ動画|アダルト動画|ロマンポルノ|ポルノ動画|"
    r"風俗店|デリヘル|ソープランド|風俗嬢|セフレ|援交|パパ活|"
    r"ショタ|ロリコン|ギャンブル必勝|パチンコ攻略|キャッシング|カードローン審査|"
    r"SEO対策|被リンク|まとめサイト|無断転載禁止|Copyright|All Rights Reserved|"
    r"プライバシーポリシー|特定商取引法|お問い合わせフォーム|ホーム\s*[>＞]\s*)"
)
_CITE_BRACKET_RE = re.compile(r"\[(?:\d+|要出典|注\s*\d+|リンク切れ|疑問点|誰\?)\]")
_WIKT_LEADING_READING_RE = re.compile(r"^[（(][\u3041-\u3096\u30a1-\u30f6ー・、\s]{1,16}[）)]\s*")
_FUNC_PARTICLES_RE = re.compile(r"(?:は|が|を|に|で|と|の|も|へ|から|まで|より|て|た|だ|です|ます)")
_END_PUNCT_RE = re.compile(r"[。！？!?」』）]$")

# Wikipedia exclusions: biographies, songs, albums, stations, schools, disambig/lists
_WIKI_BIO_OR_MEDIA_RE = re.compile(
    r"(?:（\s*\d{4}年|\(\s*\d{4}年|日本の(?:俳優|女優|声優|歌手|アイドル|タレント|モデル|政治家|"
    r"実業家|実業|小説家|漫画家|作家|アナウンサー|お笑い|プロ野球|サッカー選手|バスケットボール|"
    r"陸上競技|競泳|格闘家|力士|棋士|将棋|囲碁|演出家|映画監督|作曲家|作詞家|ミュージシャン|"
    r"シンガーソングライター|AV女優|グラビア|YouTuber|VTuber|研究者|学者)|"
    r"の(?:シングル|楽曲|アルバム|ベストアルバム|ミニアルバム|スタジオ・アルバム|配信限定|"
    r"テレビドラマ|テレビアニメ|映画作品|ライトノベル|漫画作品|ゲームソフト|登場人物|"
    r"公立小学校|公立中学校|市立小学校|市立中学校|県立高等学校|高等学校|小学校|中学校)|"
    r"にある(?:駅|インターチェンジ|サービスエリア|パーキングエリア|道の駅|城|神社|寺院|古墳)|"
    r"に存在する駅|の駅である|の鉄道駅|に生まれた|出身の(?:元)?(?:プロ|サッカー|野球|俳優|歌手)|"
    r"は、日本の(?:男性|女性|元)?(?:俳優|歌手|声優|タレント|政治家|選手))"
)

# Wiktionary meta-gloss / archaic exclusions
_WIKT_META_GLOSS_RE = re.compile(
    r"(?:の漢字表記|の別表記|の異体字|の旧字体|の新字体|の当て字|の略[。]?$|の略称|"
    r"の誤記|の誤用|の俗称|の古語|の雅称|の別名|の別称|"
    r"を参照|を見よ|→|⇒|に同じ|と同じ。?$|の活用形|の連用形|の未然形|の終止形|"
    r"の連体形|の仮定形|の命令形|の過去形|の丁寧語|の尊敬語|の謙譲語|の言い換え|"
    r"^[\u3041-\u3096ー]+の表記|^「.+」の(?:こと|意)。?$)"
)
_WIKT_BAD_TAGS = frozenset(
    {
        "archaic",
        "obsolete",
        "historical",
        "dated",
        "rare",
        "vulgar",
        "derogatory",
        "slang",
        "dialectal",
        "古語",
        "廃語",
        "文語",
        "歴史的仮名遣い",
        "俗語",
        "方言",
        "卑語",
    }
)

# WordNet dangling English-translation fragment endings
_WN_BAD_END_RE = re.compile(
    r"(?:的な|の|を|に|が|は|で|と|や|へ|から|まで|より|および|または|あるいは|かつ|、|"
    r"であるような|に関する|における|としての|による|に対する|について|のための|"
    r"される|された|られる|られた|する|した|ている|ていた|できる|できない|(?<!で)ある|ない|いる|いない|よい|悪い)$"
)
_WN_GOOD_NOUN_END_RE = re.compile(
    r"(?:こと|もの|人|者|状態|場所|行為|装置|機械|器具|道具|組織|機関|団体|現象|作用|性質|"
    r"関係|能力|方法|手法|部分|種類|種別|疾患|病気|症状|物質|化合物|元素|器官|部位|動物|"
    r"植物|生物|言語|概念|感情|行動|活動|時期|期間|時間|空間|位置|方向|距離|量|値|数|単位|"
    r"程度|結果|原因|過程|仕組み|構造|特徴|効果|目的|意味|役割|分野|学問|技術|芸術|文化|"
    r"制度|規則|法律|権利|義務|責任|色|音|味|形|大きさ|重さ|速さ|強さ|高さ|深さ|広さ|長さ|"
    r"作品|記録|文書|情報|計画|方針|基準|条件|要素|成分|材料|資源|製品|商品|施設|建物|地域|"
    r"都市|国家|社会|集団|階級|職業|地位|称号|名称|記号|文字|表現|言葉|発言|意見|考え|知識|"
    r"経験|記憶|感覚|意識|態度|性格|習慣|傾向|変化|動き|流れ|力|エネルギー|光|熱|波|場|線|面|点)$"
)

# Furigana / reading-gloss context guards for B4 hiragana_guard_k16
_FURIGANA_LEFT_END_RE = re.compile(r"[（(\[［《【「『・：:＝=]\s*$")
_FURIGANA_RIGHT_START_RE = re.compile(
    r"^\s*(?:[）)\]］》】]|、\s*[）)]|と読|とよ|の読|読み方|よみかた|と表記|と書く|とかく)"
)

# Core auxiliary verbs, functional words, and high-frequency kana-preferred expressions
AUX_FUNC_HIRAGANA: frozenset[str] = frozenset(
    {
        "こと",
        "もの",
        "とき",
        "ため",
        "ところ",
        "わけ",
        "はず",
        "ほど",
        "まま",
        "うち",
        "うえ",
        "なか",
        "あと",
        "ほか",
        "すべて",
        "ほとんど",
        "さまざま",
        "いろいろ",
        "なかなか",
        "ますます",
        "ますます",
        "すでに",
        "さらに",
        "なお",
        "また",
        "および",
        "ならびに",
        "または",
        "あるいは",
        "しかし",
        "ただし",
        "つまり",
        "すなわち",
        "なぜ",
        "いつ",
        "どこ",
        "だれ",
        "なに",
        "どう",
        "こう",
        "そう",
        "ああ",
        "この",
        "その",
        "あの",
        "どの",
        "ここ",
        "そこ",
        "あそこ",
        "これ",
        "それ",
        "あれ",
        "どれ",
        "ください",
        "くださる",
        "いただく",
        "いただき",
        "いただいた",
        "いただいて",
        "いたします",
        "いたし",
        "いたす",
        "できる",
        "でき",
        "できた",
        "できて",
        "できます",
        "わかる",
        "わかり",
        "わかった",
        "わかって",
        "わかります",
        "ほしい",
        "ほしく",
        "ありがとう",
        "ございます",
        "おはよう",
        "こんにちは",
        "よろしく",
        "すみません",
        "ごめん",
        "おすすめ",
        "あわせて",
        "あらかじめ",
        "あらためて",
        "いきなり",
        "いよいよ",
        "おそらく",
        "かならず",
        "きわめて",
        "こうして",
        "ことごとく",
        "ごらん",
        "さまざま",
        "しばらく",
        "すくなくとも",
        "せっかく",
        "ぜひ",
        "ぜんぜん",
        "たいへん",
        "たくさん",
        "たとえば",
        "ちなみに",
        "ちょうど",
        "ついに",
        "つづけて",
        "とても",
        "とにかく",
        "ともかく",
        "なおさら",
        "なかなか",
        "なるほど",
        "はっきり",
        "ひじょうに",
        "ふたたび",
        "ほとんど",
        "まったく",
        "まさに",
        "まだ",
        "まるで",
        "みんな",
        "むしろ",
        "もちろん",
        "もっとも",
        "もはや",
        "やはり",
        "やっぱり",
        "ようやく",
        "わざわざ",
        "わずか",
        "わたしたち",
        "わたし",
        "あなた",
        "みんな",
        "みずから",
        "おたがい",
        "たがい",
        "おおきな",
        "ちいさな",
        "よい",
        "よく",
        "いい",
        "いく",
        "みる",
        "くる",
        "おく",
        "しまう",
        "あげる",
        "くれる",
        "もらう",
        "おる",
        "ある",
        "いる",
        "なる",
        "する",
    }
)

# Default local paths
DEFAULT_OFFICIAL_AJIMEE_V1 = Path("/Users/kazuma/JapaneseReranker/benchmarks/ajimee.jsonl")
DEFAULT_OFFICIAL_ANTHY = Path("/Users/kazuma/JapaneseReranker/benchmarks/anthy.jsonl")
DEFAULT_OFFICIAL_AJIMEE_V2_JSON = Path(
    "/Users/kazuma/mixed-ime-eval-artifacts/20261222-raw-lattice/official_ajimee_v2/evaluation_items.json"
)
DEFAULT_WIKTIONARY_GZ = Path("/Users/kazuma/NazunaSandbox/cache/jawiktionary.jsonl.gz")
DEFAULT_JMDICT_GZ = Path("/Users/kazuma/NazunaSandbox/cache/JMdict_e.gz")
DEFAULT_WORDNET_DB = Path("/Users/kazuma/NazunaSandbox/cache/wnjpn.db")
DEFAULT_CORPUS_FILES: tuple[Path, ...] = (
    Path("/Users/kazuma/JapaneseReranker/data/bundle/stage1_lm_corpus_v5.txt"),
    Path("/Users/kazuma/JapaneseReranker/data/bundle/stage1_lm_corpus.txt"),
)
DEFAULT_SUMIRE_K16_FILE = Path(
    "/Users/kazuma/sumire-worktrees/nazuna-v2/artifacts_v4/phase06f/sumire_nbest_344k_k16.jsonl"
)
DEFAULT_KOTLIN_BATCH_SCRIPT = Path("/Users/kazuma/JapaneseReranker/scripts/kotlin_cli_batch.sh")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", text)
    s = _CITE_BRACKET_RE.sub("", s)
    s = _MULTI_SPACE_RE.sub(" ", s.replace("\r", " ").replace("\n", " ")).strip()
    return s


def is_high_purity_ja_sentence(
    text: str,
    *,
    min_chars: int = 14,
    max_chars: int = 220,
    require_end_punct: bool = True,
) -> bool:
    """Strict modern Japanese prose filter (rejects SEO spam, noun lists, URLs, archaic, fragments)."""
    s = _clean_text(text)
    n = len(s)
    if n < min_chars or n > max_chars:
        return False
    if require_end_punct and not _END_PUNCT_RE.search(s):
        return False
    if _URL_EMAIL_RE.search(s) or _BULLET_PREFIX_RE.search(s) or _REPEAT_SYM_RE.search(s):
        return False
    if _SPAM_KEYWORDS_RE.search(s) or _ARCHAIC_RE.search(s):
        return False
    # Reject space-separated SEO keyword lists / breadcrumb lines
    spaces = s.count(" ")
    if spaces >= 4 or (spaces / n) >= 0.08:
        return False
    # Reject unbalanced or bloated parentheses and Japanese quotes
    open_p = s.count("（") + s.count("(")
    close_p = s.count("）") + s.count(")")
    if open_p > 2 or open_p != close_p:
        return False
    if s.count("「") != s.count("」") or s.count("『") != s.count("』"):
        return False
    non_ws = n - spaces
    if non_ws < min_chars:
        return False
    ja_cnt = len(_JA_CHAR_RE.findall(s))
    hira_cnt = len(_HIRAGANA_RE.findall(s))
    kanji_cnt = len(_KANJI_RE.findall(s))
    if (ja_cnt / non_ws) < 0.72:
        return False
    if (hira_cnt / non_ws) < 0.22 or (hira_cnt / non_ws) > 0.88:
        return False
    if (kanji_cnt / non_ws) > 0.60:
        return False
    if len(_FUNC_PARTICLES_RE.findall(s)) < 2:
        return False
    return True


def _split_bucket(key: str) -> str:
    """Deterministic 3-way split: 96.0% train / 2.5% dev_val / 1.5% holdout_val."""
    h = int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=4).digest(), "big") % 1000
    if h < 15:
        return "holdout_val"
    if h < 40:
        return "dev_val"
    return "train"


def build_strict_official_leak_filter(
    *,
    ajimee_v1_path: Path = DEFAULT_OFFICIAL_AJIMEE_V1,
    ajimee_v2_json_path: Path = DEFAULT_OFFICIAL_AJIMEE_V2_JSON,
    anthy_path: Path = DEFAULT_OFFICIAL_ANTHY,
    min_match_chars: int = DEFAULT_MIN_LEAK_MATCH_CHARS,
) -> tuple[LeakFilter, dict[str, int]]:
    """Hard-assert load ALL 3 official benchmarks and build >=15-char LeakFilter (M3 fix)."""
    for label, p in (
        ("AJIMEE v1", ajimee_v1_path),
        ("AJIMEE v2", ajimee_v2_json_path),
        ("Anthy", anthy_path),
    ):
        if not p.is_file():
            raise FileNotFoundError(f"Required official benchmark missing for leak exclusion: {label} ({p})")

    texts: list[str] = []
    counts: dict[str, int] = {}

    # 1. AJIMEE v1 (must be 200)
    n_v1 = 0
    for line in ajimee_v1_path.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        n_v1 += 1
        for k in ("sentence", "left", "right"):
            v = r.get(k)
            if isinstance(v, str) and v.strip():
                texts.append(v.strip())
        for ans in r.get("acceptable_answers") or []:
            if isinstance(ans, str) and ans.strip():
                texts.append(f"{r.get('left', '')}{ans}{r.get('right', '')}")
    assert n_v1 == 200, f"Expected 200 AJIMEE v1 rows, got {n_v1}"
    counts["ajimee_v1_rows"] = n_v1

    # 2. AJIMEE v2 ALL (must be 628)
    raw_v2 = json.loads(ajimee_v2_json_path.read_text("utf-8"))
    items_v2 = raw_v2["items"] if isinstance(raw_v2, dict) and "items" in raw_v2 else raw_v2
    assert len(items_v2) == 628, f"Expected 628 AJIMEE v2 rows, got {len(items_v2)}"
    counts["ajimee_v2_all_rows"] = len(items_v2)
    for it in items_v2:
        lc = str(it.get("left_context") or "")
        rc = str(it.get("right_context") or "")
        if lc:
            texts.append(lc)
        if rc:
            texts.append(rc)
        for key in ("expected_output", "expected_outputs", "acceptable_outputs", "reference"):
            val = it.get(key)
            if isinstance(val, str) and val.strip():
                texts.append(f"{lc}{val.strip()}{rc}")
            elif isinstance(val, list):
                for sub in val:
                    if isinstance(sub, str) and sub.strip():
                        texts.append(f"{lc}{sub.strip()}{rc}")

    # 3. Anthy (must be 1,747)
    n_anthy = 0
    for line in anthy_path.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        n_anthy += 1
        lc = str(r.get("left") or "")
        rc = str(r.get("right") or "")
        for k in ("sentence", "left", "right"):
            v = r.get(k)
            if isinstance(v, str) and v.strip():
                texts.append(v.strip())
        for ans in r.get("acceptable_answers") or []:
            if isinstance(ans, str) and ans.strip():
                texts.append(f"{lc}{ans}{rc}")
    assert n_anthy == 1747, f"Expected 1747 Anthy rows, got {n_anthy}"
    counts["anthy_rows"] = n_anthy
    counts["total_leak_strings"] = len(texts)

    lf = LeakFilter.from_texts(texts, min_match_chars=min_match_chars)
    LOGGER.info("[leak] Hard-asserted official LeakFilter ready: %s", counts)
    return lf, counts


def _morpheme_reading(m: Any) -> str:
    rf = m.reading_form()
    if rf and rf != "*":
        return normalize_reading(rf)
    return normalize_reading(m.surface())


def load_jmdict_lexicon(
    jmdict_gz: Path,
) -> tuple[set[str], dict[str, set[str]], dict[str, set[str]], set[str]]:
    """Parse JMdict_e.gz -> (modern_words, homophone_reading_to_surfaces, uk_reading_to_kanjis, uk_readings)."""
    if not jmdict_gz.is_file():
        raise FileNotFoundError(f"JMdict_e.gz not found: {jmdict_gz}")
    modern_words: set[str] = set()
    rd_to_kanjis: dict[str, set[str]] = defaultdict(set)
    uk_rd_to_kanjis: dict[str, set[str]] = defaultdict(set)
    uk_readings: set[str] = set()

    skip_ke_tags = {"oK", "rK", "iK", "sK", "ateji"}
    skip_misc_sub = ("archaic", "obsolete", "obscure", "rare", "dated", "vulgar", "derogatory")

    with gzip.open(jmdict_gz, "rb") as f:
        root = ET.parse(f).getroot()

    for entry in root.findall("entry"):
        misc_texts = [m.text.lower() for m in entry.findall("sense/misc") if m.text]
        if misc_texts and all(any(bad in mt for bad in skip_misc_sub) for mt in misc_texts):
            continue
        is_uk = any("usually written using kana alone" in mt or mt == "uk" for mt in misc_texts)
        has_loanword = bool(entry.findall("sense/lsource"))
        raw_rebs = [r.text.strip() for r in entry.findall("r_ele/reb") if r.text and r.text.strip()]
        has_katakana_reb = any(_KATAKANA_RE.search(rr) for rr in raw_rebs)
        # Check JMdict frequency/priority tags (ichi1/news1/spec1/gai1/nf01..nf30) for high-quality uk words
        pris = [p.text for p in entry.findall("k_ele/ke_pri") + entry.findall("r_ele/re_pri") if p.text]
        is_common_word = any(
            pr in ("ichi1", "ichi2", "news1", "news2", "spec1", "spec2")
            or (pr.startswith("nf") and pr[2:].isdigit() and int(pr[2:]) <= 30)
            for pr in pris
        )

        rebs = [normalize_reading(rr) for rr in raw_rebs]
        rebs = [r for r in rebs if is_valid_hiragana_reading(r) and 1 <= len(r) <= 10]
        if not rebs:
            continue

        kebs: list[str] = []
        for ke in entry.findall("k_ele"):
            keb_el = ke.find("keb")
            if keb_el is None or not keb_el.text:
                continue
            ke_infs = {inf.text for inf in ke.findall("ke_inf") if inf.text}
            if ke_infs & skip_ke_tags:
                continue
            surf = keb_el.text.strip()
            if surf and not _BAD_SURFACE_RE.search(surf) and 1 <= len(surf) <= 10:
                kebs.append(surf)
                modern_words.add(surf)

        for r in rebs:
            modern_words.add(r)
            # Only admit genuine common Japanese hiragana-preferred words into uk_readings (no katakana loanwords like たばこ/くらぶ, no obscure 2-char hits like やす)
            if is_uk and is_common_word and not has_loanword and not has_katakana_reb and 2 <= len(r) <= 8 and kebs:
                uk_readings.add(r)
                for k in kebs:
                    if _KANJI_RE.search(k):
                        uk_rd_to_kanjis[r].add(k)
            for k in kebs:
                if _KANJI_RE.search(k):
                    rd_to_kanjis[r].add(k)

    homophones = {r: ks for r, ks in rd_to_kanjis.items() if len(ks) >= 2}
    LOGGER.info(
        "[jmdict] modern_words=%d, homophone_readings=%d, uk_readings=%d",
        len(modern_words),
        len(homophones),
        len(uk_readings),
    )
    return modern_words, homophones, dict(uk_rd_to_kanjis), uk_readings


def extract_wiktionary_semantic(
    wiktionary_gz: Path,
    modern_words: set[str],
    official_leak_filter: LeakFilter,
    sudachi_tok: Any,
    split_mode: Any,
    *,
    max_texts: int = 220_000,
) -> tuple[list[str], dict[str, dict[str, str]]]:
    """Extract high-purity modern Japanese definitions, examples, syn/ant, and homophone contrasts."""
    if not wiktionary_gz.is_file():
        raise FileNotFoundError(f"jawiktionary.jsonl.gz not found: {wiktionary_gz}")

    defs_list: list[str] = []
    ex_list: list[str] = []
    rel_list: list[str] = []
    contrast_list: list[str] = []
    seen_texts: set[str] = set()
    reading_to_defs: dict[str, dict[str, str]] = defaultdict(dict)

    cap_defs = int(max_texts * 0.70)
    cap_ex = int(max_texts * 0.12)
    cap_rel = int(max_texts * 0.08)
    cap_contrast = max(1, max_texts - cap_defs - cap_ex - cap_rel)

    def _add(bucket: list[str], cap: int, s: str) -> None:
        if len(bucket) >= cap:
            return
        if s not in seen_texts and not official_leak_filter.is_leaked(s):
            seen_texts.add(s)
            bucket.append(s)

    with gzip.open(wiktionary_gz, "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("lang_code") != "ja":
                continue
            pos = str(rec.get("pos") or "").lower()
            if pos in ("character", "romanization", "symbol", "letter", "punctuation", "affix", "prefix", "suffix"):
                continue
            word = _clean_text(str(rec.get("word") or ""))
            if (
                not word
                or len(word) > 12
                or _BAD_SURFACE_RE.search(word)
                or _ARCHAIC_RE.search(word)
                or _SPAM_KEYWORDS_RE.search(word)
            ):
                continue
            if not _KANJI_RE.search(word) and not _KATAKANA_RE.search(word):
                continue

            # Extract clean Japanese glosses & examples
            senses = rec.get("senses") or []
            word_syns: list[str] = []
            word_ants: list[str] = []
            for item in rec.get("synonyms") or []:
                w = _clean_text(str(item.get("word") or ""))
                if w and w != word and not _BAD_SURFACE_RE.search(w) and len(w) <= 10:
                    word_syns.append(w)
            for item in rec.get("antonyms") or []:
                w = _clean_text(str(item.get("word") or ""))
                if w and w != word and not _BAD_SURFACE_RE.search(w) and len(w) <= 10:
                    word_ants.append(w)

            first_good_gloss = ""
            for s in senses:
                tags = {str(t).lower() for t in (s.get("tags") or [])}
                if tags & _WIKT_BAD_TAGS:
                    continue
                for g in s.get("glosses") or []:
                    gl = _WIKT_LEADING_READING_RE.sub("", _clean_text(str(g))).strip()
                    if not gl or len(gl) < 10 or len(gl) > 110:
                        continue
                    if (
                        _WIKT_META_GLOSS_RE.search(gl)
                        or _ARCHAIC_RE.search(gl)
                        or _URL_EMAIL_RE.search(gl)
                        or _SPAM_KEYWORDS_RE.search(gl)
                    ):
                        continue
                    if not _HIRAGANA_RE.search(gl):
                        continue
                    if gl.count("「") != gl.count("」") or gl.count("（") != gl.count("）"):
                        continue
                    if not gl.endswith(("。", "！", "？")):
                        gl = gl.rstrip("、,.;:") + "。"
                    if not first_good_gloss:
                        first_good_gloss = gl
                    _add(defs_list, cap_defs, f"「{word}」とは、{gl}")

                for ex in s.get("examples") or []:
                    ex_txt = _clean_text(str(ex.get("text") or ""))
                    if (
                        ex_txt
                        and not _WIKT_META_GLOSS_RE.search(ex_txt)
                        and is_high_purity_ja_sentence(ex_txt, min_chars=12, max_chars=160)
                    ):
                        _add(ex_list, cap_ex, ex_txt)

                for item in s.get("synonyms") or []:
                    w = _clean_text(str(item.get("word") or ""))
                    if w and w != word and not _BAD_SURFACE_RE.search(w) and len(w) <= 10:
                        word_syns.append(w)
                for item in s.get("antonyms") or []:
                    w = _clean_text(str(item.get("word") or ""))
                    if w and w != word and not _BAD_SURFACE_RE.search(w) and len(w) <= 10:
                        word_ants.append(w)

            uniq_syns = list(dict.fromkeys(word_syns))[:3]
            uniq_ants = list(dict.fromkeys(word_ants))[:2]
            if uniq_syns and (word in modern_words or first_good_gloss):
                _add(rel_list, cap_rel, f"「{word}」の類義語には「{'」「'.join(uniq_syns)}」がある。")
            if uniq_ants and (word in modern_words or first_good_gloss):
                _add(rel_list, cap_rel, f"「{word}」の対義語は「{'」「'.join(uniq_ants)}」である。")

            # Index for Wiktionary homophone sense contrasts
            if first_good_gloss and _KANJI_RE.search(word) and 1 <= len(word) <= 8:
                morphs = list(sudachi_tok.tokenize(word, split_mode))
                rd = "".join(_morpheme_reading(m) for m in morphs)
                if is_valid_hiragana_reading(rd) and 1 <= len(rd) <= 8:
                    if word not in reading_to_defs[rd]:
                        reading_to_defs[rd][word] = first_good_gloss

    # Synthesize clean Wiktionary homophone sense contrast sentences
    for rd, surf_map in reading_to_defs.items():
        if len(contrast_list) >= cap_contrast:
            break
        if len(surf_map) < 2:
            continue
        items = list(surf_map.items())[:4]
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                s_a, d_a = items[i]
                s_b, d_b = items[j]
                sent = f"「{s_a}」は{d_a}「{s_b}」は{d_b}"
                if len(sent) <= 190:
                    _add(contrast_list, cap_contrast, sent)

    texts = defs_list + ex_list + rel_list + contrast_list
    LOGGER.info(
        "[wiktionary] Extracted %d high-purity semantic texts (defs=%d, ex=%d, rel=%d, contrasts=%d, homophone_readings=%d)",
        len(texts),
        len(defs_list),
        len(ex_list),
        len(rel_list),
        len(contrast_list),
        sum(1 for m in reading_to_defs.values() if len(m) >= 2),
    )
    return texts, dict(reading_to_defs)


def extract_filtered_wordnet_semantic(
    wn_db: Path,
    modern_words: set[str],
    official_leak_filter: LeakFilter,
    sudachi_tok: Any,
    split_mode: Any,
    *,
    max_texts: int = 80_000,
) -> tuple[list[str], dict[str, set[str]]]:
    """Extract strictly filtered modern Japanese WordNet definitions/hypernyms (zero translation fragments)."""
    if not wn_db.is_file():
        raise FileNotFoundError(f"WordNet DB not found: {wn_db}")
    conn = sqlite3.connect(str(wn_db))
    cur = conn.cursor()

    synset_words: dict[str, list[str]] = defaultdict(list)
    surface_to_synsets: dict[str, set[str]] = defaultdict(set)
    for synset, lemma in cur.execute(
        "SELECT s.synset, w.lemma FROM sense s JOIN word w ON s.wordid = w.wordid WHERE w.lang='jpn'"
    ):
        surf = _clean_text(lemma)
        if not surf or len(surf) > 10 or _BAD_SURFACE_RE.search(surf) or _ARCHAIC_RE.search(surf):
            continue
        # Only keep modern active words present in JMdict (eliminates archaic/weird lemmas like お貰)
        if surf not in modern_words:
            continue
        if surf not in synset_words[synset]:
            synset_words[synset].append(surf)
        surface_to_synsets[surf].add(synset)

    synset_defs: dict[str, str] = {}
    for synset, defn in cur.execute("SELECT synset, def FROM synset_def WHERE lang='jpn'"):
        d = _clean_text(defn).rstrip("。.")
        if not (12 <= len(d) <= 95):
            continue
        if (
            _ARCHAIC_RE.search(d)
            or _URL_EMAIL_RE.search(d)
            or _SPAM_KEYWORDS_RE.search(d)
            or not _HIRAGANA_RE.search(d)
        ):
            continue
        # Reject dangling English-translation fragments and require clean nominal definition endings
        if _WN_BAD_END_RE.search(d) or not _WN_GOOD_NOUN_END_RE.search(d):
            continue
        if synset not in synset_defs:
            synset_defs[synset] = d

    hypernyms: dict[str, list[str]] = defaultdict(list)
    for s1, s2 in cur.execute("SELECT synset1, synset2 FROM synlink WHERE link='hype'"):
        hypernyms[s1].append(s2)
    conn.close()

    texts: list[str] = []
    seen: set[str] = set()
    reading_to_entries: dict[str, dict[str, str]] = defaultdict(dict)

    def _add(s: str) -> None:
        if len(texts) >= max_texts:
            return
        if s not in seen and not official_leak_filter.is_leaked(s):
            seen.add(s)
            texts.append(s)

    for synset, lemmas in synset_words.items():
        defn = synset_defs.get(synset, "")
        hype_words: list[str] = []
        for h_syn in hypernyms.get(synset, ()):
            for hw in synset_words.get(h_syn, ()):
                if hw not in lemmas and hw not in hype_words:
                    hype_words.append(hw)
        for lemma in lemmas:
            if defn:
                _add(f"「{lemma}」とは、{defn}。")
                if _KANJI_RE.search(lemma) and 1 <= len(lemma) <= 8:
                    morphs = list(sudachi_tok.tokenize(lemma, split_mode))
                    rd = "".join(_morpheme_reading(m) for m in morphs)
                    if is_valid_hiragana_reading(rd) and 1 <= len(rd) <= 8:
                        if lemma not in reading_to_entries[rd]:
                            reading_to_entries[rd][lemma] = defn
            syns = [w for w in lemmas if w != lemma][:2]
            if syns and hype_words:
                _add(f"「{lemma}」は「{'」「'.join(syns)}」と近い意味で、「{hype_words[0]}」の一種である。")

    for rd, surf_map in reading_to_entries.items():
        if len(surf_map) < 2:
            continue
        items = list(surf_map.items())[:4]
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                s_a, d_a = items[i]
                s_b, d_b = items[j]
                if surface_to_synsets[s_a].isdisjoint(surface_to_synsets[s_b]):
                    _add(f"「{s_a}」は{d_a}。「{s_b}」は{d_b}。")

    LOGGER.info(
        "[wordnet-clean] Extracted %d clean modern WordNet texts, %d surfaces with synsets",
        len(texts),
        len(surface_to_synsets),
    )
    return texts, dict(surface_to_synsets)


def stream_wikipedia_concepts_and_prose(
    max_concept_defs: int,
    max_body_sents: int,
    modern_words: set[str],
    official_leak_filter: LeakFilter,
) -> tuple[list[str], list[str]]:
    """Download & scan Japanese Wikipedia Parquet shards cleanly for concept definitions + clean body prose."""
    if max_concept_defs <= 0 and max_body_sents <= 0:
        return [], []
    from huggingface_hub import hf_hub_download

    LOGGER.info(
        "[wikipedia] Collecting up to %d concept defs + %d clean body sentences from 20231101.ja...",
        max_concept_defs,
        max_body_sents,
    )
    concept_defs: list[str] = []
    body_sents: list[str] = []
    seen_titles: set[str] = set()
    seen_sents: set[bytes] = set()

    with tempfile.TemporaryDirectory(prefix="nazuna_wiki_dl_") as tmp_dl:
        for shard_idx in range(15):
            if len(concept_defs) >= max_concept_defs and len(body_sents) >= max_body_sents:
                break
            rel = f"20231101.ja/train-{shard_idx:05d}-of-00015.parquet"
            local_pf = Path(
                hf_hub_download(
                    repo_id="wikimedia/wikipedia",
                    filename=rel,
                    repo_type="dataset",
                    local_dir=tmp_dl,
                )
            )
            pf = pq.ParquetFile(local_pf)
            for batch in pf.iter_batches(batch_size=2048, columns=["title", "text"]):
                titles = batch.column("title").to_pylist()
                texts_col = batch.column("text").to_pylist()
                for raw_title, raw_text in zip(titles, texts_col):
                    if len(concept_defs) >= max_concept_defs and len(body_sents) >= max_body_sents:
                        break
                    title = _clean_text(str(raw_title or ""))
                    text = str(raw_text or "").strip()
                    if not title or not text or title in seen_titles:
                        continue
                    if (
                        ":" in title
                        or "一覧" in title
                        or "曖昧さ回避" in title
                        or "の登場人物" in title
                        or title.endswith(("駅", "小学校", "中学校", "高等学校", "インターチェンジ"))
                    ):
                        continue
                    seen_titles.add(title)

                    paras = [p.strip() for p in text.split("\n") if p.strip()]
                    if not paras:
                        continue
                    first_para = paras[0]
                    cleaned_lead = _clean_text(_WIKI_PAREN_RE.sub("", first_para))
                    is_bio_or_media = bool(
                        _WIKI_BIO_OR_MEDIA_RE.search(first_para) or _WIKI_BIO_OR_MEDIA_RE.search(cleaned_lead)
                    )

                    if len(concept_defs) < max_concept_defs and not is_bio_or_media:
                        sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned_lead) if s.strip()]
                        if sents:
                            lead = sents[0]
                            if len(sents) >= 2 and len(lead) + len(sents[1]) <= 185:
                                lead = f"{lead}{sents[1]}"
                            if not _WIKI_BIO_OR_MEDIA_RE.search(lead):
                                is_conceptual = (
                                    title in modern_words
                                    or "とは、" in lead
                                    or "の一種" in lead
                                    or "を指す" in lead
                                    or "のこと" in lead
                                    or "である。" in lead
                                )
                                if is_conceptual and is_high_purity_ja_sentence(lead, min_chars=20, max_chars=200):
                                    dg = hashlib.blake2b(lead.encode("utf-8"), digest_size=8).digest()
                                    if dg not in seen_sents and not official_leak_filter.is_leaked(lead):
                                        seen_sents.add(dg)
                                        concept_defs.append(lead)

                    if len(body_sents) < max_body_sents:
                        for para in paras[1:6]:
                            if len(body_sents) >= max_body_sents:
                                break
                            if para.startswith(("==", "*", "#", "|")):
                                continue
                            for s in _SENTENCE_SPLIT_RE.split(_clean_text(para)):
                                s = s.strip()
                                if is_high_purity_ja_sentence(s, min_chars=18, max_chars=190):
                                    dg = hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()
                                    if dg not in seen_sents and not official_leak_filter.is_leaked(s):
                                        seen_sents.add(dg)
                                        body_sents.append(s)
                                        if len(body_sents) >= max_body_sents:
                                            break
            # Delete processed shard immediately to keep temp disk usage minimal (<250 MB)
            local_pf.unlink(missing_ok=True)
            LOGGER.info(
                "[wikipedia] shard %d/15 -> concept_defs=%d/%d, body_sents=%d/%d",
                shard_idx + 1,
                len(concept_defs),
                max_concept_defs,
                len(body_sents),
                max_body_sents,
            )

    LOGGER.info(
        "[wikipedia] Collected %d concept defs + %d clean body sentences",
        len(concept_defs),
        len(body_sents),
    )
    return concept_defs, body_sents


def stream_fineweb2_hq_sentences(
    max_sentences: int,
    official_leak_filter: LeakFilter,
) -> list[str]:
    """Download & scan epfml/FineWeb2-HQ (jpn_Jpan, ODC-By) shards cleanly for high-purity prose."""
    if max_sentences <= 0:
        return []
    from huggingface_hub import hf_hub_download

    LOGGER.info("[fineweb2-hq] Collecting up to %d clean Japanese sentences...", max_sentences)
    out: list[str] = []
    seen: set[bytes] = set()
    with tempfile.TemporaryDirectory(prefix="nazuna_fw_dl_") as tmp_dl:
        for shard_idx in range(12):
            if len(out) >= max_sentences:
                break
            rel = f"jpn_Jpan/000_{shard_idx:05d}.parquet"
            local_pf = Path(
                hf_hub_download(
                    repo_id="epfml/FineWeb2-HQ",
                    filename=rel,
                    repo_type="dataset",
                    local_dir=tmp_dl,
                )
            )
            pf = pq.ParquetFile(local_pf)
            for batch in pf.iter_batches(batch_size=1024, columns=["text"]):
                for raw_text in batch.column("text").to_pylist():
                    if len(out) >= max_sentences:
                        break
                    text = str(raw_text or "")
                    if not text:
                        continue
                    for para in text.split("\n"):
                        para = para.strip()
                        if len(para) < 16:
                            continue
                        for sent in _SENTENCE_SPLIT_RE.split(_clean_text(para)):
                            sent = sent.strip()
                            if not is_high_purity_ja_sentence(sent, min_chars=16, max_chars=190):
                                continue
                            if official_leak_filter.is_leaked(sent):
                                continue
                            dg = hashlib.blake2b(sent.encode("utf-8"), digest_size=8).digest()
                            if dg in seen:
                                continue
                            seen.add(dg)
                            out.append(sent)
                            if len(out) >= max_sentences:
                                break
                        if len(out) >= max_sentences:
                            break
                if len(out) >= max_sentences:
                    break
            local_pf.unlink(missing_ok=True)
            LOGGER.info("[fineweb2-hq] shard %d -> %d/%d clean sentences", shard_idx + 1, len(out), max_sentences)
    LOGGER.info("[fineweb2-hq] Collected %d clean sentences", len(out))
    return out


def _iter_local_oss_sentences(
    corpus_files: Sequence[Path],
    official_leak_filter: LeakFilter,
    max_lines: int,
) -> Iterator[str]:
    """Yield strictly cleansed modern Japanese sentences from local OSS corpora."""
    seen: set[bytes] = set()
    yielded = 0
    for cf in corpus_files:
        if not cf.is_file():
            continue
        with cf.open("r", encoding="utf-8") as fh:
            for raw in fh:
                s = _clean_text(raw)
                if not is_high_purity_ja_sentence(s, min_chars=16, max_chars=190):
                    continue
                if official_leak_filter.is_leaked(s):
                    continue
                dg = hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()
                if dg in seen:
                    continue
                seen.add(dg)
                yield s
                yielded += 1
                if max_lines > 0 and yielded >= max_lines:
                    return


def _batch_convert_readings_k16(
    readings: Sequence[str],
    *,
    kotlin_batch_script: Path = DEFAULT_KOTLIN_BATCH_SCRIPT,
    category: str = "system",
    threads: int = 6,
) -> dict[str, tuple[list[str], list[float]]]:
    """Run Sumire-compatible KotlinBatchConverter (--top-k 16 --with-scores) on unique readings."""
    uniq = sorted({r.strip() for r in readings if r and r.strip()})
    if not uniq:
        return {}
    LOGGER.info("[kotlin-k16] Converting %d unique readings (top_k=16, category=%s)...", len(uniq), category)
    with tempfile.TemporaryDirectory(prefix="nazuna_vnext_k16_") as tmp:
        tmp_dir = Path(tmp)
        in_file = tmp_dir / "readings.txt"
        out_file = tmp_dir / "nbest_k16.jsonl"
        in_file.write_text("\n".join(uniq) + "\n", encoding="utf-8")
        env = dict(os.environ, KOTLIN_DICT_CATEGORY=category)
        cmd = [
            str(kotlin_batch_script),
            "--input",
            str(in_file),
            "--output",
            str(out_file),
            "--top-k",
            "16",
            "--with-scores",
            "--threads",
            str(threads),
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"KotlinBatchConverter failed (rc={res.returncode}):\n{res.stderr[-2000:]}")
        cache: dict[str, tuple[list[str], list[float]]] = {}
        for line in out_file.read_text("utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            rd = str(rec.get("reading", "")).strip()
            raw_cands = rec.get("candidates") or []
            raw_costs = rec.get("costs") or []
            seen_s: set[str] = set()
            surfs: list[str] = []
            costs: list[float] = []
            for i, c in enumerate(raw_cands):
                s = str(c)
                if not s or s in seen_s:
                    continue
                seen_s.add(s)
                surfs.append(s)
                costs.append(float(raw_costs[i]) if i < len(raw_costs) else float(i * 1000))
            if rd and len(surfs) >= 2:
                cache[rd] = (surfs[:16], costs[:16])
    LOGGER.info("[kotlin-k16] Obtained K=16 pools for %d / %d readings", len(cache), len(uniq))
    return cache


def _choose_safe_non_b7_style(
    gold: str,
    left: str,
    right: str,
    rng: random.Random,
) -> str:
    """Strict C3 style hygiene: NEVER attach [表記:かな]/[表記:硬め]; STYLE_STANDARD only if canonicalized."""
    if rng.random() < 0.60:
        return STYLE_NONE
    canon, _ = canonicalize_text_for_style(gold, left, right, STYLE_STANDARD)
    return STYLE_STANDARD if canon == gold else STYLE_NONE


def _clip_non_empty_context(
    left: str,
    right: str,
    rng: random.Random,
    *,
    w_left: float = 0.40,
    w_bidir: float = 0.40,
) -> tuple[str, str]:
    """Always preserve non-empty context (w_zero_ctx = 0.0 for B1/B2 — C2 fix)."""
    lc = left[-64:] if left else ""
    rc = right[:24] if right else ""
    if not lc and not rc:
        return "", ""
    if not lc:
        return "", rc
    if not rc:
        return lc, ""
    u = rng.random()
    if u < w_left:
        return lc, ""
    if u < w_left + w_bidir:
        return lc, rc
    return "", rc


def _write_parquet_shards(
    rows: Sequence[dict[str, Any]],
    out_dir: Path,
    *,
    prefix: str,
    shard_size: int,
) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta: list[dict[str, Any]] = []
    if not rows:
        return meta
    n_shards = (len(rows) + shard_size - 1) // shard_size
    for idx in range(n_shards):
        chunk = rows[idx * shard_size : (idx + 1) * shard_size]
        fp = out_dir / f"{prefix}_{idx:03d}.parquet"
        pq.write_table(pa.Table.from_pylist(list(chunk)), fp, compression="zstd")
        meta.append(
            {
                "file": f"{out_dir.name}/{fp.name}",
                "rows": len(chunk),
                "bytes": fp.stat().st_size,
                "sha256": sha256_file(fp),
            }
        )
    return meta


def build_vnext_dataset(
    *,
    output_dir: Path,
    scale: float = 1.0,
    seed: int = 606,
    wiktionary_gz: Path = DEFAULT_WIKTIONARY_GZ,
    jmdict_gz: Path = DEFAULT_JMDICT_GZ,
    wordnet_db: Path = DEFAULT_WORDNET_DB,
    corpus_files: Sequence[Path] = DEFAULT_CORPUS_FILES,
    sumire_k16_path: Path = DEFAULT_SUMIRE_K16_FILE,
    kotlin_batch_script: Path = DEFAULT_KOTLIN_BATCH_SCRIPT,
    skip_hf_streaming: bool = False,
) -> dict[str, Any]:
    t0 = time.monotonic()
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    from sudachipy import Dictionary, SplitMode

    sudachi_tok = Dictionary().tokenizer()
    split_mode = SplitMode.C

    # 1. Hard-asserted Official Benchmark LeakFilter
    official_leak_filter, leak_audit = build_strict_official_leak_filter()

    # 2. Load Unified 3-Dictionary OSS Lexical Resources
    modern_words, jmdict_homophones, jmdict_uk_map, jmdict_uk_readings = load_jmdict_lexicon(jmdict_gz)
    all_uk_hiragana = jmdict_uk_readings | AUX_FUNC_HIRAGANA

    a1_target = max(100, int(220_000 * scale))
    a2_target = max(50, int(80_000 * scale))
    wikt_texts, wikt_homo_defs = extract_wiktionary_semantic(
        wiktionary_gz,
        modern_words,
        official_leak_filter,
        sudachi_tok,
        split_mode,
        max_texts=a1_target,
    )
    wn_texts, wn_surface_synsets = extract_filtered_wordnet_semantic(
        wordnet_db,
        modern_words,
        official_leak_filter,
        sudachi_tok,
        split_mode,
        max_texts=a2_target,
    )

    # Unified multi-sense homophone reading index (JMdict + Wiktionary + WordNet)
    unified_homo_readings: dict[str, set[str]] = defaultdict(set)
    for r, ks in jmdict_homophones.items():
        unified_homo_readings[r].update(ks)
    for r, dm in wikt_homo_defs.items():
        if len(dm) >= 2:
            unified_homo_readings[r].update(dm.keys())
    homo_surfaces: set[str] = {s for ks in unified_homo_readings.values() for s in ks}
    LOGGER.info(
        "[lexicon] Unified homophone readings=%d, distinct surfaces=%d, uk_hiragana=%d",
        len(unified_homo_readings),
        len(homo_surfaces),
        len(all_uk_hiragana),
    )

    # 3. Collect High-Purity OSS Source Sentences (Wikipedia + FineWeb2-HQ + Local OSS)
    a3_target = max(100, int(500_000 * scale))
    wiki_body_target = max(200, int(700_000 * scale))
    fw_target = max(300, int(1_100_000 * scale))
    local_target = max(800, int(3_500_000 * scale))

    if skip_hf_streaming:
        wiki_defs, wiki_body, fw_sents = [], [], []
    else:
        wiki_defs, wiki_body = stream_wikipedia_concepts_and_prose(
            a3_target, wiki_body_target, modern_words, official_leak_filter
        )
        fw_sents = stream_fineweb2_hq_sentences(fw_target, official_leak_filter)

    local_sents = list(_iter_local_oss_sentences(corpus_files, official_leak_filter, max_lines=local_target))
    LOGGER.info(
        "[sources] wiki_defs=%d, wiki_body=%d, fineweb2_hq=%d, local_clean=%d",
        len(wiki_defs),
        len(wiki_body),
        len(fw_sents),
        len(local_sents),
    )

    # 4. DOCUMENT-FIRST 3-WAY SPLIT (96.0% train / 2.5% dev_val / 1.5% holdout_val)
    train_sents: list[str] = []
    dev_val_sents: list[str] = []
    holdout_val_sents: list[str] = []
    seen_all_dg: set[bytes] = set()

    for pool in (fw_sents, wiki_body, local_sents):
        for s in pool:
            dg = hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()
            if dg in seen_all_dg:
                continue
            seen_all_dg.add(dg)
            b = _split_bucket(s)
            if b == "holdout_val":
                holdout_val_sents.append(s)
            elif b == "dev_val":
                dev_val_sents.append(s)
            else:
                train_sents.append(s)

    # Build strict 15-char substring LeakFilter from ALL Dev + Holdout Val full source sentences (R2-M1 fix!)
    val_source_leak_filter = LeakFilter.from_texts(
        dev_val_sents + holdout_val_sents,
        min_match_chars=DEFAULT_MIN_LEAK_MATCH_CHARS,
    )
    LOGGER.info(
        "[split] Document-first split: train=%d, dev_val=%d, holdout_val=%d",
        len(train_sents),
        len(dev_val_sents),
        len(holdout_val_sents),
    )

    # 5. Mine Spans & Build Corpus-Wide Reading->Surface Prior Table (Separately per Split!)
    a4_target = max(100, int(1_120_000 * scale))
    a5_target = max(100, int(1_300_000 * scale))
    a6_target = max(50, int(280_000 * scale))

    # Caps for Stage 2 span candidates (oversample ~1.6x to cover K=16 oracle filtering)
    cap_b1 = max(200, int(360_000 * scale))
    cap_b2 = max(200, int(380_000 * scale))
    cap_b3_raw = max(400, int(650_000 * scale))
    cap_b4 = max(150, int(220_000 * scale))
    cap_b6 = max(100, int(120_000 * scale))
    cap_b7_bait = max(100, int(120_000 * scale))
    cap_b7_ortho = max(150, int(180_000 * scale))

    a4_homo_usage: list[str] = []
    a5_general_prose: list[str] = []
    a6_styled_prose: list[str] = []

    corpus_prior: dict[str, Counter[str]] = defaultdict(Counter)

    # Span lists per split: (left, right, reading, surface)
    train_spans: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
    dev_spans: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
    holdout_spans: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)

    per_rd_cap_b1 = max(8, int(300 * max(scale, 0.05)))
    per_rd_cap_b2 = max(4, int(40 * max(scale, 0.05)))
    per_rd_cap_b4 = max(6, int(120 * max(scale, 0.05)))
    rd_counts_b1: Counter[str] = Counter()
    rd_counts_b2: Counter[str] = Counter()
    rd_counts_b4: Counter[str] = Counter()

    def _mine_sentences(
        sentences: Sequence[str],
        split_name: str,
        out_spans: dict[str, list[tuple[str, str, str, str]]],
        collect_s15: bool,
    ) -> None:
        is_train = split_name == "train"
        val_cap_mult = 1.0 if is_train else (0.04 if split_name == "dev_val" else 0.025)
        lim_b1 = cap_b1 if is_train else max(150, int(360_000 * scale * val_cap_mult) + 400)
        lim_b2 = cap_b2 if is_train else max(150, int(380_000 * scale * val_cap_mult) + 400)
        lim_b4 = cap_b4 if is_train else max(100, int(220_000 * scale * val_cap_mult) + 300)
        lim_b6 = cap_b6 if is_train else max(80, int(120_000 * scale * val_cap_mult) + 250)
        lim_b7_bait = cap_b7_bait if is_train else max(80, int(120_000 * scale * val_cap_mult) + 250)
        lim_b7_ortho = cap_b7_ortho if is_train else max(100, int(180_000 * scale * val_cap_mult) + 350)

        for sent in sentences:
            if is_train and val_source_leak_filter.is_leaked(sent):
                continue
            morphs = list(sudachi_tok.tokenize(sent, split_mode))
            if len(morphs) < 3:
                continue

            # Track Stage 1.5 pools (train only)
            sent_has_homo = False

            # Build morpheme character offsets
            offsets: list[tuple[int, int, str, str, str]] = []
            pos = 0
            for m in morphs:
                surf = m.surface()
                end = pos + len(surf)
                rd = _morpheme_reading(m)
                pos0 = m.part_of_speech()[0]
                offsets.append((pos, end, surf, rd, pos0))
                pos = end

            # 1-morpheme spans (sense_contrast, hiragana_guard, zero_ctx_short prior)
            for idx, (st, en, surf, rd, pos0) in enumerate(offsets):
                if not surf or _BAD_SURFACE_RE.search(surf) or not is_valid_hiragana_reading(rd):
                    continue
                left = sent[:st]
                right = sent[en:]

                # Accumulate corpus prior on train for standalone 4..7 char content words (Bayes-consistent B3!)
                if (
                    is_train
                    and 4 <= len(rd) <= 7
                    and len(surf) <= 10
                    and pos0 in ("名詞", "動詞", "形容詞", "形状詞", "副詞")
                    and (_KANJI_RE.search(surf) or _KATAKANA_RE.search(surf))
                ):
                    corpus_prior[rd][surf] += 1
                    if len(out_spans["b3_zero_cand"]) < cap_b3_raw:
                        out_spans["b3_zero_cand"].append(("", "", rd, surf))
                elif (
                    not is_train
                    and 4 <= len(rd) <= 7
                    and len(surf) <= 10
                    and pos0 in ("名詞", "動詞", "形容詞", "形状詞", "副詞")
                    and (_KANJI_RE.search(surf) or _KATAKANA_RE.search(surf))
                    and len(out_spans["b3_zero_cand"]) < max(400, int(12_000 * scale) + 400)
                ):
                    out_spans["b3_zero_cand"].append(("", "", rd, surf))

                # Check homophone reading hit
                if rd in unified_homo_readings and surf in unified_homo_readings[rd]:
                    sent_has_homo = True
                    if (
                        (left or right)
                        and len(out_spans["b1_sense"]) < lim_b1
                        and (not is_train or rd_counts_b1[rd] < per_rd_cap_b1)
                    ):
                        out_spans["b1_sense"].append((left, right, rd, surf))
                        if is_train:
                            rd_counts_b1[rd] += 1

                # Strict B4 hiragana_guard: pure hiragana in JMdict `uk` + AUX_FUNC, ZERO furigana/paren!
                if (
                    _PURE_HIRAGANA_RE.match(surf)
                    and 2 <= len(surf) <= 8
                    and surf in all_uk_hiragana
                    and not _FURIGANA_LEFT_END_RE.search(left)
                    and not _FURIGANA_RIGHT_START_RE.search(right)
                    and (left or right)
                    and len(out_spans["b4_hira"]) < lim_b4
                    and (not is_train or rd_counts_b4[rd] < per_rd_cap_b4)
                ):
                    out_spans["b4_hira"].append((left, right, rd, surf))
                    if is_train:
                        rd_counts_b4[rd] += 1

                # Separate pools for B7 Style-Orthography (canonical rule hits) vs Style-Bait (kanji content words)
                if (left or right) and 2 <= len(rd) <= 8:
                    _, r_k = canonicalize_text_for_style(surf, left, right, STYLE_KANA)
                    _, r_f = canonicalize_text_for_style(surf, left, right, STYLE_FORMAL)
                    _, r_s = canonicalize_text_for_style(surf, left, right, STYLE_STANDARD)
                    if (r_k or r_f or r_s) and len(out_spans["b7_ortho"]) < lim_b7_ortho:
                        out_spans["b7_ortho"].append((left, right, rd, surf))
                    elif _KANJI_RE.search(surf) and pos0 in ("動詞", "形容詞", "名詞") and len(out_spans["b7_bait"]) < lim_b7_bait:
                        out_spans["b7_bait"].append((left, right, rd, surf))

            # 2-to-3 morpheme compound/clause spans (B2 homophone_zipf, B3 zero_ctx_short, B6 omission/flick)
            n_m = len(offsets)
            for idx in range(0, n_m - 1, 2):
                span_len = 2 if (idx + 2 >= n_m or rng.random() < 0.70) else 3
                st = offsets[idx][0]
                en = offsets[idx + span_len - 1][1]
                c_surf = sent[st:en]
                if not c_surf or _BAD_SURFACE_RE.search(c_surf) or len(c_surf) > 12:
                    continue
                c_rd = "".join(offsets[j][3] for j in range(idx, idx + span_len))
                if not is_valid_hiragana_reading(c_rd) or not (3 <= len(c_rd) <= 12):
                    continue
                c_left = sent[:st]
                c_right = sent[en:]

                first_pos0 = offsets[idx][4]
                is_content_start = first_pos0 in ("名詞", "動詞", "形容詞", "形状詞", "副詞", "接頭辞")

                if is_train and is_content_start and 4 <= len(c_rd) <= 7 and (_KANJI_RE.search(c_surf) or _KATAKANA_RE.search(c_surf)):
                    corpus_prior[c_rd][c_surf] += 1

                if _KANJI_RE.search(c_surf) and (c_left or c_right):
                    if len(out_spans["b2_zipf"]) < lim_b2 and (not is_train or rd_counts_b2[c_rd] < per_rd_cap_b2):
                        out_spans["b2_zipf"].append((c_left, c_right, c_rd, c_surf))
                        if is_train:
                            rd_counts_b2[c_rd] += 1
                    elif len(out_spans["b6_omis"]) < lim_b6 and 3 <= len(c_rd) <= 9:
                        out_spans["b6_omis"].append((c_left, c_right, c_rd, c_surf))
                    else:
                        _, rc_k = canonicalize_text_for_style(c_surf, c_left, c_right, STYLE_KANA)
                        _, rc_f = canonicalize_text_for_style(c_surf, c_left, c_right, STYLE_FORMAL)
                        if (rc_k or rc_f) and len(out_spans["b7_ortho"]) < lim_b7_ortho and 3 <= len(c_rd) <= 9:
                            out_spans["b7_ortho"].append((c_left, c_right, c_rd, c_surf))
                        elif len(out_spans["b7_bait"]) < lim_b7_bait and 3 <= len(c_rd) <= 9:
                            out_spans["b7_bait"].append((c_left, c_right, c_rd, c_surf))

                # Candidate pool for B3 zero_ctx_short (4..7 chars, standalone content-word start!)
                if is_content_start and 4 <= len(c_rd) <= 7 and (_KANJI_RE.search(c_surf) or _KATAKANA_RE.search(c_surf)):
                    if len(out_spans["b3_zero_cand"]) < (cap_b3_raw if is_train else max(400, int(12_000 * scale) + 400)):
                        out_spans["b3_zero_cand"].append(("", "", c_rd, c_surf))

            # Collect Stage 1.5 pools from train sentences
            if collect_s15:
                if sent_has_homo and len(a4_homo_usage) < a4_target:
                    a4_homo_usage.append(sent)
                elif len(a5_general_prose) < a5_target:
                    a5_general_prose.append(sent)
                elif len(a6_styled_prose) < a6_target:
                    # A6: style-verified prose to protect V6 style conditioning during Stage 1.5 (C4 fix!)
                    for st_tag in (STYLE_STANDARD, STYLE_KANA, STYLE_FORMAL):
                        canon, rules = canonicalize_text_for_style(sent, "", "", st_tag)
                        if rules and canon == sent:
                            a6_styled_prose.append(f"{st_tag}{sent}")
                            break
                    else:
                        canon_std, _ = canonicalize_text_for_style(sent, "", "", STYLE_STANDARD)
                        if canon_std == sent:
                            a6_styled_prose.append(f"{STYLE_STANDARD}{sent}")

    rng.shuffle(train_sents)
    _mine_sentences(train_sents, "train", train_spans, collect_s15=True)
    _mine_sentences(dev_val_sents, "dev_val", dev_spans, collect_s15=False)
    _mine_sentences(holdout_val_sents, "holdout_val", holdout_spans, collect_s15=False)

    # Ensure Stage 1.5 A6 has balanced verified styled sentences if train_sents ran out before filling A6
    if len(a6_styled_prose) < a6_target:
        for sent in a5_general_prose:
            if len(a6_styled_prose) >= a6_target:
                break
            for st_tag in (STYLE_KANA, STYLE_FORMAL, STYLE_STANDARD):
                canon, rules = canonicalize_text_for_style(sent, "", "", st_tag)
                if rules and canon == sent:
                    a6_styled_prose.append(f"{st_tag}{sent}")
                    break

    # 6. Write Part A (Stage 1.5 Semantic Pretraining Parquet Shards)
    stage1_5_rows: list[dict[str, str]] = []
    seen_s15: set[bytes] = set()
    for src_tag, pool in (
        ("wiktionary_semantic", wikt_texts),
        ("wordnet_clean", wn_texts),
        ("wiki_concept_def", wiki_defs),
        ("homophone_usage", a4_homo_usage),
        ("general_prose_hq", a5_general_prose),
        ("style_verified_prose", a6_styled_prose),
    ):
        for txt in pool:
            if official_leak_filter.is_leaked(txt) or val_source_leak_filter.is_leaked(txt):
                continue
            dg = hashlib.blake2b(txt.encode("utf-8"), digest_size=8).digest()
            if dg not in seen_s15:
                seen_s15.add(dg)
                stage1_5_rows.append({"text": txt, "source": src_tag})
    rng.shuffle(stage1_5_rows)
    s15_shard_size = 100_000 if scale >= 0.25 else max(500, int(100_000 * scale))
    s15_meta = _write_parquet_shards(
        stage1_5_rows, output_dir / "stage1_5_semantic", prefix="shard", shard_size=s15_shard_size
    )
    LOGGER.info("[stage1_5] Wrote %d rows across %d shards", len(stage1_5_rows), len(s15_meta))

    # 7. Enforce Reading-Disjointness Across Train / Dev Val / Holdout Val BEFORE Batch K=16 Conversion!
    # Every reading deterministically maps via _split_bucket(reading) so Train / Dev / Holdout NEVER share a reading!
    def _filter_by_reading_split(
        spans_dict: dict[str, list[tuple[str, str, str, str]]],
        expected_bucket: str,
    ) -> dict[str, list[tuple[str, str, str, str]]]:
        out: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
        for k, lst in spans_dict.items():
            for item in lst:
                if _split_bucket(item[2]) == expected_bucket:
                    out[k].append(item)
        return out

    # Note: for dev_val and holdout_val, we already split by sentence (2.5% / 1.5%), so also
    # requiring reading bucket would multiply 2.5% * 2.5% = 0.06% (too sparse!).
    # Instead: collect the EXACT set of readings used in dev_val and holdout_val FIRST (making dev vs holdout disjoint),
    # and EXCLUDE every dev_val & holdout_val reading (clean AND noisy!) from Train!
    dev_readings_reserved: set[str] = set()
    holdout_readings_reserved: set[str] = set()
    for lst in holdout_spans.values():
        for _, _, rd, _ in lst:
            holdout_readings_reserved.add(rd)
    for k in list(dev_spans.keys()):
        kept_d = []
        for item in dev_spans[k]:
            if item[2] not in holdout_readings_reserved:
                kept_d.append(item)
                dev_readings_reserved.add(item[2])
        dev_spans[k] = kept_d

    all_val_readings = dev_readings_reserved | holdout_readings_reserved
    for k in list(train_spans.keys()):
        train_spans[k] = [item for item in train_spans[k] if item[2] not in all_val_readings]

    # Collect omission/flick noisy variants (keeping noisy readings disjoint across splits too! M3 fix)
    def _prepare_noisy_jobs(
        src_spans: Sequence[tuple[str, str, str, str]],
        forbidden_readings: set[str],
    ) -> tuple[list[tuple[str, str, str, str, str, int, bool]], set[str]]:
        jobs: list[tuple[str, str, str, str, str, int, bool]] = []
        used_noisy: set[str] = set()
        for left, right, rd, gold in src_spans:
            stripped, n_om = strip_kana_modifiers(rd)
            if n_om >= 1 and stripped != rd and stripped not in forbidden_readings:
                jobs.append((left, right, stripped, rd, gold, n_om, True))
                used_noisy.add(stripped)
            typo = generate_flick_typo_reading(rd, rng, num_edits=1)
            if typo is not None and typo[0] != rd and typo[0] not in forbidden_readings:
                jobs.append((left, right, typo[0], rd, gold, typo[1], False))
                used_noisy.add(typo[0])
        return jobs, used_noisy

    holdout_noisy_jobs, holdout_noisy_rds = _prepare_noisy_jobs(holdout_spans["b6_omis"], dev_readings_reserved)
    dev_noisy_jobs, dev_noisy_rds = _prepare_noisy_jobs(
        dev_spans["b6_omis"], holdout_readings_reserved | holdout_noisy_rds
    )
    all_val_all_rds = all_val_readings | holdout_noisy_rds | dev_noisy_rds
    # Also remove any train clean reading that collides with val noisy readings
    for k in list(train_spans.keys()):
        train_spans[k] = [item for item in train_spans[k] if item[2] not in all_val_all_rds]
    train_noisy_jobs, _ = _prepare_noisy_jobs(train_spans["b6_omis"], all_val_all_rds)

    # 8. Single Batch K=16 Sumire Conversion for ALL unique readings needed
    readings_to_convert: set[str] = set()
    for sp_dict in (train_spans, dev_spans, holdout_spans):
        for lst in sp_dict.values():
            for _, _, rd, _ in lst:
                readings_to_convert.add(rd)
    for jobs in (train_noisy_jobs, dev_noisy_jobs, holdout_noisy_jobs):
        for _, _, noisy_rd, _, _, _, _ in jobs:
            readings_to_convert.add(noisy_rd)

    k16_cache = _batch_convert_readings_k16(
        sorted(readings_to_convert),
        kotlin_batch_script=kotlin_batch_script,
        category="system",
        threads=6,
    )

    # 9. Helper to construct Stage 2 rows with explicit distill_tier & teacher_tier_weight (R2-M2)
    def _make_row(
        *,
        left: str,
        right: str,
        reading: str,
        candidates: list[str],
        costs: list[float],
        label: int,
        style: str,
        pillar: str,
        distill_tier: int,
        is_noisy: bool = False,
        style_alt_indices: list[int] | None = None,
        corpus_prior_prob: float = -1.0,
    ) -> dict[str, Any]:
        tier_weight = 1.0 if distill_tier == 1 else (0.7 if distill_tier == 2 else 0.0)
        return {
            "left": left,
            "right": right,
            "reading": reading,
            "candidates": candidates[:16],
            "viterbi_costs": [float(c) for c in costs[:16]],
            "label": int(label),
            "style": style,
            "pillar": pillar,
            "distill_tier": int(distill_tier),
            "teacher_tier_weight": float(tier_weight),
            "is_noisy": bool(is_noisy),
            "style_alt_indices": list(style_alt_indices or []),
            "corpus_prior_prob": float(corpus_prior_prob),
        }

    def _assemble_split(
        spans: dict[str, list[tuple[str, str, str, str]]],
        noisy_jobs: list[tuple[str, str, str, str, str, int, bool]],
        *,
        targets: dict[str, int],
        is_train: bool,
    ) -> dict[str, list[dict[str, Any]]]:
        out: dict[str, list[dict[str, Any]]] = defaultdict(list)

        # B1: sense_contrast_k16 (w_zero_ctx = 0.0!)
        for left, right, rd, gold in spans["b1_sense"]:
            if len(out["sense_contrast_k16"]) >= targets["sense_contrast_k16"]:
                break
            hit = k16_cache.get(rd)
            if not hit:
                continue
            cands, costs = hit
            if gold not in cands or len(cands) < 2:
                continue
            # Require at least one distinct-sense homophone competitor in the K=16 pool
            dict_alts = unified_homo_readings.get(rd, set())
            gold_syns = wn_surface_synsets.get(gold, set())
            has_comp = any(
                c != gold
                and (
                    c in dict_alts
                    or (gold_syns and c in wn_surface_synsets and wn_surface_synsets[c].isdisjoint(gold_syns))
                )
                for c in cands
            )
            if not has_comp:
                continue
            lc, rc = _clip_non_empty_context(left, right, rng, w_left=0.40, w_bidir=0.40)
            if not lc and not rc:
                continue
            out["sense_contrast_k16"].append(
                _make_row(
                    left=lc,
                    right=rc,
                    reading=rd,
                    candidates=cands,
                    costs=costs,
                    label=cands.index(gold),
                    style=_choose_safe_non_b7_style(gold, lc, rc, rng),
                    pillar="sense_contrast_k16",
                    distill_tier=1,
                )
            )

        # B2: homophone_zipf_k16 (w_zero_ctx = 0.0!; 20% right-only preserved)
        t_b2_total = targets["homophone_zipf_k16"]
        t_b2_tier1 = int(t_b2_total * (160.0 / 240.0))
        for left, right, rd, gold in spans["b2_zipf"]:
            if len(out["homophone_zipf_k16"]) >= t_b2_total:
                break
            hit = k16_cache.get(rd)
            if not hit:
                continue
            cands, costs = hit
            if gold not in cands or len(cands) < 2:
                continue
            lc, rc = _clip_non_empty_context(left, right, rng, w_left=0.40, w_bidir=0.40)
            if not lc and not rc:
                continue
            dt = 1 if len(out["homophone_zipf_k16"]) < t_b2_tier1 else 2
            out["homophone_zipf_k16"].append(
                _make_row(
                    left=lc,
                    right=rc,
                    reading=rd,
                    candidates=cands,
                    costs=costs,
                    label=cands.index(gold),
                    style=_choose_safe_non_b7_style(gold, lc, rc, rng),
                    pillar="homophone_zipf_k16",
                    distill_tier=dt,
                )
            )

        # Dedicated right_ctx_only slice for Val (if requested)
        if targets.get("val_right_ctx_only_k16", 0) > 0:
            for left, right, rd, gold in spans["b2_zipf"] + spans["b1_sense"]:
                if len(out["val_right_ctx_only_k16"]) >= targets["val_right_ctx_only_k16"]:
                    break
                if not right:
                    continue
                hit = k16_cache.get(rd)
                if not hit:
                    continue
                cands, costs = hit
                if gold not in cands or len(cands) < 2:
                    continue
                rc = right[:24]
                out["val_right_ctx_only_k16"].append(
                    _make_row(
                        left="",
                        right=rc,
                        reading=rd,
                        candidates=cands,
                        costs=costs,
                        label=cands.index(gold),
                        style=_choose_safe_non_b7_style(gold, "", rc, rng),
                        pillar="val_right_ctx_only_k16",
                        distill_tier=1,
                    )
                )

        # B3: Bayes-consistent zero_ctx_short_k16 (4..7 chars, corpus unigram prior gated!)
        t_b3 = targets["zero_ctx_short_k16"]
        t_b3_rescue = t_b3 // 2
        t_b3_protect = t_b3 - t_b3_rescue
        b3_rescue: list[dict[str, Any]] = []
        b3_protect: list[dict[str, Any]] = []
        seen_b3_rd: Counter[str] = Counter()
        min_prior_total = 20 if scale >= 0.25 else 2
        for _, _, rd, gold in spans["b3_zero_cand"]:
            if len(b3_rescue) >= t_b3_rescue and len(b3_protect) >= t_b3_protect:
                break
            if seen_b3_rd[rd] >= (6 if is_train else 2):
                continue
            hit = k16_cache.get(rd)
            if not hit:
                continue
            cands, costs = hit
            if gold not in cands or len(cands) < 2:
                continue
            lbl = cands.index(gold)
            priors = corpus_prior.get(rd)
            if not priors:
                continue
            tot_cnt = sum(priors.values())
            gold_cnt = priors.get(gold, 0)
            if tot_cnt < min_prior_total or gold_cnt <= 0:
                continue
            p_gold = gold_cnt / tot_cnt
            if lbl >= 1:
                vit0_cnt = priors.get(cands[0], 0)
                if len(b3_rescue) < t_b3_rescue and p_gold >= 0.80 and gold_cnt >= max(4 * vit0_cnt, 8):
                    b3_rescue.append(
                        _make_row(
                            left="",
                            right="",
                            reading=rd,
                            candidates=cands,
                            costs=costs,
                            label=lbl,
                            style=_choose_safe_non_b7_style(gold, "", "", rng),
                            pillar="zero_ctx_short_k16",
                            distill_tier=1,
                            corpus_prior_prob=p_gold,
                        )
                    )
                    seen_b3_rd[rd] += 1
            else:
                if len(b3_protect) < t_b3_protect and p_gold >= 0.60:
                    b3_protect.append(
                        _make_row(
                            left="",
                            right="",
                            reading=rd,
                            candidates=cands,
                            costs=costs,
                            label=0,
                            style=_choose_safe_non_b7_style(gold, "", "", rng),
                            pillar="zero_ctx_short_k16",
                            distill_tier=1,
                            corpus_prior_prob=p_gold,
                        )
                    )
                    seen_b3_rd[rd] += 1
        out["zero_ctx_short_k16"] = b3_rescue + b3_protect

        # B4: Strict JMdict `uk` + AUX_FUNC hiragana_guard_k16 (ZERO furigana/paren!)
        t_b4 = targets["hiragana_guard_k16"]
        t_b4_tier1 = int(t_b4 * 0.75)
        for left, right, rd, gold in spans["b4_hira"]:
            if len(out["hiragana_guard_k16"]) >= t_b4:
                break
            if _FURIGANA_LEFT_END_RE.search(left) or _FURIGANA_RIGHT_START_RE.search(right):
                continue
            hit = k16_cache.get(rd)
            if not hit:
                continue
            cands, costs = hit
            if gold not in cands or len(cands) < 2:
                continue
            if not any(_KANJI_RE.search(c) for c in cands if c != gold):
                continue
            lc, rc = _clip_non_empty_context(left, right, rng, w_left=0.45, w_bidir=0.40)
            if not lc and not rc:
                continue
            dt = 1 if len(out["hiragana_guard_k16"]) < t_b4_tier1 else 2
            out["hiragana_guard_k16"].append(
                _make_row(
                    left=lc,
                    right=rc,
                    reading=rd,
                    candidates=cands,
                    costs=costs,
                    label=cands.index(gold),
                    style=_choose_safe_non_b7_style(gold, lc, rc, rng),
                    pillar="hiragana_guard_k16",
                    distill_tier=dt,
                )
            )

        # B6: omission_flick_k16 (rescue + clean guard)
        t_b6_r = targets["omission_flick_rescue_k16"]
        t_b6_g = targets["omission_flick_guard_k16"]
        t_b6_r_tier1 = t_b6_r // 2
        for left, right, noisy_rd, orig_rd, gold, n_ed, is_om in noisy_jobs:
            if len(out["omission_flick_rescue_k16"]) >= t_b6_r:
                break
            hit = k16_cache.get(noisy_rd)
            if not hit:
                continue
            cands_raw, costs_raw = hit
            cands = list(cands_raw)
            costs = list(costs_raw)
            if gold not in cands:
                # Inject gold with realistic omission/flick Viterbi penalty
                pen = DEFAULT_OMISSION_PENALTY * n_ed if is_om else rng.uniform(*DEFAULT_FLICK_TYPO_PENALTY_RANGE)
                ins_cost = float(costs[0] + pen)
                if len(cands) >= 16:
                    cands[-1] = gold
                    costs[-1] = ins_cost
                else:
                    cands.append(gold)
                    costs.append(ins_cost)
                paired = sorted(zip(cands, costs), key=lambda x: x[1])
                cands = [p[0] for p in paired]
                costs = [p[1] for p in paired]
            lc, rc = _clip_non_empty_context(left, right, rng, w_left=0.45, w_bidir=0.45)
            dt = 1 if len(out["omission_flick_rescue_k16"]) < t_b6_r_tier1 else 2
            out["omission_flick_rescue_k16"].append(
                _make_row(
                    left=lc,
                    right=rc,
                    reading=noisy_rd,
                    candidates=cands,
                    costs=costs,
                    label=cands.index(gold),
                    style=_choose_safe_non_b7_style(gold, lc, rc, rng),
                    pillar="omission_flick_rescue_k16",
                    distill_tier=dt,
                    is_noisy=True,
                )
            )
        for left, right, rd, gold in spans["b6_omis"]:
            if len(out["omission_flick_guard_k16"]) >= t_b6_g:
                break
            hit = k16_cache.get(rd)
            if not hit:
                continue
            cands, costs = hit
            if gold not in cands or len(cands) < 2:
                continue
            lc, rc = _clip_non_empty_context(left, right, rng, w_left=0.45, w_bidir=0.45)
            out["omission_flick_guard_k16"].append(
                _make_row(
                    left=lc,
                    right=rc,
                    reading=rd,
                    candidates=cands,
                    costs=costs,
                    label=cands.index(gold),
                    style=_choose_safe_non_b7_style(gold, lc, rc, rng),
                    pillar="omission_flick_guard_k16",
                    distill_tier=2,
                    is_noisy=False,
                )
            )

        # B7a: Style-Bait (Tier-1: content word must NOT flip under [表記:かな] or [表記:硬め])
        t_bait = targets["style_bait_k16"]
        for left, right, rd, gold in spans["b7_bait"]:
            if len(out["style_bait_k16"]) >= t_bait:
                break
            hit = k16_cache.get(rd)
            if not hit:
                continue
            cands, costs = hit
            if gold not in cands or len(cands) < 2:
                continue
            lc, rc = _clip_non_empty_context(left, right, rng, w_left=0.45, w_bidir=0.45)
            lbl = cands.index(gold)
            bait_styles = find_style_bait_styles(lc, rc, cands, lbl)
            if bait_styles:
                st = rng.choice(bait_styles)
                out["style_bait_k16"].append(
                    _make_row(
                        left=lc,
                        right=rc,
                        reading=rd,
                        candidates=cands,
                        costs=costs,
                        label=lbl,
                        style=st,
                        pillar="style_bait_k16",
                        distill_tier=1,
                        style_alt_indices=[],
                    )
                )

        # B7b: Style-Orthography (Tier-3: 0 CU Teacher KD masked; dedicated canonical-rule pool!)
        t_ortho = targets["style_orthography_k16"]
        ortho_rd_counts: Counter[str] = Counter()
        ortho_rd_cap = max(8, int(400 * max(scale, 0.05)))
        for left, right, rd, gold in spans["b7_ortho"]:
            if len(out["style_orthography_k16"]) >= t_ortho:
                break
            if is_train and ortho_rd_counts[rd] >= ortho_rd_cap:
                continue
            hit = k16_cache.get(rd)
            if not hit:
                continue
            cands, costs = hit
            if gold not in cands or len(cands) < 2:
                continue
            lc, rc = _clip_non_empty_context(left, right, rng, w_left=0.45, w_bidir=0.45)
            lbl = cands.index(gold)
            grp = find_canonical_orthography_group(lc, rc, cands, lbl)
            if grp is None:
                continue
            choices = list(grp.style_to_cand_idx.items())
            rng.shuffle(choices)
            for st, c_lbl in choices:
                alts = sorted(i for i in grp.all_variant_indices if i != c_lbl)
                if not alts:
                    continue
                out["style_orthography_k16"].append(
                    _make_row(
                        left=lc,
                        right=rc,
                        reading=rd,
                        candidates=cands,
                        costs=costs,
                        label=c_lbl,
                        style=st,
                        pillar="style_orthography_k16",
                        distill_tier=3,
                        style_alt_indices=alts[:4],
                    )
                )
                ortho_rd_counts[rd] += 1
                break

        return out

    # Assemble Train, Dev Val, and Untouched Holdout Val
    train_targets = {
        "sense_contrast_k16": max(100, int(220_000 * scale)),
        "homophone_zipf_k16": max(100, int(240_000 * scale)),
        "zero_ctx_short_k16": max(50, int(80_000 * scale)),
        "hiragana_guard_k16": max(50, int(120_000 * scale)),
        "omission_flick_rescue_k16": max(30, int(30_000 * scale)),
        "omission_flick_guard_k16": max(30, int(45_000 * scale)),
        "style_bait_k16": max(30, int(35_000 * scale)),
        "style_orthography_k16": max(30, int(50_000 * scale)),
    }
    dev_targets = {
        "sense_contrast_k16": max(50, int(2_500 * scale)),
        "homophone_zipf_k16": max(50, int(2_500 * scale)),
        "val_right_ctx_only_k16": max(30, int(1_000 * scale)),
        "zero_ctx_short_k16": max(30, int(1_500 * scale)),
        "hiragana_guard_k16": max(30, int(1_500 * scale)),
        "omission_flick_rescue_k16": max(20, int(500 * scale)),
        "omission_flick_guard_k16": max(20, int(500 * scale)),
        "style_bait_k16": max(15, int(250 * scale)),
        "style_orthography_k16": max(15, int(250 * scale)),
    }
    holdout_targets = {
        "sense_contrast_k16": max(30, int(1_000 * scale)),
        "homophone_zipf_k16": max(30, int(1_000 * scale)),
        "val_right_ctx_only_k16": max(20, int(500 * scale)),
        "zero_ctx_short_k16": max(20, int(800 * scale)),
        "hiragana_guard_k16": max(20, int(700 * scale)),
        "omission_flick_rescue_k16": max(15, int(250 * scale)),
        "omission_flick_guard_k16": max(15, int(250 * scale)),
        "style_bait_k16": max(15, int(250 * scale)),
        "style_orthography_k16": max(15, int(250 * scale)),
    }

    train_pillars = _assemble_split(train_spans, train_noisy_jobs, targets=train_targets, is_train=True)
    dev_pillars = _assemble_split(dev_spans, dev_noisy_jobs, targets=dev_targets, is_train=False)
    holdout_pillars = _assemble_split(holdout_spans, holdout_noisy_jobs, targets=holdout_targets, is_train=False)

    # B5: sumire_k16_replay (Train only; R2-M1: label>=0, official + val_source_leak_filter + reading disjoint + safe style!)
    t_b5 = max(100, int(180_000 * scale))
    if sumire_k16_path.is_file():
        with sumire_k16_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if len(train_pillars["sumire_k16_replay"]) >= t_b5:
                    break
                if not line.strip():
                    continue
                r = json.loads(line)
                lbl = int(r.get("label", -1))
                cands = [str(c) for c in (r.get("candidates") or []) if c][:16]
                costs = [float(x) for x in (r.get("viterbi_costs") or [])][: len(cands)]
                rd = str(r.get("reading", "")).strip()
                lc = str(r.get("left", ""))[-64:]
                rc = str(r.get("right", ""))[:24]
                if (
                    not rd
                    or rd in all_val_all_rds
                    or len(cands) < 2
                    or len(costs) != len(cands)
                    or not (0 <= lbl < len(cands))
                ):
                    continue
                gold = cands[lbl]
                full_str = f"{lc}{gold}{rc}"
                if (
                    _SPAM_KEYWORDS_RE.search(full_str)
                    or _URL_EMAIL_RE.search(full_str)
                    or official_leak_filter.is_leaked(full_str)
                    or val_source_leak_filter.is_leaked(full_str)
                ):
                    continue
                train_pillars["sumire_k16_replay"].append(
                    _make_row(
                        left=lc,
                        right=rc,
                        reading=rd,
                        candidates=cands,
                        costs=costs,
                        label=lbl,
                        style=_choose_safe_non_b7_style(gold, lc, rc, rng),
                        pillar="sumire_k16_replay",
                        distill_tier=2,
                    )
                )

    # 10. Hard-Assert Zero Reading Overlap Across Train / Dev Val / Holdout Val (Clean + Noisy!)
    def _collect_rds(d: dict[str, list[dict[str, Any]]]) -> set[str]:
        return {row["reading"] for lst in d.values() for row in lst}

    train_rds = _collect_rds(train_pillars)
    dev_rds = _collect_rds(dev_pillars)
    holdout_rds = _collect_rds(holdout_pillars)
    ov_td = train_rds & dev_rds
    ov_th = train_rds & holdout_rds
    ov_dh = dev_rds & holdout_rds
    assert not ov_td and not ov_th and not ov_dh, (
        f"Reading overlap detected! train&dev={len(ov_td)}, train&holdout={len(ov_th)}, dev&holdout={len(ov_dh)}"
    )

    # 11. Write Stage 2 Train Shards (grouped cleanly by distill_tier or shuffled with tier metadata)
    train_all: list[dict[str, Any]] = []
    pillar_counts: dict[str, int] = {}
    tier_counts: Counter[int] = Counter()
    for p_name, p_rows in sorted(train_pillars.items()):
        pillar_counts[p_name] = len(p_rows)
        for row in p_rows:
            tier_counts[int(row["distill_tier"])] += 1
        train_all.extend(p_rows)
    rng.shuffle(train_all)

    s2_shard_size = 25_000 if scale >= 0.25 else max(250, int(25_000 * scale))
    s2_meta = _write_parquet_shards(
        train_all, output_dir / "stage2_k16_raw", prefix="shard", shard_size=s2_shard_size
    )

    # Write Dev Selection Val (7 slices) & Untouched Internal Holdout Val (7 slices)
    def _write_val_slices(
        pillars: dict[str, list[dict[str, Any]]],
        out_subdir: Path,
    ) -> dict[str, dict[str, Any]]:
        out_subdir.mkdir(parents=True, exist_ok=True)
        slice_map = {
            "val_general_k16": pillars["homophone_zipf_k16"],
            "val_homophone_sense_k16": pillars["sense_contrast_k16"],
            "val_zero_ctx_short_k16": pillars["zero_ctx_short_k16"],
            "val_hiragana_guard_k16": pillars["hiragana_guard_k16"],
            "val_right_ctx_only_k16": pillars["val_right_ctx_only_k16"],
            "val_omission_flick_k16": pillars["omission_flick_rescue_k16"] + pillars["omission_flick_guard_k16"],
            "val_style_and_bait": pillars["style_bait_k16"] + pillars["style_orthography_k16"],
        }
        vmeta: dict[str, dict[str, Any]] = {}
        for sname, srows in slice_map.items():
            fp = out_subdir / f"{sname}.parquet"
            if srows:
                pq.write_table(pa.Table.from_pylist(srows), fp, compression="zstd")
                vmeta[sname] = {
                    "file": f"{out_subdir.name}/{fp.name}",
                    "rows": len(srows),
                    "bytes": fp.stat().st_size,
                    "sha256": sha256_file(fp),
                }
        return vmeta

    dev_val_meta = _write_val_slices(dev_pillars, output_dir / "stage2_k16_val")
    holdout_val_meta = _write_val_slices(holdout_pillars, output_dir / "stage2_k16_holdout")

    s15_source_counts = Counter(r["source"] for r in stage1_5_rows)
    manifest = {
        "version": "semantic-k16-v3",
        "seed": seed,
        "scale": scale,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "leak_audit": leak_audit,
        "disjointness_audit": {
            "train_dev_reading_overlap": len(ov_td),
            "train_holdout_reading_overlap": len(ov_th),
            "dev_holdout_reading_overlap": len(ov_dh),
            "val_source_sentences_protected": len(dev_val_sents) + len(holdout_val_sents),
        },
        "stage1_5_semantic": {
            "total_rows": len(stage1_5_rows),
            "source_counts": dict(sorted(s15_source_counts.items())),
            "shards": s15_meta,
        },
        "stage2_k16_raw": {
            "total_rows": len(train_all),
            "pillar_counts": pillar_counts,
            "distill_tier_counts": {str(k): v for k, v in sorted(tier_counts.items())},
            "shards": s2_meta,
        },
        "stage2_k16_val": dev_val_meta,
        "stage2_k16_holdout": holdout_val_meta,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    LOGGER.info(
        "[done] Built Semantic-K16 v3: Stage1.5=%d | Stage2=%d (tiers=%s) | DevVal=%d | Holdout=%d in %.1fs",
        len(stage1_5_rows),
        len(train_all),
        dict(tier_counts),
        sum(m["rows"] for m in dev_val_meta.values()),
        sum(m["rows"] for m in holdout_val_meta.values()),
        time.monotonic() - t0,
    )
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build Nazuna Semantic-K16 vNext 4.5M+ 100%-OSS dataset (v3).")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--scale", type=float, default=1.0, help="Dataset scale (e.g. 0.02 for pilot audit, 1.0 for 4.5M full)")
    ap.add_argument("--seed", type=int, default=606)
    ap.add_argument("--skip-hf-streaming", action="store_true")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("httpx", "httpcore", "urllib3", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    args = parse_args(argv)
    build_vnext_dataset(
        output_dir=args.output_dir,
        scale=args.scale,
        seed=args.seed,
        skip_hf_streaming=args.skip_hf_streaming,
    )


if __name__ == "__main__":
    main()
