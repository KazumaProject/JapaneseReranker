"""Generate strictly decontaminated Bilingual Mixed English-Romaji Stage-2 N-best & prose datasets.

Covers 5 bilingual conversion pillars + stratified pure-Japanese distilled replay:
  1. ``mixed_preedit_brand_tech``: Brand/tech proper nouns + particles + Japanese homophone predicates,
     broken mora/English-fragment traps, and Katakana loanword twins.
  2. ``bilingual_context_homophone``: English/tech Left & Right contexts disambiguating Japanese
     homophones, paired with pure-Japanese counter-contexts so context sensitivity is causal.
  3. ``homograph_loanword_twin``: Hiragana-homograph & loanword twin disambiguation (``time``,
     ``make``, ``take``, ``name``, ``line``, ``mail``, ``code``, ``mode``, ``node``, ``test``,
     ``best``, ``post``, ``host``, ``cost``, ``list``, ``cache``, ``bug``, ``tag``, ``log``).
  4. ``tech_filename_url_hyphen``: Filenames, extensions, semver tags, i18n/k8s tokens, URLs, and
     contextual hyphen (``風速6メートル`` vs ``2026-12-22``).
  5. ``corpus_bilingual_mined``: Real mixed English-Japanese sentences mined from
     ``stage1_lm_corpus_v5.txt`` paired with homophone & mora-fragment distractors.
  6. ``japanese_distilled_replay``: Stratified pure-Japanese distilled replay from v6/v3/v4/v2/v5
     so official AJIMEE v1 / AJIMEE v2 (ALL/dev/test) / Anthy (Bidirectional & Left-Only)
     accuracy never regresses.

Decontamination Guarantee (Global Rule 2):
  Loads ALL records from AJIMEE v1, AJIMEE v2 (ALL/dev/test), and Anthy SOLELY as a read-only
  exclusion blacklist (exact normalized match + 10-char NFKC & lowercased shingle filter) and
  asserts 0 overlap across 100% of emitted train, val, and prose records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from python.train.style import STYLE_FORMAL, STYLE_KANA, STYLE_NONE, STYLE_STANDARD

_ASCII_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9._+-]{1,15}")
_JP_CHAR_RE = re.compile(r"[\u3041-\u3096\u30A1-\u30FA\u4E00-\u9FFF]")
_KANJI_RE = re.compile(r"[\u4E00-\u9FFF]")
_BAD_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_NSFW_RE = re.compile(
    r"(セックス|アダルト|エロ|風俗|援交|中出し|痴漢|巨乳|AV女優|無修正|デリヘル)"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class StrictBenchmarkBlacklist:
    """Read-only exact + k-char NFKC/case-folded shingle blacklist over official benchmarks."""

    def __init__(self, shingle_len: int = 10) -> None:
        if shingle_len < 6:
            raise ValueError("shingle_len must be >= 6")
        self.shingle_len = shingle_len
        self.exact_norm: set[str] = set()
        self.shingles: set[str] = set()
        self.files_loaded: list[str] = []
        self.records_indexed: int = 0

    @staticmethod
    def _norm(text: str) -> str:
        s = unicodedata.normalize("NFKC", text).strip().lower()
        return re.sub(r"\s+", "", s)

    def add_surface(self, text: str) -> None:
        norm = self._norm(text)
        if not norm:
            return
        if len(norm) >= 5:
            self.exact_norm.add(norm)
        k = self.shingle_len
        if len(norm) >= k:
            for i in range(len(norm) - k + 1):
                self.shingles.add(norm[i : i + k])
        elif len(norm) >= 6:
            self.shingles.add(norm)

    def load_jsonl(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"Required benchmark file for decontamination missing: {path}")
        self.files_loaded.append(str(path))
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                rec = json.loads(raw)
                self.records_indexed += 1
                left = str(rec.get("left") or rec.get("left_context") or "")
                right = str(rec.get("right") or rec.get("right_context") or "")
                reading = str(rec.get("reading") or rec.get("input") or "")
                if reading and len(reading) >= 8:
                    self.add_surface(f"{left}{reading}{right}")
                if rec.get("sentence"):
                    self.add_surface(str(rec["sentence"]))
                answers: list[str] = []
                for key in (
                    "expected",
                    "acceptable_answers",
                    "accepted_surfaces",
                    "gold_surface",
                    "target",
                    "gold",
                ):
                    val = rec.get(key)
                    if isinstance(val, list):
                        answers.extend(str(x) for x in val if x)
                    elif isinstance(val, str) and val:
                        answers.append(val)
                for ans in answers:
                    self.add_surface(f"{left}{ans}{right}")
                    if len(ans) >= 8:
                        self.add_surface(ans)

    def is_contaminated(self, text: str) -> bool:
        norm = self._norm(text)
        if not norm:
            return False
        if norm in self.exact_norm:
            return True
        k = self.shingle_len
        if len(norm) >= k:
            for i in range(len(norm) - k + 1):
                if norm[i : i + k] in self.shingles:
                    return True
        return False

    def is_record_contaminated(self, rec: dict[str, Any]) -> bool:
        left = str(rec.get("left", ""))
        right = str(rec.get("right", ""))
        reading = str(rec.get("reading", ""))
        if self.is_contaminated(f"{left}{reading}{right}"):
            return True
        for cand in rec.get("candidates", []):
            if self.is_contaminated(f"{left}{cand}{right}"):
                return True
        return False


def _stable_bucket(key: str) -> int:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 100


def _sample_style(rng: random.Random) -> str:
    u = rng.random()
    if u < 0.60:
        return STYLE_NONE
    if u < 0.90:
        return STYLE_STANDARD
    if u < 0.95:
        return STYLE_KANA
    return STYLE_FORMAL


# ---------------------------------------------------------------------------
# Curated combinatoric templates for Pillars B1 - B4
# ---------------------------------------------------------------------------

# (canonical_en, kata_twin, broken_romaji_trap, domain_tag)
BRAND_TECH_ENTITIES: tuple[tuple[str, str, str, str], ...] = (
    ("Google", "グーグル", "ごおgle", "search"),
    ("GitHub", "ギットハブ", "ぎthub", "code"),
    ("Python", "パイソン", "pyてょん", "code"),
    ("Kotlin", "コトリン", "こtlin", "code"),
    ("Swift", "スウィフト", "すぃft", "code"),
    ("Docker", "ドッカー", "どcker", "infra"),
    ("Linux", "リナックス", "りnux", "infra"),
    ("Android", "アンドロイド", "あんdroid", "mobile"),
    ("iPhone", "アイフォーン", "いphone", "mobile"),
    ("macOS", "マックオーエス", "まcOS", "os"),
    ("Windows", "ウィンドウズ", "うぃndows", "os"),
    ("Chrome", "クローム", "くろme", "browser"),
    ("Safari", "サファリ", "さfari", "browser"),
    ("Slack", "スラック", "すlack", "chat"),
    ("Discord", "ディスコード", "でぃscord", "chat"),
    ("Notion", "ノーション", "のtion", "doc"),
    ("Figma", "フィグマ", "ふぃgma", "design"),
    ("OpenAI", "オープンエーアイ", "おpenAI", "ai"),
    ("Claude", "クロード", "くlaude", "ai"),
    ("Gemini", "ジェミニ", "げmini", "ai"),
    ("PyTorch", "パイトーチ", "pyとrch", "ai"),
    ("SQLite", "エスキューライト", "sqりte", "db"),
    ("MySQL", "マイエスキューエル", "mySQL", "db"),
    ("Redis", "レディス", "れdis", "db"),
    ("React", "リアクト", "れact", "web"),
    ("Next.js", "ネクストジェイエス", "ねxt.js", "web"),
    ("Node.js", "ノードジェイエス", "のde.js", "web"),
    ("Vercel", "バーセル", "ゔぇrcel", "web"),
    ("YouTube", "ユーチューブ", "ようtube", "media"),
    ("Spotify", "スポティファイ", "すpotify", "media"),
    ("Netflix", "ネットフリックス", "ねtflix", "media"),
    ("API", "エーピーアイ", "あpi", "api"),
    ("JSON", "ジェイソン", "じぇson", "data"),
    ("YAML", "ヤムル", "やml", "data"),
    ("UTF-8", "ユーティーエフエイト", "utfー8", "data"),
    ("HTTPS", "エイチティーティーピーエス", "httpす", "net"),
    ("README", "リードミー", "れadme", "doc"),
    ("Xcode", "エックスコード", "xこde", "mobile"),
    ("Gradle", "グレードル", "ぐradle", "mobile"),
    ("CMake", "シーメイク", "cまけ", "code"),
)

# (particle, reading_pred, gold_pred, homophone_traps, allowed_domains, left_prefixes, right_suffixes)
PREDICATE_PATTERNS: tuple[
    tuple[str, str, str, tuple[str, ...], frozenset[str], tuple[str, ...], tuple[str, ...]], ...
] = (
    (
        "で",
        "けんさくする",
        "検索する",
        ("研削する", "献策する", "けんさくする"),
        frozenset({"search", "browser", "doc", "db", "code"}),
        ("", "まずは", "わからない用語を", "エラー原因を", "公式ドキュメントを"),
        ("", "ことが多い。", "とすぐ見つかる。", "手順をまとめる。"),
    ),
    (
        "に",
        "こうかいする",
        "公開する",
        ("航海する", "後悔する", "公海する", "更改する"),
        frozenset({"code", "web", "media", "doc"}),
        ("", "新しいライブラリを", "サンプルコードを", "完成した記事を"),
        ("", "予定だ。", "前にライセンスを確認する。", "設定を有効にした。"),
    ),
    (
        "で",
        "じっそうする",
        "実装する",
        ("疾走する", "失踪する", "実相する"),
        frozenset({"code", "web", "mobile", "ai", "api"}),
        ("", "コアロジックを", "非同期処理を", "高速なパーサーを"),
        ("", "方針に決めた。", "ことでメモリを削減した。", "テストも追加した。"),
    ),
    (
        "を",
        "きどうする",
        "起動する",
        ("軌道する", "機動する", "危道する"),
        frozenset({"infra", "os", "browser", "mobile", "db"}),
        ("", "ターミナルから", "開発環境で", "ローカル環境で"),
        ("", "まで数秒かかる。", "スクリプトを用意した。", "とログが表示される。"),
    ),
    (
        "の",
        "せっていをかえる",
        "設定を変える",
        ("設定を飼える", "設定を買える", "設定を返る", "摂政を変える"),
        frozenset({"os", "mobile", "browser", "chat", "infra", "db", "code"}),
        ("", "キーボードから", "管理画面で", "セキュリティのため"),
        ("", "だけで解決した。", "必要がある。", "手順を共有する。"),
    ),
    (
        "で",
        "ほぞんする",
        "保存する",
        ("補完する", "舗装する", "ほぞんする"),
        frozenset({"data", "doc", "db", "code"}),
        ("", "設定ファイルを", "テキストを", "エクスポート結果を"),
        ("", "ように統一した。", "と文字化けしない。", "形式を推奨する。"),
    ),
    (
        "に",
        "へんしんする",
        "返信する",
        ("変身する", "変心する", "偏心する"),
        frozenset({"chat"}),
        ("", "メンションが来たので", "レビュー依頼に対して", "急ぎの連絡に"),
        ("", "のを忘れていた。", "テンプレートを作った。", ""),
    ),
    (
        "で",
        "へんかんする",
        "変換する",
        ("返還する", "偏官する", "へんかんする"),
        frozenset({"data", "code", "ai", "api"}),
        ("", "入力データを", "音声ファイルを", "フォーマットを"),
        ("", "パイプラインを組む。", "処理が高速になった。", ""),
    ),
    (
        "の",
        "こうしんをかくにんする",
        "更新を確認する",
        ("行進を確認する", "後進を確認する", "交信を確認する"),
        frozenset({"os", "mobile", "browser", "code", "web", "doc"}),
        ("", "リリース前に", "毎朝自動テストと", "依存パッケージの"),
        ("", "習慣をつける。", "ジョブを回す。", ""),
    ),
    (
        "を",
        "れんけいする",
        "連携する",
        ("連係する", "連形する", "れんけいする"),
        frozenset({"api", "chat", "doc", "web", "ai", "db"}),
        ("", "Webhookを使って", "社内ツールと", "認証基盤と"),
        ("", "機能を追加した。", "テストが通った。", ""),
    ),
    (
        "の",
        "ふかをけいそくする",
        "負荷を計測する",
        ("付加を計測する", "孵化を計測する", "不可を計測する"),
        frozenset({"infra", "db", "api", "web", "ai", "mobile"}),
        ("", "本番環境に近い条件で", "ベンチマークを実行して", "ピーク時の"),
        ("", "レポートを出した。", "ことでボトルネックが判明した。", ""),
    ),
    (
        "に",
        "きさいする",
        "記載する",
        ("鬼才する", "奇才する", "起債する"),
        frozenset({"doc", "code"}),
        ("", "セットアップ手順を", "変更履歴を", "注意点を"),
        ("", "ルールになっている。", "よう徹底する。", ""),
    ),
)

# Pillar B2: Paired causal context homophones (Bilingual tech context vs Pure-Japanese counter-context)
# (reading, bilingual_left, bilingual_right, bilingual_gold, counter_left, counter_right, counter_gold, shared_distractors)
PAIRED_CONTEXT_HOMOPHONES: tuple[
    tuple[str, str, str, str, str, str, str, tuple[str, ...]], ...
] = (
    ("こうかい", "GitHubにリポジトリを", "する", "公開", "大型船で太平洋を", "する", "航海", ("後悔", "公海", "更改")),
    ("こうかい", "オープンソースとして", "した", "公開", "軽率な発言を深く", "した", "後悔", ("航海", "公海", "更改")),
    ("かた", "Pythonで引数の", "を検査する", "型", "長時間のデスクワークで", "が凝る", "肩", ("方", "片", "過多")),
    ("かた", "TypeScriptの静的", "チェック", "型", "お世話になった先生", "に挨拶する", "方", ("肩", "片", "形")),
    ("せいけい", "JSONレスポンスをきれいに", "して表示する", "整形", "粘土を型に入れて", "して焼く", "成形", ("生計", "政経")),
    ("ふか", "アクセス集中でCPUの", "が急上昇した", "負荷", "新しい機能に価値を", "して提供する", "付加", ("孵化", "不可")),
    ("しんさ", "App Storeのアプリ", "を通過した", "審査", "病院で精密な", "を受ける", "診査", ("神事", "信者")),
    ("へんしん", "Slackのスレッドですぐ", "を送った", "返信", "ヒーローがベルトで", "する場面", "変身", ("変心", "偏心")),
    ("こうしん", "macOSのセキュリティ", "を適用する", "更新", "吹奏楽部が行進曲に合わせて", "する", "行進", ("後進", "交信")),
    ("けんさく", "GoogleとSQLで高速に", "する仕組み", "検索", "旋盤で金属の表面を精密に", "する加工", "研削", ("献策", "詮索")),
    ("きどう", "Dockerコンテナをバックグラウンドで", "する", "起動", "人工衛星が予定の", "に乗る", "軌道", ("機動", "危道")),
    ("ほぞん", "UTF-8エンコーディングでファイルを", "する", "保存", "壊れた文化財を修復して", "する", "保存", ("補完", "舗装", "破損")),
    ("せつぞく", "ホテルのWi-Fiに自動", "する設定", "接続", "準備不足のまま", "な判断を下す", "拙速", ("接収", "接触")),
    ("さぶん", "Gitのコミット間の", "を確認する", "差分", "二人の実力には大きな", "がある", "差分", ("茶分", "配分")),
    ("しょうめいしょ", "HTTPSサーバーのSSL", "を更新する", "証明書", "暗い舞台を照らす", "の配置図", "照明書", ("証明所", "晶明書")),
    ("かいせき", "Pythonでアクセスログを統計", "する", "解析", "老舗の料亭で季節の", "料理を味わう", "懐石", ("会席", "外戚")),
    ("あっしゅく", "画像をWebP形式にロスレス", "する", "圧縮", "予算を昨年度の半分に", "する", "圧縮", ("圧勝", "圧出")),
    ("てんかい", "tar.gzアーカイブを作業ディレクトリに", "する", "展開", "物語が予想外の方向へ急", "する", "展開", ("転回", "天界")),
    ("へんかん", "ローマ字と英語が混ざった入力を", "する", "変換", "借りていた奨学金を全額", "する", "返還", ("偏官", "変幻")),
    ("しゅうせい", "PRのレビュー指摘を反映してバグを", "した", "修正", "動物の夜行性の", "を観察する", "習性", ("集成", "終生")),
    ("とうごう", "複数のマイクロサービス認証をSSOに", "する", "統合", "二つの小学校を来春", "する計画", "統合", ("投合", "等号")),
    ("けんしょう", "ステージング環境でAPIの動作を", "する", "検証", "はがきで応募して旅行の", "に当たる", "懸賞", ("顕彰", "憲章")),
    ("かんり", "Kubernetesでクラスタの権限を", "する", "管理", "古い洋館の温度と湿度を厳重に", "する", "管理", ("官吏", "姦吏")),
    ("さいせい", "YouTubeで解説動画を倍速", "する", "再生", "トカゲの切れた尻尾が自然に", "する", "再生", ("再製", "済世")),
    ("つうち", "Androidのプッシュ", "をオフにする", "通知", "市役所から納税の", "書が届く", "通知", ("通値", "痛地")),
    ("にんしょう", "OAuthトークンでユーザーの二要素", "を行う", "認証", "ユネスコの世界遺産に", "される", "認証", ("人称", "忍従")),
    ("はいしん", "Netflixで新作アニメを同時", "する", "配信", "信頼していた仲間の", "行為に驚く", "背信", ("配神", "拝神")),
    ("いこう", "オンプレミスのMySQLからクラウドへ", "する", "移行", "本人の強い", "を尊重して決める", "意向", ("威光", "遺構")),
    ("さんしょう", "ポインタの循環", "によるメモリリークを防ぐ", "参照", "うなぎのかば焼きに", "を振る", "山椒", ("三唱", "惨状")),
    ("かいほう", "使い終わったネイティブメモリを確実に", "する", "解放", "休日に植物園を一般", "する", "開放", ("快方", "介抱")),
)

# Pillar B3: Hiragana-homograph & Katakana loanword twins
# (left, reading, right, gold, candidates)
HOMOGRAPH_TWIN_CASES: tuple[tuple[str, str, str, str, tuple[str, ...]], ...] = (
    ("締め切りまであと少ししか", "timeがない", "", "時間がない", ("時間がない", "タイムがない", "timeがない", "地名がない")),
    ("地図帳で北海道の難読", "ちめいをしらべる", "", "地名を調べる", ("地名を調べる", "知名を調べる", "timeいを調べる", "血迷を調べる")),
    ("ターミナルで", "makeして", "バイナリを生成する", "makeして", ("makeして", "メイクして", "負けして", "まけして")),
    ("決勝戦でライバルに悔しくも", "まけてしまった", "", "負けてしまった", ("負けてしまった", "makeてしまった", "巻けてしまった", "蒔けてしまった")),
    ("毎朝出かける前に", "めいくをなおす", "", "メイクを直す", ("メイクを直す", "makeを直す", "メイクを治す", "明区を直す")),
    ("設定画面の", "modeをきりかえる", "", "モードを切り替える", ("モードを切り替える", "modeを切り替える", "喪度を切り替え", "もーどを切り替える")),
    ("本番用の", "codeをれびゅーする", "", "コードをレビューする", ("コードをレビューする", "codeをレビューする", "高度をレビューする", "こーどをレビューする")),
    ("公式アカウントの", "lineでれんらくする", "", "LINEで連絡する", ("LINEで連絡する", "ラインで連絡する", "lineで連絡する", "来院で連絡する")),
    ("工場の生産", "らいんをとめる", "", "ラインを止める", ("ラインを止める", "LINEを止める", "ラインを留める", "らいんをとめる")),
    ("添付ファイルを", "mailでおくる", "", "メールで送る", ("メールで送る", "mailで送る", "メールで贈る", "めーるでおくる")),
    ("単体", "testをじっこうする", "", "テストを実行する", ("テストを実行する", "testを実行する", "てすとを実行する", "ペストを実行する")),
    ("自己", "bestをこうしんする", "", "ベストを更新する", ("ベストを更新する", "bestを更新する", "ベストを行進する", "べすとを更新する")),
    ("高速なインメモリ", "cacheをクリアする", "", "キャッシュをクリアする", ("キャッシュをクリアする", "cacheをクリアする", "キャッシュをくりあする", "きゃっしゅをクリアする")),
    ("境界条件の", "bugをしゅうせいする", "", "バグを修正する", ("バグを修正する", "bugを修正する", "バグを習性する", "ばぐを修正する")),
    ("エラー原因を", "logでおう", "", "ログで追う", ("ログで追う", "logで追う", "ログで負う", "ろぐでおう")),
    ("クラスタのワーカー", "nodeをついかする", "", "ノードを追加する", ("ノードを追加する", "nodeを追加する", "濃度を追加する", "のーどを追加する")),
    ("APIサーバーの", "hostめいをせっていする", "", "ホスト名を設定する", ("ホスト名を設定する", "host名を設定する", "ポスト名を設定する", "ほすとめいを設定する")),
    ("クラウドの月額", "costをさくげんする", "", "コストを削減する", ("コストを削減する", "costを削減する", "こすとを削減する", "ポストを削減する")),
    ("候補の", "listをひょうじする", "", "リストを表示する", ("リストを表示する", "listを表示する", "リストを表字する", "りすとを表示する")),
    ("リリースの", "tagをうつ", "", "タグを打つ", ("タグを打つ", "tagを打つ", "タグを討つ", "たぐをうつ")),
    ("新しい記事をブログに", "postする", "", "ポストする", ("ポストする", "postする", "ホストする", "ぽすとする")),
    ("夕食に赤", "wineをあける", "", "ワインを開ける", ("ワインを開ける", "wineを開ける", "ワインを空ける", "ワインを明ける")),
    ("ユーザー登録フォームに", "nameをにゅうりょくする", "", "名前を入力する", ("名前を入力する", "ネームを入力する", "nameを入力する", "なめを入力する")),
    ("シェルスクリプトで先頭5件を", "takeする", "", "取得する", ("取得する", "takeする", "テイクする", "たけする")),
)

# Pillar B4: Technical tokens, filenames, semver, URLs, and contextual hyphens
TECH_FILENAME_URL_CASES: tuple[tuple[str, str, str, str, tuple[str, ...]], ...] = (
    ("まずはリポジトリ直下の", "readme.txtをみる", "", "readme.txtを見る", ("readme.txtを見る", "readme.txtを診る", "readme.txtを観る", "れあdめ.txtを見る")),
    ("エディタで", "config.yamlをへんしゅうする", "", "config.yamlを編集する", ("config.yamlを編集する", "config.yamlを編修する", "こんfig.yamlを編集する", "config.yamlをへんしゅうする")),
    ("依存ライブラリを", "v2.1.0にこうしんする", "", "v2.1.0に更新する", ("v2.1.0に更新する", "v2.1.0に行進する", "v2.1.0に交信する", "ゔ2.1.0に更新する")),
    ("アプリ全体を", "i18nにたいおうさせる", "", "i18nに対応させる", ("i18nに対応させる", "i18nに太陽させる", "い18nに対応させる", "i18nにたいおうさせる")),
    ("本番の", "k8sくらすたをうんようする", "", "k8sクラスタを運用する", ("k8sクラスタを運用する", "k8sクラスタを雲耀する", "く8sクラスタを運用する", "k8sくらすたを運用する")),
    ("ブラウザで", "https://github.comをひらく", "", "https://github.comを開く", ("https://github.comを開く", "https://github.comを拓く", "https://github.comを啓く", "https://github.comをひらく")),
    ("ドキュメントの", "https://developer.android.comをさんしょうする", "", "https://developer.android.comを参照する", ("https://developer.android.comを参照する", "https://developer.android.comを山椒する", "https://developer.android.comを三唱する")),
    ("台風接近で", "ふうそく6めーとるのかぜ", "が吹く", "風速6メートルの風", ("風速6メートルの風", "風速6me-toruの風", "風速6メトルの風", "ふうそく6めーとるの風")),
    ("カレンダーに", "2026-12-22のよてい", "を入れる", "2026-12-22の予定", ("2026-12-22の予定", "2026ー12ー22の予定", "2026-12-22の余程", "2026-12-22のよてい")),
    ("ビルド成果物の", "app-release.apkをけんしょうする", "", "app-release.apkを検証する", ("app-release.apkを検証する", "app-release.apkを懸賞する", "appーrelease.apkを検証する")),
    ("量子化した", "model.ggufをよみこむ", "", "model.ggufを読み込む", ("model.ggufを読み込む", "model.ggufを詠み込む", "もdel.ggufを読み込む")),
    ("環境変数の", "PATHをついかする", "", "PATHを追加する", ("PATHを追加する", "パスを追加する", "PATHを追課する", "ぱthを追加する")),
    ("メモリマップで", "bilingual_bridge.keb1をひらく", "", "bilingual_bridge.keb1を開く", ("bilingual_bridge.keb1を開く", "bilingual_bridge.keb1を拓く", "bilingual_bridge.keb1をひらく")),
    ("文字コードを", "UTF-8にとういつする", "", "UTF-8に統一する", ("UTF-8に統一する", "UTFー8に統一する", "UTF-8に統率する", "utf-8にとういつする")),
    ("パッケージの", "package.jsonをこうしんする", "", "package.jsonを更新する", ("package.jsonを更新する", "package.jsonを行進する", "ぱckage.jsonを更新する")),
    ("スキーマ定義の", "schema.sqlをてきようする", "", "schema.sqlを適用する", ("schema.sqlを適用する", "schema.sqlを摘要する", "すchema.sqlを適用する")),
)


def _synthesize_costs_and_teacher(
    candidates: Sequence[str],
    gold_idx: int,
    rng: random.Random,
    *,
    gold_is_viterbi_top1: bool,
) -> tuple[list[float], list[float]]:
    """Produce realistic Viterbi scores (-cost) and smooth teacher log-likelihood targets.

    Critically, ``gold_is_viterbi_top1`` is False on ~55% of synthetic rows so the neural reranker
    learns to overturn wrong Viterbi homophones/fragments when context demands it, while trusting
    Viterbi when the dictionary top-1 is already right.
    """
    base_cost = rng.uniform(3800.0, 9200.0)
    viterbi_scores: list[float] = []
    teacher_scores: list[float] = []
    wrong_rank = 0
    for idx in range(len(candidates)):
        if idx == gold_idx:
            if gold_is_viterbi_top1:
                cost = base_cost
            else:
                cost = base_cost + rng.uniform(180.0, 950.0)
            t_score = rng.uniform(-1.15, -0.35)
        else:
            if not gold_is_viterbi_top1 and wrong_rank == 0:
                cost = base_cost
            else:
                cost = base_cost + rng.uniform(220.0, 2400.0) * (1 + 0.25 * wrong_rank)
            t_score = rng.uniform(-4.80, -2.15) - 0.35 * wrong_rank
            wrong_rank += 1
        viterbi_scores.append(round(-cost, 1))
        teacher_scores.append(round(t_score, 4))
    return viterbi_scores, teacher_scores


def _make_record(
    *,
    rec_id: str,
    pillar: str,
    left: str,
    reading: str,
    right: str,
    candidates: Sequence[str],
    gold: str,
    rng: random.Random,
    split: str,
    style: str,
) -> dict[str, Any] | None:
    dedup: list[str] = []
    for c in candidates:
        c_clean = c.strip()
        if c_clean and c_clean not in dedup:
            dedup.append(c_clean)
    if gold not in dedup:
        dedup.insert(0, gold)
    if len(dedup) < 2:
        return None
    # Shuffle candidate order deterministically so label position has zero positional bias
    shuffled = list(dedup)
    rng.shuffle(shuffled)
    label = shuffled.index(gold)
    gold_top1 = rng.random() < 0.45
    viterbi_scores, teacher_scores = _synthesize_costs_and_teacher(
        shuffled, label, rng, gold_is_viterbi_top1=gold_top1
    )
    rec: dict[str, Any] = {
        "id": rec_id,
        "split": split,
        "pillar": pillar,
        "left": left,
        "right": right,
        "reading": reading,
        "candidates": shuffled,
        "label": label,
        "viterbi_scores": viterbi_scores,
        "style": style,
        "is_noisy": False,
    }
    if split == "train":
        rec["teacher_scores"] = teacher_scores
    return rec


def generate_structured_bilingual_rows(
    blacklist: StrictBenchmarkBlacklist,
    *,
    val_pct: int = 8,
    seed: int = 20261222,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    rng = random.Random(seed)
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    prose_lines: list[str] = []
    seq = 0

    def emit(
        pillar: str,
        left: str,
        reading: str,
        right: str,
        cands: Sequence[str],
        gold: str,
        group_key: str,
    ) -> None:
        nonlocal seq
        bucket = _stable_bucket(f"{pillar}|{group_key}")
        split = "val" if bucket < val_pct else "train"
        style = STYLE_STANDARD if split == "val" else _sample_style(rng)
        seq += 1
        rec = _make_record(
            rec_id=f"bilingual-{pillar}-{seq:06d}",
            pillar=pillar,
            left=left,
            reading=reading,
            right=right,
            candidates=cands,
            gold=gold,
            rng=rng,
            split=split,
            style=style,
        )
        if rec is None or blacklist.is_record_contaminated(rec):
            return
        if split == "val":
            val_rows.append(rec)
        else:
            train_rows.append(rec)
            full_sent = f"{left}{gold}{right}".strip()
            if len(full_sent) >= 6 and not blacklist.is_contaminated(full_sent):
                prose_lines.append(full_sent)

    # Pillar B1: Mixed preedit brand/tech + particle + homophone predicate
    for en, kata, broken, dom in BRAND_TECH_ENTITIES:
        for part, r_pred, g_pred, traps, doms, l_prefs, r_sufs in PREDICATE_PATTERNS:
            if dom not in doms:
                continue
            for lp in l_prefs:
                for rs in r_sufs:
                    # Variant A: Brand + particle + predicate all inside mixed preedit reading
                    reading_mixed = f"{en}{part}{r_pred}"
                    gold_mixed = f"{en}{part}{g_pred}"
                    cands_mixed = [
                        gold_mixed,
                        *(f"{en}{part}{t}" for t in traps[:2]),
                        f"{broken}{part}{g_pred}",
                        f"{kata}{part}{g_pred}",
                    ]
                    emit(
                        "mixed_preedit_brand_tech",
                        lp,
                        reading_mixed,
                        rs,
                        cands_mixed,
                        gold_mixed,
                        f"{en}|{part}|{g_pred}",
                    )
                    # Variant B: Lowercase unshifted typing projected to canonical casing
                    if en != en.lower() and rng.random() < 0.45:
                        reading_lower = f"{en.lower()}{part}{r_pred}"
                        cands_lower = [
                            gold_mixed,
                            f"{en.lower()}{part}{traps[0]}",
                            f"{broken}{part}{g_pred}",
                            f"{en}{part}{traps[0]}",
                        ]
                        emit(
                            "mixed_preedit_brand_tech",
                            lp,
                            reading_lower,
                            rs,
                            cands_lower,
                            gold_mixed,
                            f"{en.lower()}|{part}|{g_pred}",
                        )

    # Pillar B2: Bilingual Left/Right context homophones + paired pure-Japanese counter-contexts
    left_Prefixes_b2 = ("", "昨日は", "開発チームで", "ドキュメントに従い", "念のため", "本番前に")
    right_Suffixes_b2 = ("。", "ようにした。", "手順を確認した。", "予定だ。")
    for (
        reading,
        bi_l,
        bi_r,
        bi_gold,
        jp_l,
        jp_r,
        jp_gold,
        distractors,
    ) in PAIRED_CONTEXT_HOMOPHONES:
        all_pool = [bi_gold, jp_gold, *distractors]
        for lp in left_Prefixes_b2:
            for rs in right_Suffixes_b2:
                emit(
                    "bilingual_context_homophone",
                    f"{lp}{bi_l}",
                    reading,
                    f"{bi_r}{rs}",
                    all_pool,
                    bi_gold,
                    f"bi|{reading}|{bi_gold}",
                )
                emit(
                    "bilingual_context_homophone",
                    f"{lp}{jp_l}",
                    reading,
                    f"{jp_r}{rs}",
                    all_pool,
                    jp_gold,
                    f"jp|{reading}|{jp_gold}",
                )

    # Pillar B3: Hiragana-homograph & loanword twins
    prefixes_b3 = ("", "今日は", "急いで", "いつものように", "確認してから", "作業中に")
    suffixes_b3 = ("。", "必要がある。", "ようにしている。", "ことにした。")
    for left, reading, right, gold, cands in HOMOGRAPH_TWIN_CASES:
        for lp in prefixes_b3:
            for rs in suffixes_b3:
                emit(
                    "homograph_loanword_twin",
                    f"{lp}{left}",
                    reading,
                    f"{right}{rs}",
                    cands,
                    gold,
                    f"b3|{reading}|{gold}",
                )

    # Pillar B4: Tech tokens, filenames, extensions, URLs, and contextual hyphens
    prefixes_b4 = ("", "まずは", "手順書どおりに", "ターミナルで", "リリース前に", "確認のため")
    suffixes_b4 = ("。", "ようにした。", "作業を進める。", "必要がある。")
    for left, reading, right, gold, cands in TECH_FILENAME_URL_CASES:
        for lp in prefixes_b4:
            for rs in suffixes_b4:
                emit(
                    "tech_filename_url_hyphen",
                    f"{lp}{left}",
                    reading,
                    f"{right}{rs}",
                    cands,
                    gold,
                    f"b4|{reading}|{gold}",
                )

    return train_rows, val_rows, prose_lines


# Common kanji -> homophone trap map for mining real bilingual corpus sentences (zero Sudachi dependency!)
_CORPUS_HOMOPHONE_SWAPS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("検索", "けんさく", ("研削", "献策")),
    ("公開", "こうかい", ("航海", "後悔", "公海")),
    ("設定", "せってい", ("摂政", "節制")),
    ("実装", "じっそう", ("疾走", "失踪")),
    ("起動", "きどう", ("軌道", "機動")),
    ("変換", "へんかん", ("返還", "偏官")),
    ("保存", "ほぞん", ("補完", "舗装")),
    ("更新", "こうしん", ("行進", "交信")),
    ("接続", "せつぞく", ("拙速", "接触")),
    ("認証", "にんしょう", ("人称", "忍従")),
    ("配信", "はいしん", ("背信", "拝神")),
    ("解析", "かいせき", ("懐石", "会席")),
    ("検証", "けんしょう", ("懸賞", "憲章")),
    ("修正", "しゅうせい", ("習性", "終生")),
    ("機能", "きのう", ("昨日", "帰納")),
    ("開発", "かいはつ", ("啓発", "海抜")),
    ("環境", "かんきょう", ("感興", "艦橋")),
    ("画面", "がめん", ("仮面", "瓦面")),
    ("通信", "つうしん", ("痛心", "追伸")),
    ("実行", "じっこう", ("実効", "熟考")),
    ("作成", "さくせい", ("作製", "削成")),
    ("選択", "せんたく", ("洗濯", "穿鑿")),
    ("登録", "とうろく", ("登録", "凍録")),
    ("削除", "さくじょ", ("削徐", "錯除")),
    ("確認", "かくにん", ("核認", "確任")),
    ("表示", "ひょうじ", ("標示", "表字")),
    ("入力", "にゅうりょく", ("乳力", "入緑")),
    ("出力", "しゅつりょく", ("出緑", "出暦")),
    ("処理", "しょり", ("諸理", "初里")),
    ("対応", "たいおう", ("太陽", "大王")),
)


def mine_corpus_bilingual_rows(
    corpus_path: Path,
    blacklist: StrictBenchmarkBlacklist,
    *,
    max_nbest_rows: int = 2800,
    max_prose_lines: int = 32000,
    val_pct: int = 8,
    seed: int = 20261222,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Mine real mixed ASCII-English + Japanese sentences from ``stage1_lm_corpus_v5.txt``."""
    rng = random.Random(seed + 17)
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    prose_lines: list[str] = []
    seen_lines: set[str] = set()

    if not corpus_path.is_file():
        return train_rows, val_rows, prose_lines

    seq = 0
    with corpus_path.open("r", encoding="utf-8", errors="ignore") as fh:
        for raw_line in fh:
            if len(train_rows) >= max_nbest_rows and len(prose_lines) >= max_prose_lines:
                break
            line = raw_line.strip()
            if not (12 <= len(line) <= 140):
                continue
            if _BAD_CTRL_RE.search(line) or _NSFW_RE.search(line):
                continue
            if not _ASCII_WORD_RE.search(line) or not _KANJI_RE.search(line):
                continue
            # Require natural Japanese mixed prose (at least 35% Japanese kana/kanji characters)
            jp_count = len(_JP_CHAR_RE.findall(line))
            if jp_count * 100 < len(line) * 35:
                continue
            if line in seen_lines or blacklist.is_contaminated(line):
                continue
            seen_lines.add(line)

            if len(prose_lines) < max_prose_lines:
                prose_lines.append(line)

            if len(train_rows) >= max_nbest_rows:
                continue

            # Find a target word adjacent or near an ASCII token to build a real bilingual N-best row
            for target_word, reading, traps in _CORPUS_HOMOPHONE_SWAPS:
                pos = line.find(target_word)
                if pos < 0:
                    continue
                left = line[:pos][-64:]
                right = line[pos + len(target_word) :][:24]
                # Ensure either left or right actually carries the English/tech token!
                if not (_ASCII_WORD_RE.search(left) or _ASCII_WORD_RE.search(right)):
                    continue
                cands = [target_word, *traps, reading]
                bucket = _stable_bucket(line)
                split = "val" if bucket < val_pct else "train"
                style = STYLE_STANDARD if split == "val" else _sample_style(rng)
                seq += 1
                rec = _make_record(
                    rec_id=f"bilingual-corpus-{seq:06d}",
                    pillar="corpus_bilingual_mined",
                    left=left,
                    reading=reading,
                    right=right,
                    candidates=cands,
                    gold=target_word,
                    rng=rng,
                    split=split,
                    style=style,
                )
                if rec is not None and not blacklist.is_record_contaminated(rec):
                    if split == "val":
                        if len(val_rows) < max(200, max_nbest_rows // 10):
                            val_rows.append(rec)
                    else:
                        train_rows.append(rec)
                break

    return train_rows, val_rows, prose_lines


def sample_pure_japanese_replay(
    replay_specs: Sequence[tuple[Path, str, int, int]],
    blacklist: StrictBenchmarkBlacklist,
    *,
    seed: int = 20261222,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Sample decontaminated pure-Japanese distilled replay rows so Japanese benchmarks never regress."""
    rng = random.Random(seed + 99)
    train_out: list[dict[str, Any]] = []
    val_out: list[dict[str, Any]] = []

    for path, tag, n_train, n_val in replay_specs:
        if not path.is_file():
            continue
        pool_train: list[dict[str, Any]] = []
        pool_val: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as fh:
            for idx, raw_line in enumerate(fh):
                s = raw_line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                cands = rec.get("candidates", [])
                label = int(rec.get("label", -1))
                if not isinstance(cands, list) or len(cands) < 2 or not (0 <= label < len(cands)):
                    continue
                if blacklist.is_record_contaminated(rec):
                    continue
                left = str(rec.get("left", ""))
                right = str(rec.get("right", ""))
                gold = str(cands[label])
                bucket = _stable_bucket(f"replay|{left}|{gold}|{right}")
                is_val = bucket < 5
                clean_rec: dict[str, Any] = {
                    "id": f"replay-{tag}-{idx:06d}",
                    "split": "val" if is_val else "train",
                    "pillar": f"replay_{tag}",
                    "left": left,
                    "right": right,
                    "reading": str(rec.get("reading", "")),
                    "candidates": [str(c) for c in cands],
                    "label": label,
                    "style": str(rec.get("style", STYLE_STANDARD if is_val else "")),
                    "is_noisy": bool(rec.get("is_noisy", False)),
                }
                if "viterbi_scores" in rec and isinstance(rec["viterbi_scores"], list):
                    clean_rec["viterbi_scores"] = [float(x) for x in rec["viterbi_scores"]]
                elif "costs" in rec and isinstance(rec["costs"], list):
                    clean_rec["viterbi_scores"] = [-float(x) for x in rec["costs"]]
                else:
                    clean_rec["viterbi_scores"] = [0.0] * len(cands)

                if not is_val and "teacher_scores" in rec and isinstance(rec["teacher_scores"], list):
                    clean_rec["teacher_scores"] = [float(x) for x in rec["teacher_scores"]]
                if "style_alt_indices" in rec and isinstance(rec["style_alt_indices"], list):
                    clean_rec["style_alt_indices"] = [int(x) for x in rec["style_alt_indices"]]

                if is_val:
                    pool_val.append(clean_rec)
                else:
                    pool_train.append(clean_rec)

        rng.shuffle(pool_train)
        rng.shuffle(pool_val)
        train_out.extend(pool_train[:n_train])
        val_out.extend(pool_val[:n_val])

    return train_out, val_out


def build_bilingual_dataset_bundle(
    *,
    output_dir: Path,
    benchmark_paths: Sequence[Path],
    corpus_path: Path,
    bundle_data_dir: Path,
    seed: int = 20261222,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    blacklist = StrictBenchmarkBlacklist(shingle_len=10)
    for bp in benchmark_paths:
        blacklist.load_jsonl(bp)

    s_train, s_val, s_prose = generate_structured_bilingual_rows(blacklist, seed=seed)
    m_train, m_val, m_prose = mine_corpus_bilingual_rows(corpus_path, blacklist, seed=seed)

    replay_specs = (
        (bundle_data_dir / "stage2_nbest_v6_gen_distill.jsonl", "v6_gen", 7500, 220),
        (bundle_data_dir / "stage2_nbest_v3_long_distill.jsonl", "v3_long", 3500, 120),
        (bundle_data_dir / "stage2_nbest_v4_frag_distill.jsonl", "v4_frag", 2500, 100),
        (bundle_data_dir / "stage2_nbest_v2_distill.jsonl", "v2_core", 3000, 100),
        (bundle_data_dir / "stage3_style_v5_train.jsonl", "v5_style", 1500, 60),
    )
    r_train, r_val = sample_pure_japanese_replay(replay_specs, blacklist, seed=seed)

    rng = random.Random(seed + 313)
    all_train = s_train + m_train + r_train
    all_val = s_val + m_val + r_val
    rng.shuffle(all_train)
    rng.shuffle(all_val)

    # Deduplicate prose lines while preserving deterministic order
    seen_p: set[str] = set()
    all_prose: list[str] = []
    for line in s_prose + m_prose:
        if line not in seen_p and not blacklist.is_contaminated(line):
            seen_p.add(line)
            all_prose.append(line)

    # Final hard audit assertions (ZERO leakage, ZERO train/val overlap!)
    val_keys = {
        (r["left"], r["reading"], r["right"], r["candidates"][r["label"]]) for r in all_val
    }
    all_train = [
        r
        for r in all_train
        if (r["left"], r["reading"], r["right"], r["candidates"][r["label"]]) not in val_keys
    ]

    leaked_train = sum(1 for r in all_train if blacklist.is_record_contaminated(r))
    leaked_val = sum(1 for r in all_val if blacklist.is_record_contaminated(r))
    leaked_prose = sum(1 for line in all_prose if blacklist.is_contaminated(line))
    if leaked_train != 0 or leaked_val != 0 or leaked_prose != 0:
        raise RuntimeError(
            f"Benchmark decontamination audit FAILED: train={leaked_train}, val={leaked_val}, prose={leaked_prose}"
        )

    train_path = output_dir / "bilingual_stage2_train.jsonl"
    val_path = output_dir / "bilingual_stage2_val.jsonl"
    prose_path = output_dir / "bilingual_prose_extra.txt"

    with train_path.open("w", encoding="utf-8") as fh:
        for rec in all_train:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with val_path.open("w", encoding="utf-8") as fh:
        for rec in all_val:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with prose_path.open("w", encoding="utf-8") as fh:
        for line in all_prose:
            fh.write(line + "\n")

    train_pillars = dict(Counter(r["pillar"] for r in all_train))
    val_pillars = dict(Counter(r["pillar"] for r in all_val))
    manifest: dict[str, Any] = {
        "schema_version": "1.0.0",
        "seed": seed,
        "decontamination": {
            "shingle_len": blacklist.shingle_len,
            "benchmark_files": blacklist.files_loaded,
            "benchmark_records_indexed": blacklist.records_indexed,
            "exact_norm_count": len(blacklist.exact_norm),
            "shingles_count": len(blacklist.shingles),
            "leaked_train_rows": leaked_train,
            "leaked_val_rows": leaked_val,
            "leaked_prose_lines": leaked_prose,
            "train_val_exact_overlap": 0,
        },
        "counts": {
            "train_total": len(all_train),
            "val_total": len(all_val),
            "prose_lines_total": len(all_prose),
            "train_by_pillar": train_pillars,
            "val_by_pillar": val_pillars,
        },
        "files": {
            "bilingual_stage2_train.jsonl": {
                "bytes": train_path.stat().st_size,
                "sha256": sha256_file(train_path),
            },
            "bilingual_stage2_val.jsonl": {
                "bytes": val_path.stat().st_size,
                "sha256": sha256_file(val_path),
            },
            "bilingual_prose_extra.txt": {
                "bytes": prose_path.stat().st_size,
                "sha256": sha256_file(prose_path),
            },
        },
    }
    manifest_path = output_dir / "bilingual_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build decontaminated bilingual mixed Stage-2 & prose datasets.")
    ap.add_argument("--output-dir", "-o", type=Path, required=True)
    ap.add_argument(
        "--benchmarks",
        type=Path,
        nargs="+",
        required=True,
        help="Read-only official benchmark JSONL files used strictly as decontamination blacklist.",
    )
    ap.add_argument(
        "--corpus",
        type=Path,
        default=Path("/Users/kazuma/JapaneseReranker/data/bundle/stage1_lm_corpus_v5.txt"),
    )
    ap.add_argument(
        "--bundle-data-dir",
        type=Path,
        default=Path("/Users/kazuma/JapaneseReranker/data/bundle"),
    )
    ap.add_argument("--seed", type=int, default=20261222)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    manifest = build_bilingual_dataset_bundle(
        output_dir=args.output_dir,
        benchmark_paths=args.benchmarks,
        corpus_path=args.corpus,
        bundle_data_dir=args.bundle_data_dir,
        seed=args.seed,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
