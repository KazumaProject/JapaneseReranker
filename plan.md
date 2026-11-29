確定した設計をすべて反映した、Antigravity 用の PLAN.md です。リポジトリ直下にそのまま保存して使えます。

# IME FIM Reranker 実装計画書 (PLAN.md)

## 1. プロジェクト概要
既存の日本語変換エンジン（`kotlin-kana-kanji-converter`）が出力した N-best 候補を、前後の文脈（双方向コンテキスト）を考慮してリランクする軽量オフラインニューラルモデルおよび C++ 推論エンジンを構築する。

### 目標スペック
- **アーキテクチャ:** FIM (Fill-in-the-Middle) 型小型 Causal LM（Llama 互換、約 35M パラメータ）
- **推論方式:** `llama.cpp` (GGUF) のマルチシーケンス KV キャッシュ共有による対数尤度スコアリング
- **レイテンシ目標:** P95 **30ms 以内**（Mac M2 CPU 4スレッドを主指標。50ms 超過時はタイムアウトし既存順位へフォールバック）
- **モデルサイズ:** **20MB 〜 45MB**（Q4_K_M / Q8_0 量子化後）
- **実行タイミング:** 確定変換・変換候補表示時に 1 回実行（パターン A）
- **推論時依存:** 形態素解析器（Sudachi 等）への依存ゼロ。GGUF モデル＋`llama.cpp` のみで動作

---

## 2. 環境の役割分担
- **Mac M2 (24GB):** コード実装・単体テスト・トークナイザ学習・データ生成・GGUF 変換/量子化・C++ ビルド・レイテンシ計測・AJIMEE-Bench / Anthy 評価
- **Google Colab (L4 / A100):** Stage 1 および Stage 2 の本番学習（Pure Python CLI スクリプトを薄いランチャーノートブックから実行、Drive または HF Hub で同期）
- **デバイス自動選択:** Python 学習・推論コードは `cuda` > `mps` > `cpu` を自動選択する。

---

## 3. モデル・トークナイザ・入力仕様

### トークナイザ (SentencePiece Unigram)
- **語彙数:** 12,000
- **設定:** `byte_fallback=True`, `split_by_unicode_script=True`（漢字・ひらがな・カタカナ・英数字をまたぐトークンを作らない）
- **特殊トークン:** `<PRE>`, `<SUF>`, `<READ>`, `<MID>`, `<END>`
- **読みの表記:** **ひらがな統一**（データ生成時にカタカナ→ひらがな正規化。長音記号 `ー` は維持）

### 入力フォーマット
```text
[共通プレフィックス]  <PRE>{前文脈}<SUF>{後文脈}<READ>{読み}<MID>
[候補部分]            {変換候補}<END>


⚬ 前文脈 (left): 最大 64 文字
⚬ 後文脈 (right): 最大 32 文字（文末入力時は空文字）

モデル構成 (configs/model_35m.json)

⚬ LlamaForCausalLM 互換
⚬ num_hidden_layers=6, hidden_size=512, num_attention_heads=8, num_key_value_heads=2 (GQA), intermediate_size=1376, vocab_size=12000

4. データ設計（OSS コーパスのみ使用）

ベースコーパス配合

1. FineWeb-2 (HuggingFaceFW/fineweb-2, jpn_Jpan, ODC-By): 55%（streaming 取得）
2. Wikipedia 日本語 (wikimedia/wikipedia, CC BY-SA 4.0): 25%
3. 青空文庫（現代仮名遣いフィルタ済, PD）: 10%
4. 雑談系 OSS コーパス（RealPersonaChat 等, CC BY-SA 4.0）: 10%

データリーク対策

⚬ AJIMEE-Bench (JWTD_v2 由来) および Anthy 評価コーパスとターゲット周辺 15 文字以上が一致する文は、学習データから事前に完全除外する。

Stage 1: 切り出し粒度と文脈ドロップ比率（Sudachi はオフライン生成のみ使用）

⚬ 切り出し粒度（Sudachi SplitMode.C）: 単一形態素 50% / 連続 2〜3 形態素の文節 35% / ひらがな・カタカナ語 15%
⚬ 文脈ドロップ比率: 前後あり 40% / 前のみ（後空）45% / 文脈なし 15%

Stage 2: N-best データ生成（kotlin-kana-kanji-converter 連携）

⚬ ユニーク読み・バッチキャッシュ方式:
  1. Python でユニークな読み一覧 (unique_readings.txt) を抽出
  2. Kotlin CLI (kotlin-kana-kanji-converter) で並列一括変換し、reading_to_nbest.jsonl を生成
  3. Python でキャッシュ辞書を引き、Stage 2 用 JSONL ({left, right, reading, candidates, label}) を生成
⚬ サンプリング比率: 既存エンジン誤変換（2〜10位に正解あり）60% / 既存エンジン正解かつ曖昧候補あり 30% / ひらがな・カタカナ正解 10%（Top-K に正解がないサンプルは除外）

5. 学習・スコア統合・評価設計

学習パイプライン

⚬ Step 1-A (Causal LM 事前学習): 生テキスト 5〜10 億トークン、seq_len=512、max_lr=1e-3、bf16
⚬ Step 1-B (FIM 継続学習): FIM データ 200〜400 万サンプル、seq_len=192、<MID> 以前を -100 マスク、max_lr=3e-4
⚬ Stage 2 (Listwise 微調整): N-best データ 15〜30 万サンプル。長さ正規化済み対数尤度 s_i = \frac{1}{\vert{}c_i\vert{}^\alpha} \sum \log P（\alpha=0.7）に対し \mathcal{L} = \text{CrossEntropy}(\mathbf{s}/\tau, y^+) + \lambda \mathcal{L}_{\text{LM}}(c^+)（\tau=1.0, \lambda=0.1）

スコア統合（推論時後処理）

⚬ 候補リスト内で Z-score 正規化したスコアを線形結合:
  S_final = w1 * Z(neural) + w2 * Z(viterbi)（重みは検証セットで最適化）

ベンチマーク評価 (AJIMEE-Bench / Anthy)

⚬ AJIMEE-Bench: 左文脈あり (100件) / 文脈なし (100件) / 全体 (200件) で許容解対応 (pred in acceptable_answers) 集計
⚬ Anthy: 評価コーパスでの精度および前後文脈あり/なし比較
⚬ 指標: Baseline Acc@1, Oracle Acc@K (Recall@K), Reranked Acc@1, MRR@5, Win/Loss/Tie 具体例ログ, CPU 4スレッド P50/P95 レイテンシ

6. リポジトリ構成

ime-fim-reranker/
├── PLAN.md
├── pyproject.toml
├── configs/
│   ├── tokenizer.yaml
│   ├── model_35m.json
│   └── train_stage2.yaml
├── notebooks/
│   └── run_colab_train.ipynb
├── kotlin-cli/                  # kotlin-kana-kanji-converter バッチ変換CLI
├── python/
│   ├── utils/
│   │   └── device.py            # cuda > mps > cpu 自動選択
│   ├── tokenizer/
│   │   └── train_tokenizer.py
│   ├── data/
│   │   ├── converters/
│   │   │   ├── base.py
│   │   │   ├── mock_converter.py
│   │   │   └── kotlin_cli_converter.py
│   │   ├── generate_fim.py
│   │   └── generate_nbest.py
│   ├── train/
│   │   ├── train_stage1_lm.py
│   │   ├── train_stage1_fim.py
│   │   └── train_stage2.py
│   ├── eval/
│   │   ├── benchmark_ajimee.py
│   │   └── benchmark_anthy.py
│   └── export/
│       └── convert_to_gguf.sh
├── cpp/
│   ├── CMakeLists.txt           # llama.cpp コミット固定、Metal ON/OFF両対応
│   ├── include/reranker.hpp
│   ├── src/
│   │   ├── reranker.cpp
│   │   └── main_cli.cpp         # Python評価スクリプトから呼ぶJSONL CLI
│   └── tests/
│       ├── test_reranker.cpp
│       └── bench_reranker.cpp
└── tests/
    └── fixtures/sample_corpus.txt


7. フェーズ別実装計画と完了条件 (DoD)

Phase 1: プロジェクト初期化・デバイス設定・トークナイザ

⚬ 実装: ディレクトリ構成、pyproject.toml、python/utils/device.py、train_tokenizer.py（split_by_unicode_script=True, byte_fallback=True, 特殊トークン5種）、HF PreTrainedTokenizerFast 保存/ロード。
⚬ DoD: sample_corpus.txt で学習し、<PRE>昨日<SUF>へ行った<READ>はし<MID>橋<END> が特殊トークン1トークン扱い＆完全復元される pytest が Mac M2 で通ること。

Phase 2: データ生成パイプライン & 変換器インターフェース

⚬ 実装: converters/base.py、mock_converter.py、kotlin_cli_converter.py、generate_fim.py（粒度50/35/15%、文脈ドロップ40/45/15%、ひらがな正規化、リーク除外）、generate_nbest.py（ユニーク読みキャッシュ方式）。
⚬ DoD: ダミーコーパスから Stage 1 / Stage 2 JSONL が生成でき、文字数上限・ラベル整合性・リーク除外の pytest が通ること。

Phase 3: 小型モデル定義 & Stage 1 学習 (LM → FIM)

⚬ 実装: configs/model_35m.json、train_stage1_lm.py、train_stage1_fim.py（<MID> 以前 -100 マスク）。
⚬ DoD: ダミーデータで両スクリプトが 10 ステップ完走し、Loss が低下し、HF 形式で保存・再ロードできること。

Phase 4: Stage 2 学習 (Listwise) & Colab ランチャー & 評価スクリプト

⚬ 実装: train_stage2.py（Listwise Cross-Entropy + LM Loss）、notebooks/run_colab_train.ipynb、benchmark_ajimee.py、benchmark_anthy.py。
⚬ DoD: ダミーデータで Stage 2 が完走し、両ベンチマークスクリプトが Markdown テーブル（Baseline / Oracle / Reranked / MRR@5）と Win/Loss ログを出力できること。

Phase 5: GGUF 変換・量子化パイプライン

⚬ 実装: convert_to_gguf.sh（HF → FP16 GGUF → Q8_0 / Q4_K_M 量子化）と特殊トークン保持のスモークテスト。
⚬ DoD: Phase 3/4 のモデルから .gguf が生成でき、サイズ確認とロードテストが通ること。

Phase 6: C++ 推論エンジン (llama.cpp マルチシーケンス) & 最終検証

⚬ 実装: llama.cpp コミット固定の CMakeLists.txt、reranker.hpp/.cpp（seq_id=0 Prefill → llama_kv_cache_seq_cp → 1バッチ llama_decode → llama_kv_cache_seq_rm）、main_cli.cpp、test_reranker.cpp、bench_reranker.cpp。
⚬ DoD: C++ 版と Python 版の候補順位が一致し、Mac M2 CPU 4スレッドでの P50/P95 レイテンシ計測、および GGUF モデルでの AJIMEE-Bench 評価が完走すること。


---
