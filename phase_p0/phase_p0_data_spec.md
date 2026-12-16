# Next-Generation Nazuna — データ設計書 (Phase P0 Data Specification)

---

## 1. 4 つの量的指標の厳格分離（混同禁止）

すべてのデータセット・実験報告において、以下の 4 指標を必ず分離して記録する：

| 指標 | 定義 | 意味 |
| :--- | :--- | :--- |
| **1. ユニーク文書数 (`unique_doc_hashes`)** | 元コーパスにおける NFKC 正規化後の独立ソース文書/文数 | 知識・文脈の多様性上限 |
| **2. ユニーク `(読み, 正解)` ペア数 (`unique_rg`)** | `(reading, gold)` の重複除去後件数 | 変換パターンの広さ（同ペアでも文脈・スタイル・教師分布が異なる場合は別価値を持つ） |
| **3. 実学習ターゲットトークン数 (`active_target_tokens`)** | 実際に損失が計算される候補・ターゲット側トークン総数 | 勾配信号の実効量（入力長・K・エポックの影響を正確に反映） |
| **4. 累積学習提示数 (`cumulative_presentations`)** | `optimizer_steps × effective_batch_size` | 再学習・アップサンプリングを含む延べ提示回数 |

---

## 2. 変換学習データの分布・品質・難易度設計（`15k → 4.8M` ネスト構造）

単純な件数増ではなく、すべてのスケーリングラング（`15k ⊂ 75k ⊂ 300k ⊂ 600k ⊂ 1.2M ⊂ 2.4M ⊂ 4.8M`）で以下の分布比率を厳密統制する：

| カテゴリ | 目標比率 | 長さ・文脈・品質管理ルール |
| :--- | :---: | :--- |
| **① 長文・複数文節（ニュース・Wikipedia・解説文・文語）** | 25% | `16〜48文字`、左文脈あり/なし均等。文節境界の難例・固有名詞・技術用語を包含 |
| **② 中長文・通常入力（一般文章・丁寧語・ビジネス）** | 20% | `9〜18文字`、左のみ 50% / 双方向 30% / 文脈なし 20%。日常 IME の中心分布 |
| **③ 短文節・文脈同音異義語（辞書曖昧度ベース抽出）** | 20% | `2〜8文字` + 前後実文脈（左のみ 45% / 双方向 40% / 右のみ 15%）。Anthy 型・ライブ打鍵の主戦場 |
| **④ 口語・日常会話・カタカナ外来語** | 12% | `8〜35文字`、話し言葉（`〜てる`, `〜ちゃう`）・現代固有名詞・外来語 |
| **⑤ 誤字・脱字・濁点省略＋クリーン誤改変防止ガード** | 10% | `v6_gen` 4 本柱拡張：濁点/促音省略 35%、12 キーフリック誤打救済 35%、クリーン正常入力保護 30% |
| **⑥ 部分入力・文途中断片（ライブ変換インクリメンタル）** | 5% | 文節途中の未完結入力（`v4_frag` 型）・右文脈付き途中編集 |
| **⑦ 表記スタイル対照ペア & Style-Bait 保護** | 8% | 意味バケット①〜⑥の **65% に `[表記:標準]`・25% に無タグ**を付与＋対照 `かな`/`硬め` ペアおよび内容動詞かな化 Style-Bait 負例 |

- **難易度層化**: Viterbi 圧勝の自明行（単一候補・スコア差極大）だけで水増しせず、かつ難例だけに偏らせて確率較正を壊さないよう、各ラングで **容易（Viterbi Top-1 正解）: 難例（Viterbi Top-1 誤り / 接戦）比率** を実測・統制する。
- **候補生成プール管理**: 学習データは **現行 `B5_HYBRID K=16`** および **統合 `A3 K=16`** プールをバージョン管理して生成する。**評価用データへの正解強制挿入は全面禁止**（`gold_in_nbest=false` をそのまま記録し、`Oracle@5/12/16/50` と `Gold Missing Rate` を分離評価）。

---

## 3. CPT・語彙構築コーパス設計（`0 / 20M / 100M / 300M / 1B` トークン）

ローカル再監査（[phase_p0_cpt_corpus_manifest.json](file:///Users/kazuma/.gemini/antigravity/brain/74934293-a0da-4e58-ab1d-51cb6db2286d/scratch/phase_p0/splits/phase_p0_cpt_corpus_manifest.json)）により、`phase08_lm_train_clean.txt`（`5,358,647` 行）から **P0 評価 7,000 件＋Style 評価 3 ファイル（`candidates[label]`・`style_alt_indices`）＋公式ベンチマーク原文（AJIMEE v1/v2 `original_text`・Anthy `sentence` 含む）＋LM Val** をすべて物理除外した学習専用コーパス **`phase_p0_cpt_train_clean.txt`**（`sha256=c925b144...c9a7b`, `5,212,080` 行）を生成し、独立再監査で **全 9 カテゴリ `0 leaks`** を実証した。以降の CPT・語彙構築・新規 Stage-2 データ生成はすべて本ファイルのみを入力とする：

| CPT 規模 | 使用コーパス出典 | ライセンス | ユニーク vs エポック | 必須リーク監査 |
| :--- | :--- | :--- | :---: | :--- |
| **`0` / `20M` / `100M`** | **物理隔離済み学習専用コーパス `phase_p0_cpt_train_clean.txt`** (`5,212,080` 行 / `206.6M` 文字 / 推定 `111.9M` [16k]・`104.7M` [32k] ユニークトークン、`sha256=c925b144...c9a7b`) | 既存内部バンドル（OSS 日本語コーパス由来） | **100% ユニーク (`<= 1.0 ep`)** | P0 評価 7,000 件＋Style 評価 3 ファイル (`259→0`)＋公式ベンチマーク原文＋LM Val に対し独立再監査 **0 リーク確定** |
| **`300M`** | 上記 `105–112M` + **追加オープン日本語コーパス ~200M トークン**（`wikimedia/wikipedia` `20231101.ja` 記事単位除外済 + `HuggingFaceFW/fineweb-2` `jpn_Jpan` 高品質サブセット または `llm-jp/llm-jp-corpus-v3` 公開サブセット） | CC BY-SA 4.0 / ODC-By 1.0 / Apache-2.0（出典・ライセンスをマニフェストへ明記） | **100% ユニーク (`1.0 ep`)** | 記事単位 10-gram shingle フィルタ（1 箇所でも公式ベンチマーク・P0 評価 7,000 件に一致する記事全体を削除）＋近似重複（MinHash/NFKC）除外 |
| **`1B`** *(条件付)* | 上記拡張コーパスから 1B ユニークトークン抽出（`100M→300M` で明確な改善傾きが実証された場合のみ実施） | 同上（商用・研究利用可ライセンスのみ） | **100% ユニーク (`1.0 ep`)** | 同上 |

---

## 4. データセット役割分離とリーク監査

| データセット | 用途 | 凍結状態 |
| :--- | :--- | :--- |
| `Train (15k..4.8M)` | Stage-2 学習専用 | Phase E1/E2 でネスト生成 |
| `BlindDev 3k` | モデル・手法選択専用（モデル盲検・客観層化） | **Phase P0 で SHA-256 凍結** |
| `StratCalib 2k` | β・温度・Imatrix 校正専用 | **Phase P0 で SHA-256 凍結** |
| `Holdout_P0 2k` | **最終評価のみ（選定・調整に一切使用禁止）** | **Phase P0 で SHA-256 凍結** |
| `AJIMEE v1 / v2 (dev/test)`・`Anthy (双方向/左のみ)` | **外部公式ベンチマーク（凍結後読み取り専用）** | 外部固定（改変・上書き禁止） |

---

## 5. Phase P0 凍結スプリット SHA-256 と E2E データ構築スループット（実測値）

マニフェスト：[phase_p0_splits_manifest.json](file:///Users/kazuma/.gemini/antigravity/brain/74934293-a0da-4e58-ab1d-51cb6db2286d/scratch/phase_p0/splits/phase_p0_splits_manifest.json)（`seed=20260401`, `gold_force_inserted=false`, `cross_split_doc_overlaps=0`, `post_audit_benchmark_leaks=0`）：

| スプリット | 件数（層化内訳） | SHA-256 | Oracle@5 / @12 / @16 | Gold Missing@16 | Viterbi Top-1 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **`blind_dev_3k.jsonl`** | `3,000` (`long 1000 / short 1000 / colloq 1000`) | `46c5922a4d9ec0a26c74064784d87e907bc2b6bab41c8f514dc99162996692e6` | `80.07% / 84.73% / 85.97%` | `14.03%` | `59.80%` |
| **`strat_calib_2k.jsonl`** | `2,000` (`long 667 / short 667 / colloq 666`) | `b4dcf6170bf17a17fd46d0b4a3c83f775446ff888ffd7a1f6aaf54f511a251c0` | `81.60% / 87.25% / 88.10%` | `11.90%` | `60.55%` |
| **`holdout_p0_2k_isolated.jsonl`** | `2,000` (`long 667 / short 667 / colloq 666`, **厳格隔離**) | `5d17c435bf9ce110dc7b82cd1704ccfc282c15106d8063eae66286e7db8b5c81` | `79.65% / 84.80% / 86.40%` | `13.60%` | `58.50%` |

- **混合分布 E2E パイプライン実測スループット**（ローカル Mac CPU・0 CU・`8,100` 件生成 / `7,917` ユニーク読み、`<=32` かな句読点分割、実 Viterbi コスト保持アサート通過）：
  - リーク索引読込：`0.03s` / コーパス抽出：`4.50s` / Sudachi 読み生成：`0.85s` (`9,583 rec/s`) / `KotlinBatchConverter` 候補生成（6t, `K=16`）：`25.32s` (`312.7 rec/s`) / フィルタ・重複除去・保存：`0.14s`
  - **E2E 実効速度（スキャン除く）= `307.9 rec/s`**（短文単体 `~1,940 rec/s` ではなく、混合長文を含む全体実測値）。
  - ローカル CPU 0 CU での所要時間見込み：**`1.2M` ≈ `65 分` / `2.4M` ≈ `130 分` / `4.8M` ≈ `260 分 (~4.3 時間)`**（教師推論の Colab A100 スループットは Phase E0 で別途実測）。

---

## 6. 物理隔離済み CPT・語彙・Stage-2 学習ファイルの個別監査証跡（v2.0・実測値）

原本：[phase_p0_cpt_corpus_manifest.json](file:///Users/kazuma/.gemini/antigravity/brain/74934293-a0da-4e58-ab1d-51cb6db2286d/scratch/phase_p0/splits/phase_p0_cpt_corpus_manifest.json)（[build_phase_p0_clean_cpt_corpus.py](file:///Users/kazuma/sumire-worktrees/nazuna-v2/python/data/build_phase_p0_clean_cpt_corpus.py)）。全除外入力ファイルで **100.0% のレコード抽出カバレッジ** を機械アサート済み：

### 6.1 除外対象ファイル別 抽出件数・SHA-256

| 区分 | ファイル | SHA-256（先頭12桁） | 総件数 | 抽出率 | `>=10字` 全文数 | 10-gram 数 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| P0 評価 | `blind_dev_3k.jsonl` | `46c5922a4d9e` | `3,000` | `100.0%` | `3,000` | `78,086` |
| P0 評価 | `strat_calib_2k.jsonl` | `b4dcf6170bf1` | `2,000` | `100.0%` | `2,000` | `53,304` |
| P0 評価 | `holdout_p0_2k_isolated.jsonl` | `5d17c435bf9c` | `2,000` | `100.0%` | `2,000` | `54,317` |
| Style 評価 | `stage3_style_val.jsonl` (`candidates[label]`) | `bc77ac2dabc3` | `845` | `100.0%` | `479` | `6,307` |
| Style 評価 | `stage3_style_v5_val.jsonl` (`candidates[label]`+`alt`) | `01c35b86d900` | `830` | `100.0%` | `500` | `6,038` |
| Style 評価 | `stage3_style_v5_bait_val.jsonl` (`candidates[label]`) | `4444e14ddd5c` | `300` | `100.0%` | `269` | `6,040` |
| 公式原文 | `ajimee.jsonl` (`sentence` 込) | `6772c18eff3c` | `200` | `100.0%` | `553` | `10,482` |
| 公式原文 | `anthy.jsonl` (`sentence` 込) | `05df9dfe6446` | `1,747` | `100.0%` | `1,279` | `9,225` |
| 公式原文 | `v1_evaluation_items.json` (`original_text` 込) | `e9eb668fd6aa` | `200` | `100.0%` | `553` | `10,482` |
| 公式原文 | `v2_evaluation_items.json` (`original_text` 込) | `69a0dde4c1f6` | `628` | `100.0%` | `1,236` | `27,147` |
| 公式入力 | `ajimee_v1_v2_inputs.jsonl` | `dbf4247abc16` | `628` | `100.0%` | `822` | `13,115` |
| 公式入力 | `anthy_inputs.jsonl` | `b4c5e526c8fb` | `1,747` | `100.0%` | `1,278` | `9,224` |
| LM Val | `phase08_lm_val_4k.txt` / `val_corpus.txt` | `11e14dce` / `1fc2c302` | `4,000` / `47,843` | `100.0%` | `4,000` / `47,816` | *(exact+hash)* |

### 6.2 工程別 学習入力ファイルの個別監査結果（すべて独立読戻し `0 leaks`）

- **① CPT / ② 語彙構築 入力コーパス**:
  - 出力：`artifacts_v4/phase_p0/phase_p0_cpt_train_clean.txt`（`sha256=c925b14470765218ec21246301e9dd4d092af268d6b5b0eb0a3d12fb4e9c9a7b`, `5,212,080` 行）
  - 除外合計：`146,567` 行 (`2.7351%`: `p0_doc_hash 7,000`, `p0_exact 2`, `p0_10gram 124,594`, `style_exact 269`, `style_10gram 9,692`, `bench_10gram 62`, `lm_val 4,948`)
  - **Style 評価 `>=10字` 全文一致の前後検証**：修正前ファイル (`3e4488fc...`) で `259` 種一致（`candidates[label]` のみ 258 種）→ 修正後ファイル (`c925b144...`) で **`0` 種一致**。全 9 カテゴリ **`total_leaks = 0`**。
- **③ Stage-2 既存再利用ファイル（全 6 ファイル個別監査＋物理クリーン出力 `artifacts_v4/phase_p0/stage2_clean/*_p0clean.jsonl`）**：

| Stage-2 ファイル | 元件数 (生 SHA-256 先頭12) | 元ファイル重複件数 | クリーン出力件数 | クリーン SHA-256（先頭12桁） | 独立再監査 |
| :--- | :---: | :---: | :---: | :--- | :---: |
| `stage2_nbest_v2_distill` | `300,000` (`9c63723d88a4`) | `6,633` *(bench exact 1 含む)* | **`293,367`** | `568e4d057e46` | **`0 leaks` PASS** |
| `stage2_nbest_v3_long_distill` | `35,000` (`21a7df7f3d1f`) | `1,330` | **`33,670`** | `d36ccd397c69` | **`0 leaks` PASS** |
| `stage2_nbest_v4_frag_distill` | `15,000` (`f40beee7a629`) | `345` | **`14,655`** | `e058f43f3c92` | **`0 leaks` PASS** |
| `stage2_nbest_v6_gen_distill` | `45,000` (`2aa9b6c709ea`) | `803` | **`44,197`** | `c9d47bef7ece` | **`0 leaks` PASS** |
| `stage3_style_v5_train` | `152,290` (`e242f34e0c80`) | `5,136` | **`147,154`** | `49b983254c1f` | **`0 leaks` PASS** |
| `train_148k_disjoint` | `148,000` (`09b0ab3cb2e6`) | `2,833` | **`145,167`** | `31a75a269815` | **`0 leaks` PASS** |

*(※ `data/bundle/*` 原本は無変更保持。D1 等で Stage-2 既存データを再利用する場合は、必ず上記 `artifacts_v4/phase_p0/stage2_clean/*_p0clean.jsonl` のみを使用する。)*
