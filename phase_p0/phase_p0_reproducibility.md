# Next-Generation Nazuna — 完全再現性仕様書 (Phase P0 Reproducibility Specification)

本仕様書は、**第三者がクリーン環境から一度の手順実行で、学習・評価・量子化・GGUF 出力を定義済みの許容誤差内で完全に再現する**ための必須要件と機械的契約を定義する。

---

## 1. バージョン固定・環境管理

| 管理項目 | 固定仕様 | 確認・保存方法 |
| :--- | :--- | :--- |
| **Git Commit Hash** | `nazuna-v2` (`feature/nazuna-v3`) および `Sumire` (`feature/nazuna-sumire-v2`) の完全 40 桁 SHA を全実行ログ・マニフェストへ記録 | `git rev-parse HEAD` + `git status --porcelain`（clean 必須） |
| **Python 依存関係** | `uv.lock`（[nazuna-v2/uv.lock](file:///Users/kazuma/sumire-worktrees/nazuna-v2/uv.lock)）で全 wheel/commit を固定 | `uv sync --frozen` |
| **C++ / llama.cpp** | `third_party/llama.cpp` サブモジュール SHA + CMake フラグ（`-DGGML_KLEIDIAI=ON` / ARM64 Release）を固定 | `git -C third_party/llama.cpp rev-parse HEAD` |
| **ベースモデル & Tokenizer** | HF Model ID + **Exact Revision Commit SHA**（例：`llm-jp/llm-jp-3-150m`, `Qwen/Qwen3-14B-Base`, `Qwen/Qwen2.5-14B`, `llm-jp/llm-jp-3.1-13b`）を config へ固定 | `revision` 明示＋`tokenizer.json` / `tokenizer.model` の SHA-256 記録 |
| **Sumire 変換辞書** | `japanese_keyboard_dictionary_assets.zip` の SHA-256 をデータ生成マニフェストへ記録 | `shasum -a 256` |

---

## 2. データセット・出典・ライセンス・リーク監査

- **マニフェスト必須項目**: 全生成データセット（`BlindDev 3k`, `StratCalib 2k`, `Holdout_P0 2k`, 各スケーリングラング `15k..4.8M`, CPT コーパス, 教師スコアキャッシュ）に対し、以下を JSON マニフェストへ保存する：
  - `path`, `sha256`, `record_count`, `unique_reading_gold_pairs`, `unique_doc_hashes`, `active_target_tokens`, `source_name`, `license`, `seed`, `converter_dict_sha256`, `leak_audit_result`
- **多段階リーク監査（全ステージ必須）**:
  - 対象：CPT コーパス、語彙構築コーパス、Stage-2 学習データ、合成誤字/スタイルデータ、教師スコアキャッシュ。
  - 検査対象：AJIMEE v1 (`200`)、AJIMEE v2 (`628`)、Anthy (`1,747`)、Suite D、CleanSentenceRegression、`BlindDev 3k`、`StratCalib 2k`、隔離 `Holdout_P0 2k`。
  - 検査手法：**① 完全一致**、**② NFKC 正規化一致**、**③ 10 文字スライディングウィンドウ shingle 一致**、**④ 元文書ハッシュ (`doc_hash`) 単位の隔離**（1 文でも一致した文書全体を除外）。
- **上書き禁止**: 既存のモデル（`v6_xsmall`, `v6_small`）、データ（`data/bundle/*`）、ベンチマーク結果（`benchmarks/*`）を一切上書きしない。新規成果物は必ず `run_id` / Phase 階層ディレクトリへ書き出す。

---

## 3. 乱数シード・チェックポイント・Resume・CU 記録

- **Random Seed 管理**: データサンプリング (`seed=20260401`)、学習 (`seed ∈ {101, 202}` の 2-Seed 本学習)、Bootstrap 評価 (`seed=42`, `4,000 resamples`) をすべて設定 YAML/JSON に固定し、`torch.manual_seed` / `random.seed` / `numpy.random.seed` を一括初期化。
- **機械可読設定ファイル**: すべての実験は CLI 裸引数ではなくバージョン管理された YAML/JSON 設定ファイル（`configs/p10_*.yaml`）＋実行時の完全解決済み設定スナップショット (`resolved_config.json`) を出力ディレクトリに保存。
- **Checkpoint & Atomic Resume**:
  - 学習：一定ステップごとに原子的に（一時ディレクトリ書込 → rename）`model + optimizer + scheduler + rng_state + step` を Drive 永続化。再起動時は最新ステップから厳密再開。
  - 教師採点：コンテンツアドレス（`sha256(left|reading|right|candidates)`）付き JSONL/Parquet へチャンク追記し、途中中断時は完了済みハッシュを自動スキップ。
- **CU 消費ログ**: [phase_p0_cu_budget.json](file:///Users/kazuma/sumire-worktrees/nazuna-v2/phase_p0/phase_p0_cu_budget.json) の `cu_log_schema` に従い、全 Colab ランで開始/終了時刻・GPU 種別・前後 CU・実測スループット・終了コードを JSONL 記録する。

---

## 4. クリーン環境からの一括再現手順（One-Shot Reproduction Command）

```bash
# 1. Clean clone & pinned environment
git clone --branch feature/nazuna-v3 <REPO_URL> nazuna-repro
cd nazuna-repro && git checkout <PINNED_COMMIT_SHA>
uv sync --frozen

# 2. Verify P0 contracts, split hashes & zero-leak audit
.venv/bin/pytest -q tests/test_phase_p0_contracts.py tests/test_v3_prose.py tests/test_precompute_teacher.py tests/test_stage2_v7.py tests/test_stage2_and_eval.py

# 3. Build frozen P0 evaluation splits & verify SHA-256 against manifest
.venv/bin/python -m python.data.build_phase_p0_splits \
  --corpus <CLEAN_CORPUS_TXT> \
  --kotlin-cli scripts/kotlin_cli_batch.sh \
  --benchmarks benchmarks/ajimee.jsonl benchmarks/anthy.jsonl <AJIMEE_V2_JSONL> <ANTHY_K16_JSONL> \
  --output-dir artifacts/repro_splits --seed 20260401

# 4. Run full CPT -> Teacher Score -> Stage-2 -> Imatrix GGUF Export -> Eval (Phase E3/E5)
# (Populated with winning YAML config after Phase E1/E2 completion)
# .venv/bin/python -m python.train.run_e2e_repro --config configs/winning_lite_or_high.yaml
```

---

## 5. 再現性の許容誤差と合格基準（[phase_p0_gates.json](file:///Users/kazuma/sumire-worktrees/nazuna-v2/phase_p0/phase_p0_gates.json) 同期）

| 検証項目 | 合格基準（許容誤差） | 備考 |
| :--- | :--- | :--- |
| **同シード再評価（推論決定性）** | 完全一致（Top-1 差 `0.00pt`, スコア差 `< 1e-5 nat`） | 同点時は候補インデックス小（Sumire Viterbi 上位）を優先 |
| **同一精度 Python ↔ C++ パリティ** (`FP32/FP16` vs `GGUF F16`) | `raw_mae <= 0.005 nat`, `centered_mae <= 0.005 nat`, `Top-1 >= 99.5%`, `全順位 >= 98.0%` | 非 v3・v3 両方 × `style="none"` / `"standard"` 両方で必須 |
| **量子化劣化** (`F16` vs `Q8_0` / `Q4`) | `Q8_0`: Pure/Fused 劣化 `<= 0.3pt`, `Top-1 >= 98.5%`<br>`Q4`: Pure `<= 1.0pt`, Fused `<= 0.5pt`, `Top-1 >= 96.0%` | 数値パリティと厳格に分離して報告 |
| **クリーン環境再学習（Phase E5）** | `BlindDev 3k` Top-1 差 `<= 0.35pt`, Val PPL 相対差 `<= 1.0%` | 同一コミット・同一データ SHA-256・同一シード |

---

## 6. Phase P0 ベースライン固定レコード（実測記録）

| 項目 | 値 / 証拠ファイル |
| :--- | :--- |
| `nazuna-v2` ベース HEAD (`feature/nazuna-v3`) | `d46f5205acb7c35eef8a5bbb428c27ec8100dca0` *(+ Phase P0 ローカル修正・spec 追加)* |
| `feat-numeral-lattice-injector` ベース HEAD (`feature/nazuna-sumire-v2`) | `f5aaeaf44bff657ea73388a9da0a1dc31cd18de7` *(+ Phase P0 C++ v3 同期・`t=2` 修正)* |
| `SumireGeminiSandbox` / `JapaneseReranker` | **無変更維持**（検証済） |
| Python 契約テスト (`pytest`) | `27 passed, 0 failed`（混在 `K=2 & K=3` `ScoreAnchor` 本番 `train_stage2()` CPU/MPS BF16 回帰＋Style `candidates[label]`・公式原文抽出カバレッジ契約テスト込） |
| Sumire 単体テスト (`:app:testFullStandardDebugUnitTest` & `:app:testLiteStandardDebugUnitTest`) | `BUILD SUCCESSFUL` (`PreeditStateOrderingContractTest`, `ImeServiceInvariantContractTest`, `PreeditCompositionStateTest`, `BeamRerankScoreReuseTest`, `JointCandidatePoolBuilderSelectionModeTest`) |
| 同一精度 Python ↔ C++ パリティ (`PyTorch FP32` vs `C++ F16`) | **全 8/8 組合せ Top-1 一致率 `100.00%`**（`v6_xsmall`, `v6_small`, `H_B_v3`, 旧語彙 `H_B3_32k_v3` × `none`/`standard`）。※クリーンコーパス再生成版 `H-B3_32k_clean`（旧版から 21 トークン入替、`tokenizer.json sha256=cef82d9d...1110`）は **パリティ・Pixel 6 ともに未計測** として旧版測定値を一切引き継がない |
| 凍結スプリット SHA-256 | `blind_dev_3k`: `46c5922a...692e6` / `strat_calib_2k`: `b4dcf617...251c0` / `holdout_p0_2k_isolated`: `5d17c435...b5c81`（0 リーク・0 文書重複、[phase_p0_splits_manifest.json](file:///Users/kazuma/.gemini/antigravity/brain/74934293-a0da-4e58-ab1d-51cb6db2286d/scratch/phase_p0/splits/phase_p0_splits_manifest.json)） |
| 物理隔離済み CPT・語彙・Stage-2 学習ファイル | CPT/語彙：`phase_p0_cpt_train_clean.txt` (`sha256=c925b144...c9a7b`, `5,212,080` 行, Style `259→0`, 全 9 カテゴリ `0 leaks`)；Stage-2 既存 6 ファイル：`stage2_clean/*_p0clean.jsonl` 全 6 件個別独立再監査 `0 leaks`（[phase_p0_cpt_corpus_manifest.json](file:///Users/kazuma/.gemini/antigravity/brain/74934293-a0da-4e58-ab1d-51cb6db2286d/scratch/phase_p0/splits/phase_p0_cpt_corpus_manifest.json) / [phase_p0_vocab_audit.json](file:///Users/kazuma/.gemini/antigravity/brain/74934293-a0da-4e58-ab1d-51cb6db2286d/scratch/phase_p0/splits/phase_p0_vocab_audit.json)） |
