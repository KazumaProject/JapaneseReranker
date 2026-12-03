---
language:
  - ja
license: apache-2.0
library_name: transformers
base_model:
  - llm-jp/llm-jp-3-150m
tags:
  - japanese
  - ime
  - kana-kanji-conversion
  - reranker
  - gguf
  - llama.cpp
  - on-device
  - mobile
  - nazuna
pipeline_tag: text-generation
---

# 🌿 Nazuna（なずな）— On-Device Japanese IME Bidirectional Context Reranker

**Nazuna（なずな）** は、スマートフォン等の端末内（オンデバイス・完全オフライン）で高速に動作する超小型の日本語 IME 文脈リランカーモデルです。  
かな漢字変換の N-best 候補を **左文脈・右文脈・表記スタイル** に基づいて並べ替え、同音異義語の判別・濁音省略や誤字の救済・表記ゆれ（標準 / 漢字多め / かな多め）の制御を行います。

- **🌐 ブラウザデモ（インストール不要・完全ブラウザ内推論）**: [https://huggingface.co/spaces/KazumaNaka/nazuna-demo](https://huggingface.co/spaces/KazumaNaka/nazuna-demo)
- **📱 対応アプリ**: [Sumire Keyboard（スミレキーボード）](https://github.com/KazumaProject/MarkdownHelperKeyboard) Full Edition
- **⚖️ ライセンス**: Apache License 2.0（商用利用可・詳細は `LICENSE` および `NOTICE` を参照）

---

## モデル一覧 / Available Models

### 1. GGUF（スミレキーボード / `llama.cpp` 向け・推奨）

すべての GGUF ファイルには SentencePiece Unigram 用の `llama.cpp` メタデータ（`tokenizer.ggml.model = "t5"`, `add_bos_token = false`）を適用済みです。

| ファイル | パラメータ数 | 層数 / 語彙 | 量子化 | サイズ | 推奨用途 |
|---|---:|---|---|---:|---|
| `gguf/nazuna-xsmall-q4_k_m.gguf` | 33.4M | 6L / 16k | Q4_K_M | **20.9 MiB** | アプリ同梱・容量最優先 |
| `gguf/nazuna-xsmall-q8_0.gguf` | 33.4M | 6L / 16k | Q8_0 | **34.2 MiB** | 軽量・高速・高精度（ARM64 推奨） |
| `gguf/nazuna-small-q4_k_m.gguf` | 83.1M | 12L / 32k | Q4_K_M | **51.3 MiB** | 中容量・高精度バランス |
| `gguf/nazuna-small-q8_0.gguf` | 83.1M | 12L / 32k | Q8_0 | **85.0 MiB** | 最高精度（外部モデル読み込み推奨） |

### 2. Hugging Face SafeTensors（研究・追加学習・ONNX 変換向け）

| ディレクトリ | アーキテクチャ | 精度 | サイズ |
|---|---|---|---:|
| `xsmall/` | `LlamaForCausalLM` (6L, H=512, 16k Unigram, tied embeddings) | bfloat16 | 65 MiB |
| `small/` | `LlamaForCausalLM` (12L, H=512, 32k Unigram, untied embeddings) | bfloat16 | 161 MiB |

---

## ベンチマーク結果 / Evaluation Results

> 評価ベンチマーク（`AJIMEE`・`Anthy` 等）は学習データ生成パイプラインから明示的に除外しています。

### 精度（Top-1 Accuracy / スミレキーボード 3 層パイプライン統合評価）

| モデル | AJIMEE | Anthy（双方向） | Anthy（左文脈） | `@taku910` | CTX_E2E | Suite D（D1/D2/D3/D4/D5） | 正常入力誤補正 |
|---|---:|---:|---:|---:|---:|---|---:|
| **`nazuna-xsmall-q8_0.gguf`** | **73.0%** | 88.55% | 86.95% | 33 / 43 | 28 / 37 | 85.0 / 82.5 / 77.5 / 57.5 / 97.5% | **0 / 40** |
| **`nazuna-small-q8_0.gguf`** | 72.5% | **90.61%** | **88.32%** | **38 / 43** | **32 / 37** | **85.0 / 82.5 / 80.0 / 62.5 / 100.0%** | **0 / 40** |

### 実機推論速度・メモリ使用量（Google Pixel 6 / Tensor G1, ARM64 CPU 2 threads, K=8 候補）

| モデル | サイズ | ロード時間 | 推論 P50 (K=8) | 推論 P95 (K=8) | 追加メモリ (PSS) | アンロード時リーク |
|---|---:|---:|---:|---:|---:|---:|
| **`nazuna-xsmall-q8_0.gguf`** | 34.2 MiB | 44.1 ms | **33.7 ms** | **46.0 ms** | **+49.7 MB** | 0 MB |
| **`nazuna-small-q8_0.gguf`** | 85.0 MiB | 76.7 ms | **48.1 ms** | **83.9 ms** | **+116.2 MB** | 0 MB |

---

## スミレキーボード（Sumire Keyboard）での使い方

1. **Full Edition** には `nazuna-xsmall-q4_k_m.gguf`（20.9 MiB）が標準同梱されており、初期設定のまま自動で動作します。
2. より高精度な `nazuna-xsmall-q8_0.gguf` や `nazuna-small-q8_0.gguf` に切り替えたい場合：
   - 本リポジトリの `gguf/` から希望の `.gguf` ファイルを端末にダウンロードします。
   - スミレキーボードの設定 → **Nazuna（なずな）** → **Nazuna（なずな）モデルの読み込み元** → **外部の .gguf モデルを選択…** からファイルを選択すると、アプリ再起動なしで即座に切り替わります。
   - 元の内蔵モデルに戻したい場合は、同じメニューから **内蔵モデル（Nazuna XSmall）に戻す** を選びます。

---

## 技術仕様（開発者向け）/ Technical Specification

### 双方向 PROSE 条件付き対数尤度（Shared-Prefix Scoring）

Nazuna は任意の候補集合 $\{c_1, \dots, c_K\}$ に対し、左文脈 $L$（最大 64 文字）・右文脈 $R$（最大 24 文字）・表記スタイルタグ $s$ を用いて次の対数尤度（nat 単位）を計算します：

$$\text{score}(c_k) = \log P(c_k + R \mid \text{BOS}, s, L)$$

- `prefix = [BOS] + encode(style, leading_sp=True) + encode(clip_left(L, 64), leading_sp=True)` を 1 回だけ評価して KV キャッシュを全候補で共有できます。
- 候補部は `L` が空でない場合は先頭 `▁` なし、空の場合は先頭 `▁` ありで SentencePiece Unigram トークナイズします（`llama.cpp` の `t5` Unigram トークナイザーとトークン ID 完全一致）。

### 表記スタイルタグ（Style Prefix Tags）

| スタイル | プレフィックス文字列 | 傾向 |
|---|---|---|
| 標準（バランス） | `[表記:標準]` | 現代的な標準表記（例：`ください`・`よろしく`・`コーヒー`・`良い`） |
| 漢字多め（硬め） | `[表記:硬め]` | フォーマル・漢字寄り（例：`下さい`・`宜しく`・`珈琲`・`出来る`） |
| かな多め（やわらかめ） | `[表記:かな]` | やわらかいかな寄り（例：`きれい`・`いい`・`わかる`・`片づける`） |
| 指定なし | `""`（空文字列） | 純粋な文脈自然度優先 |

### PyTorch（`transformers`）での読み込み例

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo_id = "KazumaNaka/nazuna"
tokenizer = AutoTokenizer.from_pretrained(repo_id, subfolder="xsmall")
model = AutoModelForCausalLM.from_pretrained(repo_id, subfolder="xsmall")
```

---

## 制限事項 / Limitations

- Nazuna は **変換候補リランカー** であり、単独での自由文章生成や会話用 LLM として設計されていません。
- 辞書候補生成（Layer A）等の N-best 候補と組み合わせて使用することを前提としています。
- 学習データに含まれない固有名詞・新語は、ユーザー辞書や学習辞書による優先ルールと併用することを推奨します。

---

## ライセンス・謝辞 / License & Acknowledgements

本モデルは **Apache License 2.0** の下で公開されています（詳細は `LICENSE` および `NOTICE` を参照）。

- **ベースモデル**: [`llm-jp/llm-jp-3-150m`](https://huggingface.co/llm-jp/llm-jp-3-150m)（Apache License 2.0）を層・語彙剪定のうえ継続学習しています。
- **蒸留教師モデル**: [`llm-jp/llm-jp-3-1.8b`](https://huggingface.co/llm-jp/llm-jp-3-1.8b)（Apache License 2.0）および [`Qwen/Qwen2.5-7B`](https://huggingface.co/Qwen/Qwen2.5-7B)（Apache License 2.0）を知識蒸留の教師として使用しています。
- 作成者: Kazuma Naka (KazumaProject)
