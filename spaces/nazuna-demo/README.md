---
title: Nazuna（なずな）Web Demo
emoji: 🌿
colorFrom: green
colorTo: indigo
sdk: static
pinned: false
license: apache-2.0
models:
  - KazumaNaka/nazuna
---

# 🌿 Nazuna（なずな）ブラウザ完結 Web デモ

端末内日本語 IME 文脈リランカー **[Nazuna（なずな）](https://huggingface.co/KazumaNaka/nazuna)**（`XSmall` 33.4M / `Small` 83.1M・Apache License 2.0）を **ONNX Runtime Web (WebAssembly SIMD)** でブラウザ内で直接推論する公開デモです。

- 入力テキストはサーバーに一切送信されません（完全ブラウザ内推論）。
- `XSmall (33M, 16k vocab)` と `Small (85M, 32k vocab)` の両方に対応し、文脈変換・濁音省略救済・表記スタイル 4 モード比較をリアルタイムに試せます。
- モデル配布（GGUF / SafeTensors）・ベンチマーク・スミレキーボードでの導入手順は [KazumaNaka/nazuna](https://huggingface.co/KazumaNaka/nazuna) をご覧ください。
