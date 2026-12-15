# Nazuna / Reranker Engineering Rules

1. **Never hand over an unverified Colab notebook or training script.**
   - Before uploading or asking the user to run any Colab notebook:
     - Verify every Google Drive folder parent chain, exact file path, and filename via `gdrive readonly info` / `ls`.
     - Verify every tarball layout with `tar -tzf`.
     - Run a local E2E dry-run of EVERY stage, CLI flag combination, and model config using the ACTUAL uploaded archive's schema before pushing or uploading.
     - Validate generated notebook Python code with `ast.parse()`.
     - Stream subprocess stdout+stderr live via `subprocess.Popen(..., stdout=subprocess.PIPE, stderr=subprocess.STDOUT)` — never hide errors inside silent `subprocess.run`.
     - Assert all required Drive files upfront before spending GPU time, and always wrap execution in `try/finally` calling `google.colab.runtime.unassign()`.
     - Reload and visually verify the updated notebook in the Colab browser tab before handing it over.

2. **Official Benchmark Discipline (Zero Leakage, Zero Synthetic Claims).**
   - Always evaluate and report on **AJIMEE v1**, **AJIMEE v2 (ALL / dev / test)**, and **Anthy (Bidirectional & Left-Only)** — NEVER claim accuracy gains from internal Val alone.
   - NEVER use AJIMEE or Anthy for training, teacher scoring, Fusion `beta` calibration, hyperparameter tuning, or hardcoded rules.
   - NEVER relax evaluation criteria when a target is not yet met.
