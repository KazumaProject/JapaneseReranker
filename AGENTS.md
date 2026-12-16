# Nazuna / Reranker Engineering Rules

1. **Never hand over an unverified Colab notebook or training script (Proof-Mandatory Gate).**
   - Before asking the user to run any Colab notebook or external script:
     - Verify every Google Drive folder parent chain, exact file path, and filename via `gdrive readonly info` / `ls`, and verify every tarball layout with `tar -tzf`.
     - After `git push` and Drive upload, run a **fresh remote `git clone`** E2E dry-run of EVERY stage, EVERY method branch, and EVERY model config against the **ACTUAL Drive files/archives** on **GPU/MPS with `bfloat16` autocast actively exercised** (verifying zero device mismatches, zero BF16/FP32 dtype mismatches, and non-zero gradients on all trainable heads).
     - Validate the Drive-hosted notebook's Python cells with `ast.parse()` and confirm exact CLI flag / path / branch parity.
     - Stream subprocess stdout+stderr live via `subprocess.Popen(..., stdout=subprocess.PIPE, stderr=subprocess.STDOUT)` — never hide errors inside silent `subprocess.run`.
     - Assert all required Drive files upfront before spending GPU time, and always wrap execution in `try/finally` calling `google.colab.runtime.unassign()`.
     - Reload and visually verify the updated notebook in the Colab browser tab before handing it over.
     - Always include the verbatim E2E proof (cloned commit hash, real Drive file sizes, per-stage `rc=0` log) when handing the notebook to the user — never hand over anything unverified.

2. **Official Benchmark Discipline (Zero Leakage, Zero Synthetic Claims).**
   - Always evaluate and report on **AJIMEE v1**, **AJIMEE v2 (ALL / dev / test)**, and **Anthy (Bidirectional & Left-Only)** — NEVER claim accuracy gains from internal Val alone.
   - NEVER use AJIMEE or Anthy for training, teacher scoring, Fusion `beta` calibration, hyperparameter tuning, or hardcoded rules.
   - NEVER relax evaluation criteria when a target is not yet met.
