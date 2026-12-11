# Addendum A1 to llama31-prereg-v1 (2026-12-10)

- **Code state:** Code hash `1532805c18d6`, tag `llama31-prereg-v1`. Only `scripts_dev/smoke_phase2.sh` differs (1 line: bf16 KL tolerance `1e-5 -> 1e-4`, outside `code_stamp.PATTERNS`). Audit A found no result-changing implementation bugs; all Phase-2 numbers (133/135 gate evals, 40 UQ passes, 10 flip runs) are frozen with no reruns.
- **Recipe parity:** Both Qwen2.5-7B and LLaMA-3.1-8B checkpoints use `skip_mult=0.0` (SpikeGuard off), `beta2=0.95`, and `aux_coef=0.01`; LLaMA uses `use_bos=True` (`[128000]`).
- **Measured numerical properties:** Exact bf16 router ties occur at 7–12% of top-k boundaries (`torch.topk` breaks low-index; pure tie-break flips 0.45–1.30% of holdout examples, net ≈ 0). Expert selection varies across 13.9–15.3% of token-module pairs under batch-shape changes.
- **Preregistered outcomes:**
  - **CARE:** Not reproduced on LLaMA (`-1.67` vs `fixed4` at `B=4`, 0/5 seeds); disagreement `D` tracks orthogonal-experts null `1 - sum(p_tilde^2)` (`r = 0.85–0.92`).
  - **Q1 (flip fidelity):** Not met (`2/20` at `kappa=0`, `8/20` at `kappa=0.25` on net harm; raw harm secondary; coarse-grid interpolation and full-vocab vs choice-restricted scoring caveats noted).
  - **Q2 (pooled UQ):** Not met (`u(w=0.5) ≈ 0.54–0.56` vs prompt-length `0.570`; bypass `0.235` sign-inverted). Per-task UQ and `k=0`-rate AUROC (`0.93–0.996`) are exploratory only.
  - **`rfa_k4_B4`:** `n=3` seeds (`s43, s45, s46`); `s42` and `s44` are `unreachable_high` at `u=1.0`.
- **Phase B pre-specification (additive, in `phase_b/` & `results_b/`):**
  - **B0b/B0c:** Measure batching noise floor `delta` (`ll_tokens` 8192/16384) and generation-scored accuracy for headline arms (`rfa_k8_bypass` vs `fixed-k`).
  - **B1:** Compare `rfa_k8_bypass` against `fixed_bypass`, `static_skip`, `random_skip_profile`, and `random_skip_uniform` matched to nominal `B=3`, claiming differences only when `|Delta| > delta`, 95% CI excludes 0, and `>= 4/5` seeds agree in sign.
