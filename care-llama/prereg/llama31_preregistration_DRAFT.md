# LLaMA-3.1-8B — CARE / RFA Phase-2 preregistration (v1)

Locked 2026-10-24T06:09:10Z at worktree commit cf44ca3 (branch llama31; Qwen base commit 0963513). Code hash 1532805c18d6.
Written BEFORE any LLaMA training, gate, flip-rate, UQ/OOD or paired-test result exists. A GPU infrastructure smoke (memory, throughput, padding sanity)
follows the lock; nothing from it is used for a claim. The authors HAVE SEEN the Qwen2.5-7B Phase-2 results (section 6): this is not a blind replication of them.

## 1. Fixed setup
- Backbone meta-llama/Llama-3.1-8B @ d04e592bb4f6aa9cfee91e2e20afa771667e1d4b: base model, no chat template, bf16 frozen, SDPA. Weights manifest sha256 6db9af950564...
- MoE-LoRA on mlp.{gate_proj,up_proj,down_proj} of all 32 layers = 96 injection points; N=16, r=8, alpha=16, per-module router, expert dropout 0.05;
  238,026,752 trainable parameters (verified on the meta-device model).
- Training = Qwen "Recipe B": fixed top-4 + Switch load-balancing loss (0.01), AdamW lr 2e-4 cosine, betas (0.9, 0.95), warmup 3%, clip 1.0, weight decay 0,
  SpikeGuard off (non-finite steps skipped), watchdog off, batch 16 (no accumulation, no checkpointing), 3 epochs = 31,578 steps on 168,420 examples.
  First-seed health gate: final held-out loss <= 0.25 and exact match >= 90.
- Data: LLM-Adapters commonsense_170k; holdout 2,000 (split seed 1234, sha256 2715492bdb3b...); the 8 official test sets;
  OOD = the frozen MMLU-far file (1,000 examples, sha256 df321f60cd4b..., byte-exact to the ARC template, identical to the Qwen run).
- Tokenization: BOS on everywhere ([128000]); pad <|finetune_right_pad_id|> (128004); EOS 128001; prompt and answer tokenized separately (identical to joint
  tokenization on 2000/2000 checked examples); training max_len 256 with BOS-preserving left truncation; evaluation never truncates.
- Scoring: accuracy = mean log-probability over choice tokens (LL). UQ uses summed log-probability (MSP over choices). Generation scoring: fixed top-4 only.
- Seeds 42, 43, 44, 45, 46. ALL are analysed; none is dropped, re-rolled or replaced. 5 seeds is low power (the paper uses 3).

## 2. Arms
- Fixed top-k, k in {1,2,3,4,6,8} (LL, 8 tasks).
- Calibrated gates at B in {2,3,4} (bisection thermostat on a seeded 600-example holdout subsample, tol 0.02, knobs per checkpoint):
  rfa_k8, rfa_k4, rfa_k8_bypass (kappa=0.25), care, nucleus, entropy, random_matched_rfa_k8, random_two_point, contrib.
- UQ passes (ID = 8 test sets pooled, OOD = frozen MMLU-far): fixed4, care B4, rfa_k8 B4/B3/B2, fixed3, fixed2, rfa_k8_bypass B3.
- Flip-rate analysis (holdout, teacher-forced, reference = fixed top-4): RFA ref 4 and 8, kappa in {0, 0.25}, epsilon sweep, fixed k in {1,2,3,6,8}, ALL FIVE seeds
  (extension: the Qwen run used seed 42 only).

## 3. Confirmatory questions (all thresholds below are new in v1 and fixed before any LLaMA result)
Q1 Fidelity. At matched achieved k-bar in [2,3] (linear interpolation inside the swept range), RFA without bypass (rfa_k4 and rfa_k8, kappa=0) has strictly lower
   example-flip % AND strictly lower harm % (reference-correct -> arm-wrong) than fixed k=2 and k=3, pooled over seeds AND individually in >= 4 of 5 seeds.
   (Refines the Qwen criterion "net harm strictly lower"; harm is interpolated in k-bar by the analysis script.) Not met => reported as "not supported".
Q2 Uncertainty. Primary metric: OOD-AUROC of u(w=0.5) on MMLU-far (OOD positive). Estimand: per-seed paired difference RFA - fixed-k at the same nominal B
   (B=2,3,4) and CARE - fixed-k at B=4; report mean +- sample std over seeds and the number of seeds with delta > 0. No RFA > CARE claim is made (difference reported).
   1-MSP and the prompt-length confound are always shown beside u(w=0.5); u is called better than MSP only if its AUROC exceeds 1-MSP in the same seeds.
Q3 Accuracy at matched compute. Macro LL accuracy, paired bootstrap over test examples per seed, versus (a) entropy and nucleus at the same B,
   (b) the fixed-k frontier at the same ACHIEVED test-set k-bar, (c) CARE at the same B. An advantage is claimed only if delta > 0 in >= 4 of 5 seeds and the
   per-seed 95% CI excludes 0 in >= 3 seeds.

## 4. Reporting rules
- Always report achieved test-set k-bar and the non-zero-weight k-bar; fixed top-4's nominal k=4 is shown next to its non-zero-weight k-bar (from the RFA eps=0 reference run).
- Bypass: k=0 tokens count as 0 in k-bar; the k=0 fraction is shown with every bypass arm.
- Arms whose calibration status is not ok/step_limited (e.g. rfa_k4 at B=4) are reported as unreachable, never dropped silently or replaced.
- Comparisons to fixed-k are made at the nominal B AND at the achieved k-bar (interpolated frontier).
- Statistics: paired bootstrap over test examples per seed (same indices for both arms); across seeds mean +- sample std and #seeds with delta > 0. No pooled p-values.
- Failed or unhealthy seeds are reported, not hidden (watchdog off: the first-seed gate and the held-out validation log are the only automatic checks).
- Any analysis not listed here is labelled exploratory.

## 5. Secondary / diagnostics
prompt_len confound AUROC; router H-bar and D-bar with and without BOS (position 0); 1-MSP; choice entropy; ECE (12 equal-width bins on MSP); AURC;
selective accuracy @80%; k histograms; flip tables for kappa in {0, 0.25} (kappa=1 is not run); OOD accuracy as a covariate.

## 6. Known Qwen2.5-7B findings (NOT blind)
- 5-seed LL means: rfa_k8_bypass B2 86.75 (k-bar 2.06, 22.7% of module-token pairs at k=0) vs fixed2 85.85; rfa_k4 B3 86.96 (k-bar 3.05) ~ fixed4 86.97;
  entropy was competitive without bypass (B2 86.48, B3 87.00 at k-bar 3.15); nucleus, CARE and rfa_k8 at B2/B3 did not clearly beat fixed-k.
- Holdout-calibrated gates overshoot the budget on test (k-bar ~4.2 at B=4); fixed-6 (87.26) is the matching frontier point.
- rfa_k4 at B=4 is unreachable (k-bar ~3.9 at eps=0: saturated routers give exact-zero weights to lower-ranked experts).
- UQ on MMLU-far, u(w=0.5): fixed-k 0.768-0.774; CARE B4 0.785; RFA B4 0.783; paired delta vs fixed-k at the same B about +0.009..+0.010 in 5/5 seeds;
  rfa_k8_bypass B3 -0.019; 1-MSP ~0.80 exceeds every u(w=0.5); prompt-length confound AUROC 0.573.

## 7. Deviations from the paper and labelled assumptions
- ID = commonsense (8 tests), OOD = MMLU-far: not the paper's Table 3 protocol (pooled analysis domains, undefined "harder-and-flatter" shift). Tables 2-4 are out of scope.
- 5 seeds (paper 3). BOS on, pad token choice, base-model revision pin. Recipe B values (betas, 3% warmup, clip, weight decay, alpha 16, aux 0.01, router std 0.01,
  max_len 256) are assumptions. Thermostat calibrated on 600 holdout examples; kappa=0.25 and EPS_MAX=2 are not from any paper.
- MMLU is likely in the pretraining data of LLaMA and Qwen; the shift tests the fine-tuned distribution, not the base model's pretraining distribution.
  Cross-backbone AUROC comparisons are therefore indicative only.

## 8. Amendments (append-only, dated)
(none)
