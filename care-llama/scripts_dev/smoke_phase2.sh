#!/usr/bin/env bash
# GPU smoke test of the whole Phase-2 pipeline on tiny inputs (~15-25 min, most of it model loading). Everything is written to results/smoke/,
# which no real stage reads, so it cannot be mistaken for a result. On success it stamps the code hash; run_phase2_evals.sh refuses to start without it.
#   bash scripts_dev/smoke_phase2.sh            (RUN=moe_fixed4_s42 by default; WANDB=0 to skip W&B)
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
source /root/miniconda3/etc/profile.d/conda.sh && conda activate care || exit 1
export PYTHONPATH=src:src_dev PYTORCH_ALLOC_CONF=expandable_segments:True
[ "${CARE_TAG:-}" = llama31 ] || { echo "CARE_TAG is not llama31: source env_llama.sh (refusing to run under the Qwen defaults)"; exit 1; }
RUN=${RUN:-${RUN_PREFIX:?source env_llama.sh first}_s42}; R=results/smoke; K=$R/calibrated_knobs.json; OOD=${OOD_JSON:-data/val_ood.json}
WBF=""; [ "${WANDB:-1}" = 1 ] && WBF="--wandb --wandb_group ${CARE_TAG:-qwen25}-smoke --wandb_prefix smoke/"
mkdir -p $R logs/phase2; rm -rf $R/$RUN $K; mkdir -p $R/$RUN; LOG=logs/phase2/smoke.log; : > $LOG
step() { echo; echo "=== [$1] $2"; STEP="$1"; }
die()  { echo; echo "SMOKE FAILED at step [$STEP]: $*  (see $LOG)"; exit 1; }
run()  { "$@" 2>&1 | tee -a $LOG; [ "${PIPESTATUS[0]}" -eq 0 ] || die "command failed: $*"; }
T0=$(date +%s)

step 0 "environment"
python - <<'PY' || die "environment"
import torch, os
assert torch.cuda.is_available(), "CUDA not available"
p = torch.cuda.get_device_properties(0); print(f"GPU {p.name} | {p.total_memory / 2**30:.1f} GiB total | torch {torch.__version__}")
try:
    import wandb; ok = bool(wandb.api.api_key); print("W&B logged in:", ok, "| project", os.environ.get("WANDB_PROJECT", "hcare-moe-lora"))
    if not ok: print("  -> run `wandb login` (or set WANDB_API_KEY) or W&B logging will silently be skipped")
except Exception as e: print("W&B import problem:", e)
PY

step 1 "calibration (RFA, RFA+bypass, CARE) at B=3 on 16 holdout examples"
run python scripts_dev/19_calibrate.py --run $RUN --gates rfa_k8 rfa_k8_bypass care --budgets 3 --n 16 --tol 0.4 --max_iter 6 --out $K $WBF
python - <<PY || die "calibration output"
import json, math
K = json.load(open("$K"))["runs"]["$RUN"]
for g in ("rfa_k8", "rfa_k8_bypass", "care"):
    e = K[g]["3"]; assert e["status"] in ("ok", "step_limited"), (g, e["status"]); assert math.isfinite(e["kbar"]) and 0 <= e["kbar"] <= 8, e
    print(f"  {g:14} u={e['u']:.4f} k_bar={e['kbar']:.2f} k0={e['frac_k0']:.3f} [{e['status']}] evals={e['n_evals']}")
assert "3" in K["random_matched_rfa_k8"] and "3" in K["random_two_point"]
PY

step 2 "gate evals (LL only) on BoolQ + HellaSwag (long sequences: memory check), 16 examples each"
for a in rfa_k8 rfa_k8_bypass care random_matched_rfa_k8 random_two_point; do
  run python scripts_dev/20_eval_gates.py --run $RUN --gate_name $a --budget 3 --tasks boolq hellaswag --limit 16 --skip_gen --results_root $R --knobs $K $WBF
done
python - <<PY || die "eval outputs"
import json, math
for a in ("rfa_k8", "rfa_k8_bypass", "care", "random_matched_rfa_k8", "random_two_point"):
    d = json.load(open(f"$R/$RUN/{a}_B3.json")); assert math.isfinite(d["avg_ll"]) and d["avg_ll"] > 30, (a, d["avg_ll"])
    kh = [sum(x) for x in zip(*[t["k_hist"] for t in d["tasks"].values()])]; k = sum(i * c for i, c in enumerate(kh)) / sum(kh)
    import os; assert os.path.exists(f"$R/$RUN/{a}_B3.preds.json")
    print(f"  {a:24} avg_ll={d['avg_ll']:.1f} mean_k={k:.2f} k0={kh[0] / sum(kh):.3f}")
PY

step 3 "UQ passes: fixed4 and rfa_k8 B=3 (ID: boolq+hellaswag, OOD: MMLU-far), 16 examples per set"
run python scripts_dev/23_eval_uq.py --run $RUN --gate_name fixed4 --tasks boolq hellaswag --limit 16 --ood_json $OOD --results_root $R $WBF
run python scripts_dev/23_eval_uq.py --run $RUN --gate_name rfa_k8 --budget 3 --tasks boolq hellaswag --limit 16 --ood_json $OOD --results_root $R --knobs $K $WBF
python - <<PY || die "UQ outputs"
import json, math, numpy as np
for t in ("fixed4", "rfa_k8_B3"):
    for s in ("id_boolq", "id_hellaswag", "ood_val_ood"):
        d = json.load(open(f"$R/$RUN/uq_{t}__{s}.json")); n = len(d["correct"])
        for k in ("msp", "ent", "H", "D", "H_np0", "D_np0", "len"): assert len(d[k]) == n and np.isfinite(d[k]).all(), (t, s, k)
        assert 0 <= min(d["H"]) and max(d["H"]) <= 1 and 0 <= min(d["D"]) and max(d["D"]) <= 1
    print(f"  {t:12} ok (H, D in [0,1], finite, pos0-excluded variants present)")
PY

step 4 "flip rate (32 holdout examples; eps=0 with k_train reference must reproduce the reference)"
run python scripts_dev/22_flip_rate.py --run $RUN --n 32 --eps 0 0.5 --refs 4 8 --fixed_k 2 --out $R/flip $WBF
python - <<PY || die "flip outputs"
import json
rows = json.load(open("$R/flip.json"))["rows"]; R = {(r["arm"], r["param"]): r for r in rows}
assert R[("ref_repeat", "")]["seq_flip"] == 0, "reference is not deterministic on this GPU: " + str(R[("ref_repeat", "")]["seq_flip"])
r = R[("rfa_k4", "0")]
assert r["seq_flip"] == 0 and r["tok_flip"] == 0 and r["kl"] < 1e-4, f"rfa_k4(eps=0) must reproduce fixed top-4 exactly: {r}"
assert 3.0 < r["kbar"] <= 4 + 1e-6, f"k_bar must be <= 4 (never above the reference) and sane: {r['kbar']}"
print(f"  rfa_k4(eps=0): 0 flips, KL~0, k_bar={r['kbar']:.3f}  (<4 = router-saturated tokens whose extra experts already had exactly zero weight)")
print("  noise floor 0, rfa_k4(eps=0) == reference, k_bar(rfa_k8, eps=0) =", round(R[("rfa_k8", "0")]["kbar"], 3))
PY

step 5 "timing: RFA gate vs plain fixed-k on FULL BoolQ (same checkpoint) -> projection for the real run"
run python scripts_dev/20_eval_gates.py --run $RUN --gate_name rfa_k8 --budget 3 --tasks boolq --skip_gen --results_root $R --knobs $K --tag smoke_time $WBF
python - <<PY
import json, os
a = json.load(open("$R/$RUN/smoke_time.json"))["tasks"]["boolq"]["sec"]
f = "results/$RUN/fixed3.json"
if os.path.exists(f):
    d = json.load(open(f))["tasks"]; b = d["boolq"]["sec"]; tot = sum(t["sec"] for t in d.values()) / 60
    ratio = a / b; print(f"  BoolQ: RFA {a:.0f}s vs fixed-k {b:.0f}s -> x{ratio:.2f}. One full LL eval: fixed ~{tot:.1f} min -> RFA ~{tot * ratio:.1f} min")
    print(f"  => planned 135 evals + 40 UQ passes: roughly {135 * tot * ratio / 60 + 40 * (tot * ratio + 2) / 60:.0f} h of GPU time (the script estimated 53 h)")
else: print(f"  BoolQ RFA {a:.0f}s (no fixed3.json to compare)")
PY

step 6 "stamp"
python scripts_dev/26_phase2_preflight.py --stamp_smoke || die "could not stamp"
echo; echo "SMOKE PASSED in $(( ($(date +%s) - T0) / 60 )) min. Outputs in $R/ (isolated). The long run may now be launched."
