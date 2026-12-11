#!/usr/bin/env bash
# Phase-2 master orchestration (calibration -> matched-budget evals -> flip rate -> UQ/OOD -> paired stats -> summary).
# Resumable: every stage skips outputs that already exist, so re-launching after a crash/stop continues where it left off.
#   nohup bash scripts_dev/run_phase2_evals.sh > logs/phase2_master.out 2>&1 &     (or inside tmux)
# Plan only, no GPU:     DRY=1 SKIP_PREFLIGHT=1 bash scripts_dev/run_phase2_evals.sh
# Stop cleanly:          touch STOP_PHASE2        (finishes the current job, then summarises and exits)
# Tiers (cost per seed, estimated from ~15.5 min per LL eval; RFA/UQ passes may be slower):
#   1 = calibration + core arms at B=2,3 + flip rate (+ kappa 0.25 ablation)      ~5 h
#   2 = UQ/OOD passes (fixed4/3/2, CARE B4, RFA B4/3/2, RFA+bypass B3)             ~2.5 h
#   3 = B=4 core arms + extras (contrib, random_two_point)                         ~3.5 h
# Env overrides: SEEDS TIERS CORE_ARMS EXTRA_ARMS UQ_ARMS CAL_GATES FLIP_SEEDS OOD_JSON RUN_TESTS=1 FORCE=1
PROJECT_DIR=${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
cd "$PROJECT_DIR" || { echo "no $PROJECT_DIR"; exit 1; }
if [ -z "$SKIP_CONDA" ]; then source /root/miniconda3/etc/profile.d/conda.sh && conda activate care || { echo "conda activate failed"; exit 1; }; fi
export PYTHONPATH=src:src_dev PYTORCH_ALLOC_CONF=expandable_segments:True RUN_PREFIX=${RUN_PREFIX:?source env_llama.sh first}
[ "${DRY:-0}" = 1 ] || [ "${CARE_TAG:-}" = llama31 ] || { echo "CARE_TAG is not llama31: source env_llama.sh (refusing to run under the Qwen defaults)"; exit 1; }
SEEDS=${SEEDS:-"42 43 44 45 46"}; TIERS=${TIERS:-"1 2 3"}; DRY=${DRY:-0}
CAL_GATES=${CAL_GATES:-"rfa_k8 rfa_k4 rfa_k8_bypass care nucleus entropy contrib"}      # rfa_k8 first: random_matched_* reuses its k-histograms
CORE_ARMS=${CORE_ARMS:-"rfa_k8 rfa_k4 rfa_k8_bypass care nucleus entropy random_matched_rfa_k8"}
EXTRA_ARMS=${EXTRA_ARMS:-"contrib random_two_point"}
UQ_ARMS=${UQ_ARMS:-"fixed4 care:4 rfa_k8:4 fixed3 rfa_k8:3 fixed2 rfa_k8:2 rfa_k8_bypass:3"}
FLIP_SEEDS=${FLIP_SEEDS:-"42"}; OOD_JSON=${OOD_JSON:-data/val_ood.json}; OOD_STEM=ood_$(basename "$OOD_JSON" .json)
WBF=""; [ "${WANDB:-1}" = 1 ] && WBF="--wandb"      # WANDB=0 disables; W&B problems never stop a job
mkdir -p logs/phase2 results/phase2_summary; STATUS=logs/phase2/status.tsv
PLAN_EVAL=0; PLAN_UQ=0; PLAN_OTHER=0
[ "$DRY" = 1 ] && STATUS=/dev/null
note() {
  echo -e "$(date '+%F %T')\t$*" | tee -a "$STATUS"
  if [ "$DRY" != 1 ] && [ "$WBF" = "--wandb" ]; then case "$*" in *FAIL*|*ABORT*|*NOKNOB*|*STOP*|TIER_DONE*|PHASE2_DONE*|FLIP_DONE*) ( timeout 120 python scripts_dev/wb_note.py "$*" >/dev/null 2>&1 & );; esac; fi
}
stop_requested() { [ -f STOP_PHASE2 ] && { note "STOP_PHASE2 found; stopping"; return 0; }; return 1; }
have_final() { [ -f "ckpt/${RUN_PREFIX}_s$1/final.pt" ]; }
free_gb() { df --output=avail -BG . 2>/dev/null | tail -1 | tr -dc '0-9'; }

# ---------- safety: locks + preflight ----------
if [ "$DRY" != 1 ]; then
  exec 8>"${LOCK_PREFIX:-/tmp/care}_overnight.lock"; flock -n 8 || { echo "the training queue holds ${LOCK_PREFIX:-/tmp/care}_overnight.lock; refusing to start"; exit 1; }
  exec 9>"${LOCK_PREFIX:-/tmp/care}_phase2.lock";   flock -n 9 || { echo "another Phase-2 run holds the lock"; exit 1; }
fi
rm -f STOP_PHASE2
if [ -z "$SKIP_PREFLIGHT" ]; then
  PF_ARGS="--seeds $SEEDS"; [ "$RUN_TESTS" = 1 ] && PF_ARGS="$PF_ARGS --tests"; [ "$FORCE" = 1 ] && PF_ARGS="$PF_ARGS --allow_busy"
  python scripts_dev/26_phase2_preflight.py $PF_ARGS || { note "PREFLIGHT_FAILED (fix the [FAIL] lines above; nothing was started)"; exit 1; }
fi
note "PHASE2_START seeds=[$SEEDS] tiers=[$TIERS] dry=$DRY"
READY=""; for s in $SEEDS; do if have_final "$s"; then READY="$READY $s"; else note "SEED_SKIP $s (no ckpt/${RUN_PREFIX}_s$s/final.pt)"; fi; done
[ -n "$READY" ] || { note "NO_READY_SEEDS"; exit 1; }

# ---------- stage primitives (all idempotent) ----------
run() { if [ "$DRY" = 1 ]; then echo "[dry] $*"; return 0; fi; "$@"; }

calib() {   # calib SEED
  local s=$1 run="${RUN_PREFIX}_s$1" mark="logs/phase2/calib_done_$1"
  [ -f "$mark" ] && { note "CALIB_SKIP $run"; return 0; }
  note "CALIB_START $run gates=[$CAL_GATES] budgets=[2 3 4]"; PLAN_OTHER=$((PLAN_OTHER+1))
  if [ "$DRY" = 1 ]; then echo "[dry] python scripts_dev/19_calibrate.py --run $run --gates $CAL_GATES --budgets 2 3 4"; return 0; fi
  python scripts_dev/19_calibrate.py --run "$run" --gates $CAL_GATES --budgets 2 3 4 $WBF 2>&1 | tee -a "logs/phase2/calib_$run.log"
  if [ "${PIPESTATUS[0]}" -eq 0 ]; then touch "$mark"; note "CALIB_DONE $run"; else note "CALIB_FAIL $run"; return 1; fi
}

ev() {      # ev SEED ARM BUDGET   (LL only; saves .preds.json for paired stats)
  local s=$1 arm=$2 B=$3 run="${RUN_PREFIX}_s$1"; local tag="${arm}_B${B}" out="results/${RUN_PREFIX}_s$1/${arm}_B${B}.json" attempt rc
  [ -f "$out" ] && { note "EVAL_SKIP $run $tag"; return 0; }
  if [ "$DRY" != 1 ]; then case $arm in random_two_point) ;; *) python scripts_dev/knob_ok.py "$run" "$arm" "$B" || { note "EVAL_NOKNOB $run $tag (calibration missing/unreachable)"; return 1; };; esac; fi
  PLAN_EVAL=$((PLAN_EVAL+1)); [ "$DRY" = 1 ] && { echo "[dry] eval $run $tag"; return 0; }
  [ "$(free_gb)" -ge 10 ] || { note "EVAL_ABORT $run $tag: <10G free"; return 1; }
  for attempt in 1 2; do
    note "EVAL_START $run $tag attempt $attempt"
    python scripts_dev/20_eval_gates.py --run "$run" --gate_name "$arm" --budget "$B" --skip_gen $WBF 2>&1 | tee -a "logs/phase2/eval_${run}_${tag}.log"
    rc=${PIPESTATUS[0]}
    if [ "$rc" -eq 0 ] && [ -f "$out" ]; then note "EVAL_DONE $run $tag | $(grep AVERAGE logs/phase2/eval_${run}_${tag}.log | tail -n 1)"; return 0; fi
    note "EVAL_FAIL $run $tag rc=$rc"; sleep 30
  done; return 1
}

uq() {      # uq SEED SPEC   with SPEC = gate or gate:B
  local s=$1 spec=$2 run="${RUN_PREFIX}_s$1" gate=${2%%:*} B=""; [[ $2 == *:* ]] && B=${2##*:}
  local tag=$gate; [ -n "$B" ] && tag="${gate}_B${B}"; local out="results/$run/uq_${tag}__${OOD_STEM}.json" attempt rc
  [ -f "$out" ] && { note "UQ_SKIP $run $tag"; return 0; }
  local extra=""; if [ -n "$B" ]; then [ "$DRY" = 1 ] || python scripts_dev/knob_ok.py "$run" "$gate" "$B" || { note "UQ_NOKNOB $run $tag"; return 1; }; extra="--budget $B"; fi
  PLAN_UQ=$((PLAN_UQ+1)); [ "$DRY" = 1 ] && { echo "[dry] uq $run $tag"; return 0; }
  for attempt in 1 2; do
    note "UQ_START $run $tag attempt $attempt"
    python scripts_dev/23_eval_uq.py --run "$run" --gate_name "$gate" $extra --ood_json "$OOD_JSON" $WBF 2>&1 | tee -a "logs/phase2/uq_${run}_${tag}.log"
    rc=${PIPESTATUS[0]}; [ "$rc" -eq 0 ] && [ -f "$out" ] && { note "UQ_DONE $run $tag"; return 0; }
    note "UQ_FAIL $run $tag rc=$rc"; sleep 30
  done; return 1
}

flip() {    # flip SEED   (kappa 0 and the pre-registered kappa 0.25 ablation)
  local s=$1 run="${RUN_PREFIX}_s$1" kap out
  for kap in 0 0.25; do
    out="results/flip_rate_${run}.csv"; extra=""; [ "$kap" != 0 ] && { out="results/flip_rate_${run}_kappa${kap}.csv"; extra="--kappa $kap --out results/flip_rate_${run}_kappa${kap}"; }
    [ -f "$out" ] && { note "FLIP_SKIP $run kappa=$kap"; continue; }
    PLAN_OTHER=$((PLAN_OTHER+1)); [ "$DRY" = 1 ] && { echo "[dry] flip $run kappa=$kap"; continue; }
    note "FLIP_START $run kappa=$kap"
    python scripts_dev/22_flip_rate.py --run "$run" $extra $WBF 2>&1 | tee -a "logs/phase2/flip_${run}.log"
    [ "${PIPESTATUS[0]}" -eq 0 ] && [ -f "$out" ] && note "FLIP_DONE $run kappa=$kap" || note "FLIP_FAIL $run kappa=$kap"
  done
}

paired() {  # paired A B : across the seeds that have both prediction files
  local ok="" s; for s in $READY; do [ -f "results/${RUN_PREFIX}_s$s/$1.preds.json" ] && [ -f "results/${RUN_PREFIX}_s$s/$2.preds.json" ] && ok="$ok $s"; done
  [ -n "$ok" ] && python scripts_dev/21_paired_stats.py --seeds $ok --a "$1" --b "$2" > "results/phase2_summary/paired_${1}_vs_${2}.txt" 2>&1
}

finalize() {
  [ "$DRY" = 1 ] && return 0
  note "FINALIZE (CPU tables)"
  local B s
  for B in 2 3 4; do
    for other in fixed$B care_B$B nucleus_B$B entropy_B$B random_matched_rfa_k8_B$B rfa_k4_B$B rfa_k8_bypass_B$B; do paired rfa_k8_B$B "$other"; done
  done
  for s in $READY; do
    local gl="" t; for t in fixed4 care_B4 rfa_k8_B4 fixed3 rfa_k8_B3 rfa_k8_bypass_B3 fixed2 rfa_k8_B2; do ls results/${RUN_PREFIX}_s$s/uq_${t}__${OOD_STEM}.json >/dev/null 2>&1 && gl="$gl $t"; done
    [ -n "$gl" ] && { python scripts_dev/24_uq_report.py --run "${RUN_PREFIX}_s$s" --gates $gl --ood "$OOD_STEM" --boot 300 --out "results/phase2_summary/uq_s$s.json" > "results/phase2_summary/uq_s$s.txt" 2>&1
                      python scripts_dev/24_uq_report.py --run "${RUN_PREFIX}_s$s" --gates $gl --ood "$OOD_STEM" --boot 300 --np0 > "results/phase2_summary/uq_s${s}_no_pos0.txt" 2>&1; }
  done
  python scripts_dev/27_phase2_summary.py --seeds $READY --ood "$OOD_STEM" > /dev/null 2>&1
  python scripts_dev/27_phase2_summary.py --seeds $READY --ood "$OOD_STEM" --np0 --outdir results/phase2_summary/no_pos0 > /dev/null 2>&1
  python scripts_dev/17_collect.py > /dev/null 2>&1 || true
  cp -r results/phase2_summary results_backup/ 2>/dev/null; cp results/calibrated_knobs.json results_backup/ 2>/dev/null
  git add results/phase2_summary results/calibrated_knobs.json logs/phase2/status.tsv logs/phase2/preregistration.json results/flip_rate_*.csv 2>/dev/null
  git commit -q -m "exp: phase2 results" 2>/dev/null && timeout 120 git push -q 2>/dev/null
  return 0
}

# ---------- schedule: tier-major, so every seed has the core results before extras start ----------
for tier in $TIERS; do
  for s in $READY; do
    stop_requested && break 2
    case $tier in
      1) calib "$s" || continue
         for B in 2 3; do for a in $CORE_ARMS; do stop_requested && break 3; ev "$s" "$a" "$B"; done; done
         for fs in $FLIP_SEEDS; do [ "$fs" = "$s" ] && flip "$s"; done ;;
      2) for sp in $UQ_ARMS; do stop_requested && break 3; uq "$s" "$sp"; done ;;
      3) calib "$s" || continue
         for a in $CORE_ARMS; do stop_requested && break 3; ev "$s" "$a" 4; done
         for B in 2 3 4; do for a in $EXTRA_ARMS; do stop_requested && break 3; ev "$s" "$a" "$B"; done; done ;;
    esac
  done
  finalize; note "TIER_DONE $tier"
done
finalize
if [ "$DRY" = 1 ]; then
  echo; echo "PLAN: $PLAN_EVAL gate evals (~0.27 h each) + $PLAN_UQ UQ passes (~0.33 h each) + $PLAN_OTHER calibration/flip jobs (~0.3 h each)"
  python3 -c "print('ESTIMATED GPU TIME: %.1f h (lower bound if RFA gates are not slower than fixed-k)' % ($PLAN_EVAL*0.27+$PLAN_UQ*0.33+$PLAN_OTHER*0.3))"
else
  note "PHASE2_DONE"; echo; head -60 results/phase2_summary/summary.txt 2>/dev/null
fi
