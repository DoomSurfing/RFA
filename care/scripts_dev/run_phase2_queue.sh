#!/usr/bin/env bash
# Phase-2 queue: calibrate on holdout, then evaluate each gate at each budget (LL only, ~15+ min per eval). Refuses to run while training holds the GPU lock.
# usage: SEEDS="42 43" GATES="rfa_k8 rfa_k8_bypass care nucleus contrib entropy random_matched_rfa_k8" BUDGETS="2 3" bash scripts_dev/run_phase2_queue.sh
cd /workspace/projects/care || exit 1
source /root/miniconda3/etc/profile.d/conda.sh && conda activate care || exit 1
export PYTHONPATH=src:src_dev PYTORCH_ALLOC_CONF=expandable_segments:True
exec 8>/tmp/care_overnight.lock; flock -n 8 || { echo "training queue holds the GPU lock; not starting"; exit 1; }
exec 9>/tmp/care_phase2.lock; flock -n 9 || { echo "phase2 already running"; exit 1; }
SEEDS=${SEEDS:-"42"}; BUDGETS=${BUDGETS:-"2 3"}
GATES=${GATES:-"rfa_k8 rfa_k8_bypass care nucleus contrib entropy random_matched_rfa_k8"}
mkdir -p logs/phase2 results; STATUS=logs/phase2/status.tsv
note() { echo -e "$(date '+%F %T')\t$*" | tee -a "$STATUS"; }
for s in $SEEDS; do
  run="moe_fixed4_s$s"
  [ -f "ckpt/$run/final.pt" ] || { note "NOFINAL $run"; continue; }
  CAL="rfa_k8"   # always first: random_matched_rfa_k8 reuses its k-histograms
  for g in $GATES; do case $g in random_*|rfa_k8) ;; *) CAL="$CAL $g";; esac; done
  note "CALIB_START $run [$CAL]"
  python scripts_dev/19_calibrate.py --run "$run" --gates $CAL --budgets $BUDGETS 2>&1 | tee -a "logs/phase2/calib_$run.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { note "CALIB_FAIL $run"; continue; }
  for B in $BUDGETS; do for g in $GATES; do
    tag="${g}_B${B}"; [ -f "results/$run/$tag.json" ] && { note "EVAL_SKIP $run $tag"; continue; }
    note "EVAL_START $run $tag"
    python scripts_dev/20_eval_gates.py --run "$run" --gate_name "$g" --budget "$B" --skip_gen 2>&1 | tee -a "logs/phase2/eval_${run}_${tag}.log"
    [ -f "results/$run/$tag.json" ] && note "EVAL_DONE $run $tag | $(grep AVERAGE logs/phase2/eval_${run}_${tag}.log | tail -n 1)" || note "EVAL_FAIL $run $tag"
  done; done
done
note "PHASE2_DONE"
