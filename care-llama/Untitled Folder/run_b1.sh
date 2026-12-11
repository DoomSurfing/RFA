#!/usr/bin/env bash
# usage (inside tmux, after B0 has finished):  SEEDS="42 43" bash phase_b/run_b1.sh
cd /workspace/projects/care-llama || exit 1
source env_llama_gpu.sh
source /root/miniconda3/etc/profile.d/conda.sh && conda activate care || exit 1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:src_dev:phase_b PYTORCH_ALLOC_CONF=expandable_segments:True
SEEDS=${SEEDS:-"42 43"}
mkdir -p results_b logs/phase_b
python phase_b/make_b_eval.py || exit 1
for s in $SEEDS; do
  R=llama31_moe_fixed4_s$s
  python phase_b/b1_prepare.py --run $R --budget 3 2>&1 | tee -a logs/phase_b/prepare_$R.log
  for G in fixed_bypass random_skip_profile random_skip_uniform static_skip; do
    [ -f results_b/$R/${G}_B3.json ] && { echo "skip $R $G"; continue; }
    echo "$(date '+%F %T') START $R $G" | tee -a logs/phase_b/status.tsv
    python phase_b/b_eval.py --run $R --gate_name $G --budget 3 --skip_gen --results_root results_b 2>&1 | tee -a logs/phase_b/eval_${R}_${G}.log
    echo "$(date '+%F %T') DONE  $R $G | $(grep AVERAGE logs/phase_b/eval_${R}_${G}.log | tail -n 1)" | tee -a logs/phase_b/status.tsv
  done
done
python phase_b/b1_summary.py | tee logs/phase_b/summary_latest.txt
