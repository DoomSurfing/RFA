#!/usr/bin/env bash
cd /workspace/projects/care-llama || exit 1
source env_llama_gpu.sh
source /root/miniconda3/etc/profile.d/conda.sh && conda activate care || exit 1
mkdir -p logs/phase2

stamp() { echo -e "$(date '+%F %T')\tCHAIN $*" | tee -a logs/phase2/chain.tsv; }

if python -c "import code_stamp, sys; sys.exit(0 if code_stamp.check('.')[0] else 1)" 2>/dev/null; then
  stamp "smoke stamp already valid: skipping smoke"
else
  stamp "START smoke"
  bash scripts_dev/smoke_phase2.sh > logs/phase2/smoke_console.log 2>&1
  rc=$?
  stamp "smoke exit=$rc"
  [ $rc -eq 0 ] || { stamp "smoke FAILED: Phase 2 not started"; exit 1; }
fi

stamp "START phase2 (seeds 42-46, tiers 1-3, flips 42-46)"
SEEDS="42 43 44 45 46" TIERS="1 2 3" FLIP_SEEDS="42 43 44 45 46" bash scripts_dev/run_phase2_evals.sh
stamp "phase2 exit=$?"
