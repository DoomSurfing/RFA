#!/usr/bin/env bash
set -o pipefail
cd /workspace/projects/care-llama || exit 1
source env_llama_gpu.sh
source /root/miniconda3/etc/profile.d/conda.sh && conda activate care || exit 1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=src:src_dev:phase_b PYTORCH_ALLOC_CONF=expandable_segments:True

mkdir -p results_b logs/phase_b
exec 9>/tmp/care_llama_phase_b.lock
flock -n 9 || { echo "ERROR: another Phase B master run holds /tmp/care_llama_phase_b.lock"; exit 1; }
rm -f STOP_PHASE_B

STATUS="logs/phase_b/master_status.tsv"
note() { echo -e "$(date '+%F %T')\t$*" | tee -a "$STATUS"; }

# Preflight: verify LLaMA env, untouched preregistered code hash, and b_eval.py
python - <<'PY' || exit 1
from common import MODEL_NAME
import code_stamp, wb_log
assert "llama" in MODEL_NAME.lower(), f"wrong MODEL_NAME={MODEL_NAME}"
ok, msg = code_stamp.check()
assert ok, f"code_stamp failed: {msg}"
print(f"[preflight] model={MODEL_NAME} | hash={code_stamp.code_hash()[:12]} ({msg})")
try:
    print("[preflight] wb_log.khist_stats([]) ->", wb_log.khist_stats([]))
except Exception as e:
    print("[preflight] WARN khist_stats([]):", repr(e))
PY
python phase_b/make_b_eval.py || exit 1

check_stop() {
  if [ -f STOP_PHASE_B ]; then
    note "STOP_PHASE_B detected — printing summaries and exiting cleanly"
    python phase_b/b1_summary.py 2>&1 | tee logs/phase_b/b1_summary.txt
    python phase_b/report_phase_b.py 2>&1 | tee logs/phase_b/phase_b_report.txt
    exit 0
  fi
}

run_job() {
  local out_json="$1" log_file="$2" label="$3"; shift 3
  check_stop
  if [ -f "$out_json" ]; then
    note "SKIP  $label (exists)"
    return 0
  fi
  local t0=$(date +%s)
  note "START $label"
  "$@" 2>&1 | tee -a "$log_file"
  local rc=${PIPESTATUS[0]}
  local dt=$(( ($(date +%s) - t0) / 60 ))
  local avg=$(grep -E "AVERAGE \(macro" "$log_file" | tail -n 1)
  if [ "$rc" -eq 0 ] && [ -f "$out_json" ]; then
    note "DONE  $label (${dt}m) | $avg"
  elif [ -f "$out_json" ]; then
    note "WARN  $label exit=$rc json_saved (${dt}m) | $avg"
  else
    note "FAIL  $label exit=$rc (${dt}m) see $log_file"
  fi
}

prep_needed() {
  local R="$1" B="$2"
  python - "$R" "$B" <<'PY'
import json, os, sys
R, B = sys.argv[1], sys.argv[2]
kpath = "results_b/b_knobs.json"
mpath = f"results_b/module_k0_{R}.json" if B == "3" else f"results_b/module_k0_{R}_B{B}.json"
has_k = os.path.exists(kpath) and B in json.load(open(kpath)).get(R, {}).get("fixed_bypass", {})
sys.exit(0 if (has_k and os.path.exists(mpath)) else 1)
PY
}

note "=== MASTER PHASE B START (seeds 42 43 44 45 46) ==="

# ---------- STAGE 1: Phase B1 Causal Controls @ B=3 (all 5 seeds, s42-43 first) ----------
for s in 42 43 44 45 46; do
  R="llama31_moe_fixed4_s$s"
  [ -f "results_b/module_k0_${R}_B3_backup.json" ] && cp -f "results_b/module_k0_${R}_B3_backup.json" "results_b/module_k0_${R}.json"
  if ! prep_needed "$R" 3; then
    check_stop
    note "PREP  $R B=3"
    python phase_b/b1_prepare.py --run "$R" --budget 3 2>&1 | tee -a "logs/phase_b/prepare_${R}_B3.log"
  fi
  for G in fixed_bypass static_skip random_skip_profile random_skip_uniform; do
    run_job "results_b/$R/${G}_B3.json" "logs/phase_b/eval_${R}_${G}_B3.log" "B1 $R ${G}_B3" \
      python phase_b/b_eval.py --run "$R" --gate_name "$G" --budget 3 --skip_gen --results_root results_b
  done
  python phase_b/b1_summary.py 2>&1 | tee logs/phase_b/b1_summary.txt
done
note "=== STAGE 1 (B1 @ B=3, 5 seeds) COMPLETE ==="

# ---------- STAGE 2: Phase B0b Batching Noise Floor ----------
for s in 42 43 44; do
  R="llama31_moe_fixed4_s$s"
  run_job "results/$R/fixed4_ll8192.json" "logs/phase_b/B0b_fixed4_ll8192_s$s.log" "B0b $R fixed4_ll8192" \
    python scripts/07_eval.py --run "$R" --gate fixed --k 4 --skip_gen --ll_tokens 8192 --tag fixed4_ll8192
  run_job "results_b/$R/rfa_k8_bypass_B3_ll8192.json" "logs/phase_b/B0b_bypass_ll8192_s$s.log" "B0b $R bypass_ll8192" \
    python scripts_dev/20_eval_gates.py --run "$R" --gate_name rfa_k8_bypass --budget 3 --skip_gen --ll_tokens 8192 --results_root results_b --tag rfa_k8_bypass_B3_ll8192
done
run_job "results/llama31_moe_fixed4_s42/fixed4_ll16384.json" "logs/phase_b/B0b_fixed4_ll16384_s42.log" "B0b s42 fixed4_ll16384" \
  python scripts/07_eval.py --run llama31_moe_fixed4_s42 --gate fixed --k 4 --skip_gen --ll_tokens 16384 --tag fixed4_ll16384
run_job "results_b/llama31_moe_fixed4_s42/rfa_k8_bypass_B3_ll16384.json" "logs/phase_b/B0b_bypass_ll16384_s42.log" "B0b s42 bypass_ll16384" \
  python scripts_dev/20_eval_gates.py --run llama31_moe_fixed4_s42 --gate_name rfa_k8_bypass --budget 3 --skip_gen --ll_tokens 16384 --results_root results_b --tag rfa_k8_bypass_B3_ll16384
python phase_b/report_phase_b.py 2>&1 | tee logs/phase_b/phase_b_report.txt
note "=== STAGE 2 (B0b Noise Floor) COMPLETE ==="

# ---------- STAGE 3: Phase B0c Generation Scoring (all 5 seeds, s42-43 first) ----------
for s in 42 43 44 45 46; do
  R="llama31_moe_fixed4_s$s"
  run_job "results_b/$R/fixed_bypass_B3_gen.json" "logs/phase_b/B0c_${R}_fixed_bypass_B3_gen.log" "B0c $R fixed_bypass_B3_gen" \
    python phase_b/b_eval.py --run "$R" --gate_name fixed_bypass --budget 3 --skip_ll --results_root results_b --tag fixed_bypass_B3_gen
  run_job "results_b/$R/rfa_k8_bypass_B3_gen.json" "logs/phase_b/B0c_${R}_rfa_k8_bypass_B3_gen.log" "B0c $R rfa_k8_bypass_B3_gen" \
    python scripts_dev/20_eval_gates.py --run "$R" --gate_name rfa_k8_bypass --budget 3 --skip_ll --results_root results_b --tag rfa_k8_bypass_B3_gen
  run_job "results/$R/fixed3_gen.json" "logs/phase_b/B0c_${R}_fixed3_gen.log" "B0c $R fixed3_gen" \
    python scripts/07_eval.py --run "$R" --gate fixed --k 3 --skip_ll --tag fixed3_gen
  run_job "results_b/$R/rfa_k8_bypass_B2_gen.json" "logs/phase_b/B0c_${R}_rfa_k8_bypass_B2_gen.log" "B0c $R rfa_k8_bypass_B2_gen" \
    python scripts_dev/20_eval_gates.py --run "$R" --gate_name rfa_k8_bypass --budget 2 --skip_ll --results_root results_b --tag rfa_k8_bypass_B2_gen
  run_job "results/$R/fixed2_gen.json" "logs/phase_b/B0c_${R}_fixed2_gen.log" "B0c $R fixed2_gen" \
    python scripts/07_eval.py --run "$R" --gate fixed --k 2 --skip_ll --tag fixed2_gen
  python phase_b/report_phase_b.py 2>&1 | tee logs/phase_b/phase_b_report.txt
done
note "=== STAGE 3 (B0c Generation Scoring, 5 seeds) COMPLETE ==="

# ---------- STAGE 4: Bonus B=2 Causal Controls (fixed_bypass & static_skip, 5 seeds) ----------
for s in 42 43 44 45 46; do
  R="llama31_moe_fixed4_s$s"
  [ -f "results_b/module_k0_${R}.json" ] && [ ! -f "results_b/module_k0_${R}_B3_backup.json" ] && cp "results_b/module_k0_${R}.json" "results_b/module_k0_${R}_B3_backup.json"
  if ! prep_needed "$R" 2; then
    check_stop
    note "PREP  $R B=2"
    python phase_b/b1_prepare.py --run "$R" --budget 2 2>&1 | tee -a "logs/phase_b/prepare_${R}_B2.log"
    [ -f "results_b/module_k0_${R}.json" ] && cp -f "results_b/module_k0_${R}.json" "results_b/module_k0_${R}_B2.json"
  else
    cp -f "results_b/module_k0_${R}_B2.json" "results_b/module_k0_${R}.json"
  fi
  for G in fixed_bypass static_skip; do
    run_job "results_b/$R/${G}_B2.json" "logs/phase_b/eval_${R}_${G}_B2.log" "B1_B2 $R ${G}_B2" \
      python phase_b/b_eval.py --run "$R" --gate_name "$G" --budget 2 --skip_gen --results_root results_b
  done
  [ -f "results_b/module_k0_${R}_B3_backup.json" ] && cp -f "results_b/module_k0_${R}_B3_backup.json" "results_b/module_k0_${R}.json"
  python phase_b/report_phase_b.py 2>&1 | tee logs/phase_b/phase_b_report.txt
done

python phase_b/b1_summary.py 2>&1 | tee logs/phase_b/b1_summary.txt
python phase_b/report_phase_b.py 2>&1 | tee logs/phase_b/phase_b_report.txt
note "=== MASTER PHASE B ALL STAGES COMPLETE ==="
