#!/usr/bin/env bash
# Builds ONE markdown file with the full Phase-2 source tree for upload to the project knowledge (read-only: it only cats files, never edits the live tree).
#   bash make_context_snapshot.sh [/workspace/CODEBASE_SNAPSHOT_qwen_phase2.md]
cd /workspace/projects/care || exit 1
OUT=${1:-/workspace/CODEBASE_SNAPSHOT_qwen_phase2.md}
FILES="
src/common.py src/prompts.py src/data.py src/moe_lora.py src/gates.py src/stability.py
scripts/02_preflight.py scripts/06_train.py scripts/07_eval.py scripts/08_aggregate.py scripts/12_diag_sink.py scripts/16_spike_summary.py scripts/17_collect.py scripts/18_audit_runs.py scripts/run_overnight.sh scripts/run_queue.sh
src_dev/thermostat.py src_dev/diagnostics.py src_dev/contrib_gate.py src_dev/rfa_gate.py src_dev/baseline_gates.py src_dev/gate_registry.py src_dev/paired_stats.py src_dev/flip_analysis.py src_dev/uq_metrics.py src_dev/uq_probe.py src_dev/ood_convert.py src_dev/wb_log.py src_dev/code_stamp.py
scripts_dev/19_calibrate.py scripts_dev/20_eval_gates.py scripts_dev/21_paired_stats.py scripts_dev/22_flip_rate.py scripts_dev/23_eval_uq.py scripts_dev/24_uq_report.py scripts_dev/25_make_ood.py scripts_dev/26_phase2_preflight.py scripts_dev/27_phase2_summary.py scripts_dev/knob_ok.py scripts_dev/wb_note.py scripts_dev/smoke_phase2.sh scripts_dev/run_phase2_evals.sh
tests/test_gates.py tests/test_moe_layer.py tests/test_stability.py tests/test_data.py tests/test_holdout.py
tests_dev/test_phase2.py tests_dev/test_rfa.py tests_dev/test_flip.py tests_dev/test_uq.py tests_dev/test_ood_convert.py tests_dev/test_wb_and_stamp.py tests_dev/test_phase2_orchestration.py
results/preflight.json data/val_ood.manifest.json logs/phase2/preregistration.json
"
{
  echo "# Codebase snapshot — Qwen2.5-7B Phase 2 — $(date -u '+%F %T') UTC"
  echo "git: $(git rev-parse --short HEAD 2>/dev/null) | tracked files modified: $(git status --porcelain --untracked-files=no 2>/dev/null | wc -l)"
  echo; echo '## git log (last 15)'; echo '```'; git log --oneline 2>/dev/null | head -15; echo '```'
  echo; echo '## environment'; echo '```'; python --version 2>&1; pip list 2>/dev/null | grep -i -E '^(torch|transformers|peft|accelerate|datasets|wandb|numpy|tokenizers|safetensors) '; echo '```'
  echo; echo '## tree (2 levels)'; echo '```'; ls -1 . src src_dev scripts scripts_dev tests tests_dev 2>/dev/null; echo '```'
  echo; echo "## files that were requested but are absent are listed as MISSING"
  for f in $FILES; do
    if [ -f "$f" ]; then echo; echo "## FILE: $f ($(wc -l < "$f") lines)"; echo '```'; cat "$f"; echo '```'; else echo; echo "## MISSING: $f"; fi
  done
} > "$OUT"
echo "wrote $OUT ($(du -h "$OUT" | cut -f1), $(wc -l < "$OUT") lines)"
echo "files missing:"; grep -c '^## MISSING' "$OUT"
