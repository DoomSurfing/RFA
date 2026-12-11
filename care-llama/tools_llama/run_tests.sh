#!/usr/bin/env bash
# runs every CPU test in the worktree; prints PASS/FAIL per file
cd /workspace/projects/care-llama || exit 1
fail=0
for t in tests/test_common_env.py tests/test_tokpolicy.py tests/test_data.py tests/test_gates.py tests/test_stability.py tests/test_moe_layer.py \
         tests/test_holdout.py tests/test_device_helpers.py tests/test_run_identity.py tests/test_shell_isolation.py tests/test_diag_ports.py tests/test_fail_closed.py tests/test_fallback_flags.py tests_dev/test_*.py; do
  [ -e "$t" ] || continue
  if HF_HUB_OFFLINE=1 nice -n 19 python "$t" > /tmp/t.log 2>&1; then echo "PASS $t"; else echo "FAIL $t"; tail -6 /tmp/t.log; fail=1; fi
done
exit $fail
