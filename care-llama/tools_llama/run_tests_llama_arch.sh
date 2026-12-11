#!/usr/bin/env bash
cd /workspace/projects/care-llama || exit 1
fail=0
for t in tests/test_moe_layer.py tests_dev/test_phase2.py tests_dev/test_rfa.py tests_dev/test_flip.py tests_dev/test_uq.py; do
  if CARE_DEVICE=cpu HF_HUB_OFFLINE=1 nice -n 19 python tools_llama/llama_shim.py "$t" > /tmp/ts.log 2>&1; then
    echo "PASS(llama) $t | $(grep -o 'instances built: [0-9]*' /tmp/ts.log)"
  else echo "FAIL(llama) $t"; tail -8 /tmp/ts.log; fail=1; fi
done
exit $fail
