#!/usr/bin/env bash
# S11b: go/no-go gate before the first GPU contact. Writes only /workspace/qwen_freeze/after_gate.* ; CPU only.
cd /workspace/projects/care-llama || exit 1
source env_llama.sh
FAIL=0
ok() { echo "  ok   $1"; }
no() { echo "  FAIL $1"; FAIL=1; }
chk() { local m=$1; shift; if "$@" >/dev/null 2>&1; then ok "$m"; else no "$m"; fi; }

echo "== 1. Qwen tree untouched since the S0 freeze"
nice -n 19 /workspace/qwen_freeze/make_manifest.sh after_gate
for f in code_logs.sha data_results_ckpt.meta key_artifacts.sha git; do chk "Qwen $f identical" diff -q /workspace/qwen_freeze/before.$f /workspace/qwen_freeze/after_gate.$f; done

echo "== 2. branch, preregistration, frozen inputs"
chk "branch is llama31" test "$(git rev-parse --abbrev-ref HEAD)" = llama31
chk "no modified tracked files" test -z "$(git status --porcelain --untracked-files=no)"
chk "tag llama31-prereg-v1 exists" git rev-parse -q --verify refs/tags/llama31-prereg-v1
if python - <<'PY'
import hashlib, json, os, sys
H = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
p = json.load(open("logs/phase2/preregistration.json")); bad = []
for k, f in (("ood_sha256", "data/val_ood.json"), ("holdout_sha256", "data/val_holdout.json"), ("weights_manifest_sha256", "llama31_weights_manifest.json")):
    if p[k] != H(f): bad.append(f)
if p["model_revision"] != os.environ["CARE_MODEL_REVISION"]: bad.append("model revision")
sys.exit(1 if bad else 0)
PY
then ok "preregistration hashes match data, weights manifest and model revision"; else no "preregistration hashes differ from the files on disk"; fi
if python - <<'PY'
import json, os, sys
m = json.load(open("llama31_weights_manifest.json")); path = open("llama31_hf_revision.txt").read().split("\n")[2]
sys.exit(0 if all(os.path.getsize(f"{path}/{n}") == v["size"] for n, v in m["files"].items()) else 1)
PY
then ok "cached weight shards present with the manifest sizes"; else no "weight shards missing or wrong size"; fi

echo "== 3. tests (CPU)"
tools_llama/run_tests.sh > /tmp/gate_tests.log 2>&1; tools_llama/run_tests_llama_arch.sh >> /tmp/gate_tests.log 2>&1
chk "all CPU tests pass ($(grep -c '^PASS' /tmp/gate_tests.log) PASS)" bash -c '! grep -q "^FAIL" /tmp/gate_tests.log'

echo "== 4. clean slate: nothing that could be mistaken for a LLaMA result"
chk "no ckpt, no run results, no knobs, no smoke dirs" test -z "$(ls -d ckpt/* results/llama31_moe_fixed4_s* results/moe_fixed4_s* results/tiny results/smoke results/gpusmoke_s0 results/calibrated_knobs.json 2>/dev/null)"

echo "== 5. environment"
chk "GPU env file present" test -f env_llama_gpu.sh
chk "original container CUDA env recorded" test -f /workspace/qwen_freeze/orig_cuda_env.txt
chk "W&B API key present" python -c "import wandb,sys; sys.exit(0 if wandb.api.api_key else 1)"
chk "disk free >= 200 GB" test "$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9)" -ge 200
chk "no care script processes running" bash -c '! pgrep -f "scripts(_dev|_llama)?/[0-9a-z_]+\.(py|sh)" >/dev/null'
chk "GPU shows no compute processes" bash -c '[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]'
chk "llama31 locks free" bash -c 'for f in /tmp/care_llama31_overnight.lock /tmp/care_llama31_phase2.lock; do ( exec 9>"$f"; flock -n 9 ) || exit 1; done'
chk "HF offline set (weights cached)" test "$HF_HUB_OFFLINE" = 1

echo; if [ $FAIL -eq 0 ]; then echo "GATE: GO"; else echo "GATE: NO-GO (fix the FAIL lines above)"; fi; exit $FAIL
