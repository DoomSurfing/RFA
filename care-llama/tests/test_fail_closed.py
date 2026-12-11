import os, subprocess, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
base = {k: v for k, v in os.environ.items() if k not in ("RUN_PREFIX", "CARE_TAG")}
def run(args, **env):
    r = subprocess.run(args, capture_output=True, text=True, env=dict(base, **env), cwd=tempfile.mkdtemp()); return r.returncode, r.stdout + r.stderr
d = tempfile.mkdtemp()
jobs = {"train queue": (["bash", f"{ROOT}/scripts/run_train_queue.sh"], {}),
        "phase2 master (real)": (["bash", f"{ROOT}/scripts_dev/run_phase2_evals.sh"], dict(PROJECT_DIR=d, SKIP_CONDA="1", SKIP_PREFLIGHT="1")),
        "smoke": (["bash", f"{ROOT}/scripts_dev/smoke_phase2.sh"], {})}
for name, (cmd, env) in jobs.items():
    rc, out = run(cmd, **env); assert rc != 0 and ("RUN_PREFIX" in out or "CARE_TAG" in out), (name, "neither variable set -> must refuse", rc, out[-300:])
    rc, out = run(cmd, RUN_PREFIX="llama31_moe_fixed4", **env); assert rc != 0 and "CARE_TAG" in out, (name, "no CARE_TAG -> must refuse", rc, out[-300:])
    rc, out = run(cmd, CARE_TAG="llama31", **env); assert rc != 0 and "RUN_PREFIX" in out, (name, "no RUN_PREFIX -> must refuse", rc, out[-300:])
    print(f"T1 {name}: refuses with neither variable, without CARE_TAG=llama31, and without RUN_PREFIX: ok")
rc, out = run(["bash", f"{ROOT}/scripts/run_train_queue.sh"], RUN_PREFIX="llama31_moe_fixed4", CARE_TAG="llama31", CARE_DEVICE="cpu")
assert rc != 0 and "refusing to train" in out, out[-300:]
print("T2 train queue with the right env still refuses without CUDA: ok")
print("\nFAIL-CLOSED TESTS PASSED")
