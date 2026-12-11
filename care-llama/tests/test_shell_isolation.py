import glob, os, re, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sh = sorted(glob.glob(f"{ROOT}/scripts/*.sh") + glob.glob(f"{ROOT}/scripts_dev/*.sh")); assert sh
for f in sh:
    r = subprocess.run(["bash", "-n", f], capture_output=True, text=True); assert r.returncode == 0, (f, r.stderr[-300:])
print(f"T1 bash -n passes for {len(sh)} shell scripts: ok")

STUB = "DISABLED in the llama31 worktree"
Q = re.compile(r"/workspace/projects/care(?![-\w])|/tmp/care_(overnight|phase2)\.lock")
bad = []
for pat in ("scripts/*.sh", "scripts_dev/*.sh", "scripts/*.py", "scripts_dev/*.py", "src/*.py", "src_dev/*.py"):
    for f in glob.glob(f"{ROOT}/{pat}"):
        s = open(f).read()
        if STUB in s: continue
        bad += [f"{os.path.relpath(f, ROOT)}:{i}: {l.strip()[:110]}" for i, l in enumerate(s.splitlines(), 1) if Q.search(l)]
assert not bad, "live scripts reference the Qwen tree or Qwen locks:\n" + "\n".join(bad)
print("T2 no live script references the Qwen tree path or the Qwen lock files: ok")

def dry(prefix, ckpts):
    d = tempfile.mkdtemp()
    for c in ckpts:
        os.makedirs(f"{d}/ckpt/{c}"); open(f"{d}/ckpt/{c}/final.pt", "w").write("x")
    env = dict(os.environ, PROJECT_DIR=d, DRY="1", SKIP_PREFLIGHT="1", SKIP_CONDA="1", SEEDS="42", TIERS="1", RUN_PREFIX=prefix, LOCK_PREFIX="/tmp/care_isotest")
    return subprocess.run(["bash", f"{ROOT}/scripts_dev/run_phase2_evals.sh"], capture_output=True, text=True, env=env, cwd=d)
r = dry("llama31_moe_fixed4", ["moe_fixed4_s42"])
assert r.returncode == 1 and "NO_READY_SEEDS" in r.stdout + r.stderr, r.stdout[-400:] + r.stderr[-400:]
r = dry("llama31_moe_fixed4", ["llama31_moe_fixed4_s42"])
assert r.returncode == 0 and "[dry] eval llama31_moe_fixed4_s42" in r.stdout, r.stdout[-600:] + r.stderr[-400:]
assert not re.search(r"(?<!llama31_)moe_fixed4_s42", r.stdout), "a Qwen-style run name leaked into the LLaMA plan"
print("T3 master script: a Qwen-named checkpoint is invisible to the LLaMA prefix; LLaMA runs get the LLaMA prefix everywhere: ok")

q = open(f"{ROOT}/scripts/run_train_queue.sh").read()
assert "--skip_mult 0.0 --no_watchdog" in q and "--skip_mult 30" not in q and "${RUN_PREFIX}_s$" in q and "moe_fixed4_s$" not in q
assert "refusing to train" in q and "42 43 44 45 46" in q
print("T4 train queue keeps Recipe B flags, prefix-aware, refuses without CUDA, seed 42 first: ok")
for f in ("run_recipeB.sh", "run_overnight.sh"):
    r = subprocess.run(["bash", f"{ROOT}/scripts/{f}"], capture_output=True, text=True)
    assert r.returncode == 1 and "disabled" in r.stderr, f
print("T5 Qwen-era queues are disabled stubs: ok")
print("\nSHELL ISOLATION TESTS PASSED")
