import json, os, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASKS = ["boolq", "piqa", "social_iqa", "hellaswag", "winogrande", "arc_easy", "arc_challenge", "openbookqa"]
def mk(d, run, avg):
    os.makedirs(f"{d}/results/{run}", exist_ok=True)
    json.dump(dict(tasks={t: dict(acc_ll=avg, acc_gen=avg, mean_k=4.0) for t in TASKS}, avg_ll=avg, avg_gen=avg), open(f"{d}/results/{run}/fixed4.json", "w"))
d = tempfile.mkdtemp()
mk(d, "llama31_moe_fixed4_s42", 85.0); mk(d, "moe_fixed4_s42", 90.0); mk(d, "moe_fixed4_s43", 91.0)    # the last two play the role of Qwen results
env = dict(os.environ, RUN_PREFIX="llama31_moe_fixed4", PYTHONPATH=f"{ROOT}/src:{ROOT}/src_dev")
r = subprocess.run([sys.executable, f"{ROOT}/scripts/17_collect.py"], cwd=d, env=env, capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-600:]
out = open(f"{d}/results/overnight_summary/summary_latest.txt").read()
assert "[42]" in out and "85.00" in out and "90.00" not in out and "91.00" not in out, out
print("T1 17_collect sees only the active RUN_PREFIX (Qwen-named results ignored): ok")
r = subprocess.run([sys.executable, f"{ROOT}/scripts_dev/27_phase2_summary.py", "--seeds", "42", "43", "--outdir", "results/ps"], cwd=d, env=env, capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-600:]
assert "n=1" in r.stdout and "n=2" not in r.stdout and "85.00" in r.stdout and "90.00" not in r.stdout, r.stdout
print("T2 27_phase2_summary sees only the active RUN_PREFIX: ok")
for f, needle in [("scripts_dev/21_paired_stats.py", "default=RUN_PREFIX"), ("scripts/08_aggregate.py", "default=RUN_PREFIX"), ("scripts_dev/26_phase2_preflight.py", "{RUN_PREFIX}_s{s}")]:
    assert needle in open(f"{ROOT}/{f}").read(), f
assert '"src/*.py"' in open(f"{ROOT}/src_dev/code_stamp.py").read()
assert "-phase2-master" in open(f"{ROOT}/scripts_dev/wb_note.py").read() and '"phase2-master")' not in open(f"{ROOT}/scripts_dev/wb_note.py").read()
print("T3 defaults of 21/08/26, code stamp covers src/, wb_note default id can never be the Qwen master run: ok")
print("\nRUN IDENTITY TESTS PASSED")
