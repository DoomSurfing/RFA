import json, os, subprocess, sys, tempfile, shutil
import numpy as np
from ood_convert import build_instruction, to_example, sha256_json
HERE = os.path.abspath(os.path.dirname(__file__)); ROOT = os.path.dirname(HERE)
ENV = dict(os.environ, RUN_PREFIX="moe_fixed4", LOCK_PREFIX="/tmp/care_orchtest", PYTHONPATH=os.pathsep.join([f"{ROOT}/src", f"{ROOT}/src_dev"]))
def sh(cmd, cwd, **kw): return subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True, env=dict(ENV, **kw.get("env", {})))
rng = np.random.default_rng(0)

def make_project(ood_newline=False, with_manifest=True):
    d = tempfile.mkdtemp(); os.makedirs(f"{d}/data/test"); os.makedirs(f"{d}/ckpt/moe_fixed4_s42"); os.makedirs(f"{d}/results/moe_fixed4_s42")
    open(f"{d}/ckpt/moe_fixed4_s42/final.pt", "w").write("x"); json.dump([], open(f"{d}/data/val_holdout.json", "w"))
    for t in ["boolq", "piqa", "social_i_qa", "hellaswag", "winogrande", "ARC-Easy", "openbookqa"]: json.dump([], open(f"{d}/data/test/{t}.json", "w"))
    arc = [to_example(f"Question {i}?", [f"opt a{i}", f"opt b{i}", f"opt c{i}", f"opt d{i}"], i % 4) for i in range(40)]
    json.dump(arc, open(f"{d}/data/test/ARC-Challenge.json", "w"))
    ood = [to_example(f"Law question {i}?", [f"x{i}", f"y{i}", f"z{i}", f"w{i}"], i % 4) for i in range(30)]
    if ood_newline:                                                    # the format bug: choices on separate lines
        for e in ood: e["instruction"] = e["instruction"].replace(" Answer", "\nAnswer")
    json.dump(ood, open(f"{d}/data/val_ood.json", "w"))
    if with_manifest: json.dump(dict(sha256=sha256_json(ood), args=dict(skip_verify=False)), open(f"{d}/data/val_ood.manifest.json", "w"))
    return d

# T1 preflight passes on a consistent project, and BLOCKS the newline-format OOD file (the real bug found earlier)
d = make_project(); r = sh(f"{sys.executable} {ROOT}/scripts_dev/26_phase2_preflight.py --seeds 42 43 --min_free_gb 0 --bare", d)
assert r.returncode == 0 and "PREFLIGHT PASSED" in r.stdout, r.stdout[-1500:] + r.stderr[-500:]
assert os.path.exists(f"{d}/logs/phase2/preregistration.json") and "seed 43" not in r.stdout.split("checkpoints")[0]
pre = json.load(open(f"{d}/logs/phase2/preregistration.json")); assert pre["seeds_available"] == [42] and len(pre["ood_sha256"]) == 64 and any("u(w=0.5)" in x for x in pre["preregistered"])
d2 = make_project(ood_newline=True); r = sh(f"{sys.executable} {ROOT}/scripts_dev/26_phase2_preflight.py --seeds 42 --min_free_gb 0 --bare", d2)
assert r.returncode == 1 and "OOD FILE FORMAT MISMATCH" in r.stdout and not os.path.exists(f"{d2}/logs/phase2/preregistration.json")
d3 = make_project(with_manifest=False); assert sh(f"{sys.executable} {ROOT}/scripts_dev/26_phase2_preflight.py --seeds 42 --min_free_gb 0 --bare", d3).returncode == 1
d4 = make_project(); json.dump(dict(sha256="bad", args={}), open(f"{d4}/data/val_ood.manifest.json", "w")); assert sh(f"{sys.executable} {ROOT}/scripts_dev/26_phase2_preflight.py --seeds 42 --min_free_gb 0 --bare", d4).returncode == 1
d5 = make_project(); shutil.rmtree(f"{d5}/ckpt"); r = sh(f"{sys.executable} {ROOT}/scripts_dev/26_phase2_preflight.py --seeds 42 --min_free_gb 0 --bare", d5); assert r.returncode == 1
print("T1 preflight: passes a consistent project; blocks newline-format OOD file, missing/incorrect manifest, missing checkpoints; writes pre-registration: ok")

# T2 knob_ok
kn = dict(runs={"r": {"g": {"3": dict(status="ok"), "2": dict(status="unreachable_low")}}}); json.dump(kn, open(f"{d}/results/calibrated_knobs.json", "w"))
k = lambda a: sh(f"{sys.executable} {ROOT}/scripts_dev/knob_ok.py r {a}", d).returncode
assert k("g 3") == 0 and k("g 2") == 1 and k("g 4") == 1 and k("h 3") == 1
print("T2 knob_ok: ok / unreachable / missing budget / missing gate: ok")

# T3 summary on fake multi-seed outputs
p = make_project(); N = 16
for s in (42, 43):
    rd = f"{p}/results/moe_fixed4_s{s}"; os.makedirs(rd, exist_ok=True)
    json.dump(dict(avg_ll=86.0 + s % 5 * 0.1, tasks={"boolq": dict(acc_ll=70.0)}), open(f"{rd}/fixed3.json", "w"))
    kh = [0] * (N + 1); kh[0], kh[2], kh[4] = 10, 50, 40
    json.dump(dict(avg_ll=86.5 + s % 3 * 0.1, tasks={"boolq": dict(acc_ll=71.0, k_hist=kh), "piqa": dict(acc_ll=88.0, k_hist=kh)}), open(f"{rd}/rfa_k8_B3.json", "w"))
    for tag, sep in (("fixed4", 0.0), ("rfa_k8_B3", 0.15)):
        for name, n, h, dd, ln in (("id_boolq", 300, 2, 2, 40), ("id_piqa", 300, 2, 2, 80), ("ood_val_ood", 400, 3 + sep * 10, 4, 120)):
            c = rng.random(n) < (0.85 if name.startswith("id") else 0.5)
            json.dump(dict(correct=c.tolist(), msp=np.where(c, rng.beta(8, 2, n), rng.beta(3, 3, n)).tolist(), ent=rng.random(n).tolist(),
                           H=rng.beta(h, 5, n).tolist(), D=rng.beta(dd, 6, n).tolist(), H_np0=rng.beta(h, 5, n).tolist(), D_np0=rng.beta(dd, 6, n).tolist(),
                           len=rng.integers(ln - 10, ln + 10, n).tolist()), open(f"{rd}/uq_{tag}__{name}.json", "w"))
r = sh(f"{sys.executable} {ROOT}/scripts_dev/27_phase2_summary.py --seeds 42 43", p); assert r.returncode == 0, r.stderr[-800:]
t = open(f"{p}/results/phase2_summary/summary.txt").read()
assert "rfa_k8_B3" in t and "n=2" in t and "fixed3" in t and "k0   10.0%" in t.replace("  ", " ") or "10.0%" in t
assert "k_bar  2.600" in t.replace("   ", "  ") or "2.600" in t                       # (10*0+50*2+40*4)/100 = 2.6
assert "u(w=0.5)" in t and "prompt_len(confound)" in t and "fixed4" in t
assert all(os.path.exists(f"{p}/results/phase2_summary/{f}") for f in ("accuracy.csv", "uq.csv"))
r = sh(f"{sys.executable} {ROOT}/scripts_dev/27_phase2_summary.py --seeds 42 43 --np0 --outdir results/phase2_summary/no_pos0", p); assert r.returncode == 0 and "EXCLUDED" in r.stdout
print("T3 summary: accuracy/k_bar/k0 (2.600, 10%), UQ table incl. u(w=0.5) and prompt-length confound, np0 variant, csv files: ok")

# T4 master script dry run: plan, seed skipping, counts, no side effects
p = make_project()   # fresh project: T3 left result files behind
for s in (42, 43): os.makedirs(f"{p}/ckpt/moe_fixed4_s{s}", exist_ok=True); open(f"{p}/ckpt/moe_fixed4_s{s}/final.pt", "w").write("x")
base = dict(PROJECT_DIR=p, DRY="1", SKIP_PREFLIGHT="1", SKIP_CONDA="1")
r = sh(f"bash {ROOT}/scripts_dev/run_phase2_evals.sh", p, env=dict(base, SEEDS="42 43 44 45 46", TIERS="1"))
assert r.returncode == 0 and r.stdout.count("[dry] eval") == 2 * 14 and "SEED_SKIP 44" in r.stdout and "SEED_SKIP 46" in r.stdout and r.stdout.count("[dry] flip") == 2
assert "ESTIMATED GPU TIME" in r.stdout and not os.path.exists(f"{p}/STOP_PHASE2")
r = sh(f"bash {ROOT}/scripts_dev/run_phase2_evals.sh", p, env=dict(base, SEEDS="42", TIERS="2")); assert r.stdout.count("[dry] uq") == 8 and "uq moe_fixed4_s42 care_B4" in r.stdout and "uq moe_fixed4_s42 fixed2" in r.stdout
r = sh(f"bash {ROOT}/scripts_dev/run_phase2_evals.sh", p, env=dict(base, SEEDS="42", TIERS="3")); assert r.stdout.count("[dry] eval") == 7 + 6 and "random_two_point_B2" in r.stdout
os.makedirs(f"{p}/results/moe_fixed4_s42", exist_ok=True)                                       # resumability: existing outputs are skipped
r = sh(f"bash {ROOT}/scripts_dev/run_phase2_evals.sh", p, env=dict(base, SEEDS="42", TIERS="1")); n_before = r.stdout.count("[dry] eval")
open(f"{p}/results/moe_fixed4_s42/rfa_k8_B2.json", "w").write("{}"); r = sh(f"bash {ROOT}/scripts_dev/run_phase2_evals.sh", p, env=dict(base, SEEDS="42", TIERS="1"))
assert r.stdout.count("[dry] eval") == n_before - 1
r = sh(f"bash {ROOT}/scripts_dev/run_phase2_evals.sh", p, env=dict(base, SEEDS="45", TIERS="1")); assert r.returncode == 1                  # no ready seed -> refuses
print("T4 master script (dry): tier plans (14 evals/seed, 8 UQ, 13 extras), missing seeds skipped, resumable, refuses with no ready seed: ok")
print("\nALL ORCHESTRATION TESTS PASSED")

# T5 non-bare preflight reports missing scripts (the failure mode that would make every eval skip) and a missing smoke stamp
d6 = make_project(); r = sh(f"{sys.executable} {ROOT}/scripts_dev/26_phase2_preflight.py --seeds 42 --min_free_gb 0", d6)
assert r.returncode == 1 and "missing files" in r.stdout and "knob_ok.py" in r.stdout and "smoke" in r.stdout
print("T5 preflight (non-bare) flags missing scripts such as knob_ok.py and the absent smoke-test stamp: ok")
print("ALL ORCHESTRATION TESTS PASSED (incl. T5)")
