"""Fail-fast checks before an unattended Phase-2 launch (CPU, ~seconds; --tests adds the full CPU test suite).
  python scripts_dev/26_phase2_preflight.py --seeds 42 43 44 45 46 [--tests]
Writes logs/phase2/preregistration.json (git commit, hashes of the frozen OOD file / holdout, methodology statements) so it is timestamped before results exist."""
import argparse, glob, hashlib, json, os, shutil, subprocess, sys, time
from ood_convert import verify_against_real, sha256_json
import code_stamp
from common import RUN_PREFIX
ap = argparse.ArgumentParser(); ap.add_argument("--seeds", nargs="+", type=int, default=[])
ap.add_argument("--ood", default="data/val_ood.json"); ap.add_argument("--arc", default="data/test/ARC-Challenge.json")
ap.add_argument("--tests", action="store_true"); ap.add_argument("--allow_busy", action="store_true"); ap.add_argument("--min_free_gb", type=float, default=20)
ap.add_argument("--tol", type=float, default=0.005)
ap.add_argument("--stamp_smoke", action="store_true", help="record that the GPU smoke test passed for the current code (called by smoke_phase2.sh)")
ap.add_argument("--bare", action="store_true", help="tests only: skip script-presence and smoke-stamp checks")
args = ap.parse_args(); bad, warn = [], []
if args.stamp_smoke: code_stamp.stamp(); print("smoke stamp written for code", code_stamp.code_hash()[:12]); sys.exit(0)
def ok(msg): print(f"  [ok]   {msg}")
def fail(msg): bad.append(msg); print(f"  [FAIL] {msg}")

REQUIRED = ["scripts_dev/" + f for f in ("19_calibrate.py", "20_eval_gates.py", "21_paired_stats.py", "22_flip_rate.py", "23_eval_uq.py", "24_uq_report.py",
             "27_phase2_summary.py", "knob_ok.py", "wb_note.py", "smoke_phase2.sh", "run_phase2_evals.sh")] + ["src_dev/" + f + ".py" for f in ("wb_log", "code_stamp")]
if not args.bare:
    print("== code files =="); miss = [f for f in REQUIRED if not os.path.exists(f)]
    (fail if miss else ok)("missing files (copy them into place; a missing knob_ok.py would make EVERY eval skip silently): " + ", ".join(miss) if miss else f"all {len(REQUIRED)} required scripts present")
    for f in [x for x in REQUIRED if x.endswith(".py") and os.path.exists(x)]:
        r = subprocess.run([sys.executable, "-m", "py_compile", f], capture_output=True, text=True)
        if r.returncode: fail(f"syntax error in {f}: {r.stderr[-200:]}")
    good, msg = code_stamp.check(); (ok if good else fail)("GPU smoke test: " + msg)
print("== data & format ==")
for f in ["data/val_holdout.json", args.ood] + [f"data/test/{t}.json" for t in ["boolq", "piqa", "social_i_qa", "hellaswag", "winogrande", "ARC-Easy", "ARC-Challenge", "openbookqa"]]:
    (ok if os.path.exists(f) else fail)(f"exists: {f}")
if os.path.exists(args.arc) and os.path.exists(args.ood):
    n, b, first = verify_against_real(args.arc)
    (ok if b / n <= args.tol else fail)(f"converter template reproduces real {os.path.basename(args.arc)}: {n - b}/{n} byte-exact")
    n2, b2, first2 = verify_against_real(args.ood)
    if b2 / n2 > args.tol:
        fail(f"OOD FILE FORMAT MISMATCH: only {n2 - b2}/{n2} OOD instructions round-trip under the template that matches the real ARC file. "
             f"Regenerate with scripts_dev/25_make_ood.py WITHOUT --skip_verify. First offender: {first2[:200]!r}")
    else: ok(f"OOD instructions match the training template ({n2 - b2}/{n2})")
    man = args.ood[:-5] + ".manifest.json"
    if os.path.exists(man):
        m = json.load(open(man)); (ok if m["sha256"] == sha256_json(json.load(open(args.ood))) else fail)("OOD manifest sha256 matches the file")
        if m["args"].get("skip_verify"): fail("OOD file was generated with --skip_verify (template never validated); regenerate")
    else: fail(f"missing {man}")

print("== checkpoints ==")
have = [s for s in args.seeds if os.path.exists(f"ckpt/{RUN_PREFIX}_s{s}/final.pt")]
(ok if have else fail)(f"final.pt present for seeds {have} (missing: {[s for s in args.seeds if s not in have]})")
for s in have:
    if not os.path.exists(f"results/{RUN_PREFIX}_s{s}/fixed4.json"): print(f"  [warn] seed {s}: results/{RUN_PREFIX}_s{s}/fixed4.json missing (paired stats vs fixed4 will skip it)")

print("== environment ==")
free = shutil.disk_usage(".").free / 2**30; (ok if free >= args.min_free_gb else fail)(f"free disk {free:.0f} GB (need >= {args.min_free_gb:g})")
try: os.makedirs("results/phase2_summary", exist_ok=True); open("results/phase2_summary/.w", "w").write("x"); ok("results/ writable")
except Exception as e: fail(f"cannot write results/: {e}")
try:
    for mod in ["rfa_gate", "baseline_gates", "gate_registry", "thermostat", "flip_analysis", "uq_probe", "uq_metrics", "contrib_gate", "paired_stats"]: __import__(mod)
    ok("all src_dev modules import")
except Exception as e: fail(f"import error: {e!r}")
busy = subprocess.run("pgrep -af 'scripts/(06_train|07_eval|20_eval_gates|23_eval_uq|19_calibrate|22_flip_rate)' | grep -v pgrep", shell=True, capture_output=True, text=True).stdout.strip()
if busy and not args.allow_busy: fail(f"GPU jobs already running:\n{busy}")
else: ok("no competing train/eval process")

if args.tests:
    print("== CPU test suites ==")
    for t in sorted(glob.glob("tests_dev/test_*.py")):
        r = subprocess.run([sys.executable, t], capture_output=True, text=True, env=dict(os.environ))
        (ok if r.returncode == 0 else fail)(f"{t}" + ("" if r.returncode == 0 else f"\n{r.stdout[-300:]}{r.stderr[-300:]}"))

os.makedirs("logs/phase2", exist_ok=True)
git = subprocess.run("git rev-parse --short HEAD; git status --porcelain --untracked-files=no | wc -l", shell=True, capture_output=True, text=True).stdout.split()
pre = dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), git_commit=git[0] if git else None, git_dirty_files=int(git[1]) if len(git) > 1 else None,
           seeds_available=have, ood_file=args.ood, ood_sha256=hashlib.sha256(open(args.ood, "rb").read()).hexdigest() if os.path.exists(args.ood) else None,
           holdout_sha256=hashlib.sha256(open("data/val_holdout.json", "rb").read()).hexdigest() if os.path.exists("data/val_holdout.json") else None,
           preregistered=["primary UQ metric: OOD-AUROC of u(w=0.5) on MMLU-far", "prompt_len(confound) baseline always reported",
                          "OOD tests the fine-tuning distribution, not the base model's pretraining distribution (MMLU likely seen in pretraining)",
                          "success criterion: at matched k_bar ~2-3, RFA net harm strictly lower than fixed k=2/k=3",
                          "H-bar/D-bar reported with and without the position-0 sink token"])
if not bad:
    p = "logs/phase2/preregistration.json"
    if not os.path.exists(p): json.dump(pre, open(p, "w"), indent=1); print(f"  wrote {p}")
print("\nPREFLIGHT " + ("FAILED: " + "; ".join(b.split(':')[0][:60] for b in bad) if bad else "PASSED"))
sys.exit(1 if bad else 0)
