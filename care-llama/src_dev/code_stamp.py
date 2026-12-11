"""Hash of the code a Phase-2 run depends on. The smoke test stamps it; preflight refuses to start the long run if the code changed since."""
import glob, hashlib, json, os

PATTERNS = ["src/*.py", "src_dev/*.py", "scripts_dev/19_*.py", "scripts_dev/2[0-4]_*.py", "scripts_dev/27_*.py", "scripts_dev/knob_ok.py",
            "scripts_dev/wb_note.py", "scripts_dev/run_phase2_evals.sh"]
STAMP = "logs/phase2/smoke_passed.json"

def code_hash(root="."):
    h = hashlib.sha256()
    for f in sorted({x for p in PATTERNS for x in glob.glob(os.path.join(root, p))}):
        h.update(os.path.relpath(f, root).encode()); h.update(open(f, "rb").read())
    return h.hexdigest()

def stamp(root="."):
    os.makedirs(os.path.join(root, "logs/phase2"), exist_ok=True)
    json.dump(dict(code_sha=code_hash(root)), open(os.path.join(root, STAMP), "w"))

def check(root="."):
    """(ok, message)"""
    p = os.path.join(root, STAMP)
    if not os.path.exists(p): return False, "smoke test has not passed yet: run  bash scripts_dev/smoke_phase2.sh"
    return (json.load(open(p))["code_sha"] == code_hash(root),
            "ok" if json.load(open(p))["code_sha"] == code_hash(root) else "code changed since the smoke test passed: re-run  bash scripts_dev/smoke_phase2.sh")
