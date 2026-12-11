"""S10b: fill the preregistration template with hashes; --lock writes the final files, commits and tags."""
import argparse, datetime, hashlib, json, os, subprocess, sys
import code_stamp
from common import MODEL_NAME, MODEL_REVISION

ap = argparse.ArgumentParser(); ap.add_argument("--lock", action="store_true"); args = ap.parse_args()
sh = lambda *c: subprocess.run(c, capture_output=True, text=True).stdout.strip()
H = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
head = sh("git", "rev-parse", "--short", "HEAD"); dirty = sh("git", "status", "--porcelain", "--untracked-files=no").splitlines()
hs = dict(ood=H("data/val_ood.json"), holdout=H("data/val_holdout.json"), weights=H("llama31_weights_manifest.json"), qwen=H("qwen_reference/preregistration_qwen.json"))
sub = {"UTC": utc, "GIT_COMMIT": head, "CODE_SHA12": code_stamp.code_hash()[:12], "MODEL": MODEL_NAME, "MODEL_REVISION": MODEL_REVISION,
       "WEIGHTS_SHA12": hs["weights"][:12], "HOLDOUT_SHA12": hs["holdout"][:12], "OOD_SHA12": hs["ood"][:12]}
txt = open("prereg/llama31_preregistration.template.md").read()
for k, v in sub.items(): txt = txt.replace("{{" + k + "}}", str(v))
assert "{{" not in txt, "unfilled placeholder in the template"
if not args.lock:
    open("prereg/llama31_preregistration_DRAFT.md", "w").write(txt); print(txt)
    print("\n[draft only] edit prereg/llama31_preregistration.template.md if needed, re-run, then run with --lock"); sys.exit(0)
assert not dirty, f"tracked files modified; commit them first: {dirty[:5]}"
assert not sh("git", "tag", "-l", "llama31-prereg-v1"), "tag exists: changes go in section 8 as a dated amendment, never a rewrite"
open("prereg/llama31_preregistration.md", "w").write(txt)
stmts = ["primary UQ metric: OOD-AUROC of u(w=0.5) on MMLU-far (OOD positive)", "prompt_len(confound) baseline and 1-MSP always reported",
         "OOD tests the fine-tuned distribution, not the base model's pretraining distribution (MMLU likely in pretraining)",
         "Q1: at matched achieved k-bar in [2,3], RFA flip% and harm% strictly below fixed k=2/3, pooled and in >=4/5 seeds",
         "Q3: accuracy claims only if paired delta>0 in >=4/5 seeds and per-seed 95% CI excludes 0 in >=3 seeds",
         "achieved and non-zero-weight k-bar always reported; unreachable arms reported, not dropped", "all 5 seeds analysed, none dropped",
         "H-bar/D-bar reported with and without BOS (position 0)", "Qwen results were seen: not a blind replication"]
os.makedirs("logs/phase2", exist_ok=True)
json.dump(dict(utc=utc, git_commit=head, git_dirty_files=0, seeds_available=[], seeds_planned=[42, 43, 44, 45, 46], ood_file="data/val_ood.json",
               ood_sha256=hs["ood"], holdout_sha256=hs["holdout"], weights_manifest_sha256=hs["weights"], model=MODEL_NAME, model_revision=MODEL_REVISION,
               code_sha=code_stamp.code_hash(), preregistered=stmts, document="prereg/llama31_preregistration.md"),
          open("logs/phase2/preregistration.json", "w"), indent=1)
subprocess.run(["git", "add", "-f", "prereg/llama31_preregistration.template.md", "prereg/llama31_preregistration.md", "logs/phase2/preregistration.json", "scripts_llama"], check=True)
subprocess.run(["git", "commit", "-q", "-m", "llama31: preregistration v1 (locked before any LLaMA result)"], check=True)
subprocess.run(["git", "tag", "-a", "llama31-prereg-v1", "-m", "preregistration v1"], check=True)
print("LOCKED at", sh("git", "rev-parse", "--short", "HEAD"), "| tag llama31-prereg-v1")
