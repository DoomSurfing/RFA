"""S5: OOD set vs ID under LLaMA(+BOS) and Qwen token lengths. CPU only -> results/ood_alignment_llama31.json"""
import hashlib, json, sys
import numpy as np
from ood_convert import verify_against_real, sha256_json
from uq_metrics import auroc

L = json.load(open("results/tokstats_llama31.json")); Q = json.load(open("results/tokstats_qwen25.json"))
pre = json.load(open("qwen_reference/preregistration_qwen.json")); bad = []
n, f, _ = verify_against_real("data/test/ARC-Challenge.json"); print(f"ARC-Challenge template round-trip: {n - f}/{n} byte-exact")
if f: bad.append("ARC template does not reproduce the real file")
n2, f2, _ = verify_against_real("data/val_ood.json"); print(f"OOD file template round-trip:      {n2 - f2}/{n2} byte-exact")
if f2: bad.append("OOD instructions do not match the template")
raw = hashlib.sha256(open("data/val_ood.json", "rb").read()).hexdigest()
man = json.load(open("data/val_ood.manifest.json")); canon = sha256_json(json.load(open("data/val_ood.json")))
print(f"OOD raw sha {raw[:12]} (prereg {pre['ood_sha256'][:12]}) | canonical sha {canon[:12]} (manifest {man['sha256'][:12]})")
if raw != pre["ood_sha256"] or canon != man["sha256"]: bad.append("OOD file differs from the frozen one")
print("OOD answer positions (manifest):", man["answer_positions"], "| per-group:", set(man["per_group"].values()))

d = lambda a: f"avg {np.mean(a):6.1f}  p50 {np.percentile(a, 50):5.0f}  p95 {np.percentile(a, 95):5.0f}  max {int(np.max(a)):4d}"
res = {}
for name, S in (("qwen25", Q), ("llama31", L)):
    au = auroc(S["len_ood"], S["len_id_pooled"]); res[name] = dict(auroc_prompt_len=au, ood_avg=float(np.mean(S["len_ood"])), id_avg=float(np.mean(S["len_id_pooled"])))
    print(f"{name:8} ID pooled (n={len(S['len_id_pooled'])}): {d(S['len_id_pooled'])}\n{'':8} OOD        (n={len(S['len_ood'])}): {d(S['len_ood'])}\n{'':8} prompt_len(confound) AUROC, OOD positive = {au:.4f}")
if round(res["qwen25"]["auroc_prompt_len"], 3) != 0.573: bad.append(f"Qwen length AUROC {res['qwen25']['auroc_prompt_len']:.4f} != 0.573 reported by the 40 Phase-2 UQ runs")
if abs(res["llama31"]["auroc_prompt_len"] - res["qwen25"]["auroc_prompt_len"]) > 0.01: bad.append("LLaMA length-confound AUROC differs from Qwen by > 0.01")
lo = np.array(L["len_ood"])
if lo.max() + 8 > 1024: bad.append("OOD prompt+8 > 1024 under LLaMA")
if int((lo > 768).sum()): bad.append(f"{int((lo > 768).sum())} OOD prompts exceed the 768 generator filter under LLaMA")
print(f"OOD prompts > 768 tokens under LLaMA: {int((lo > 768).sum())} | > 256: {int((lo > 256).sum())} (eval never truncates) | parse_fail {L['ood']['parse_fail']} gold_not_in_choices {L['ood']['gold_not_in_choices']}")
res["decision"] = "keep the same 1000 examples; no regeneration" if not bad else "FAILED"
json.dump(res, open("results/ood_alignment_llama31.json", "w"), indent=1)
print("\nS5 " + ("PASSED -> keep the same 1000 OOD examples (no regeneration)" if not bad else "FAILED:\n  " + "\n  ".join(bad))); sys.exit(1 if bad else 0)
