"""Pilot report: LLaMA seed 42 vs Qwen seed 42 (read-only) and the paper's LLaMA-3.1-8B Table 1 rows. stdlib only."""
import json, os
T = ["boolq", "piqa", "social_iqa", "hellaswag", "winogrande", "arc_easy", "arc_challenge", "openbookqa"]
RUN, QD = "llama31_moe_fixed4_s42", "/workspace/projects/care/results/moe_fixed4_s42"
L, Q = json.load(open(f"results/{RUN}/fixed4.json")), json.load(open(f"{QD}/fixed4.json"))
paper = {"paper LoRA": [70.3, 84.7, 77.4, 90.4, 82.9, 87.0, 78.6, 83.1, 81.8], "paper MixLoRA": [73.8, 88.5, 80.9, 94.0, 85.9, 90.6, 80.6, 86.5, 85.1],
         "paper FlyLoRA": [74.7, 89.3, 81.8, 94.8, 86.8, 91.5, 81.5, 87.4, 86.0], "paper CARE": [75.3, 89.6, 82.3, 94.9, 87.5, 91.9, 82.6, 88.0, 86.5]}
QW5 = {1: 81.49, 2: 85.85, 3: 86.62, 4: 86.97, 6: 87.26, 8: 87.30}          # Qwen 5-seed LL means (handoff snapshot 2026-10-08)
vec = lambda d, m: [d["tasks"][t][f"acc_{m}"] for t in T] + [d[f"avg_{m}"]]
row = lambda n, v: print(f"{n:22}" + "".join(f"{x:8.2f}" for x in v))
print(f"{'':22}" + "".join(f"{t[:7]:>8}" for t in T) + f"{'avg':>8}")
for n, d in (("LLaMA s42", L), ("Qwen  s42", Q)):
    for m in ("ll", "gen"): row(f"{n} {m.upper()}", vec(d, m))
for n, v in paper.items(): row(n, v)
print("\nLL-vs-gen agreement % per task:", {t[:6]: round(L["tasks"][t]["agree_ll_gen"], 1) for t in T})
print("gen_unparsed per task:", {t[:6]: L["tasks"][t]["gen_unparsed"] for t in T}, "| nominal mean_k:", {round(L["tasks"][t]["mean_k"], 3) for t in T})
print("\nfixed-k frontier, LL average:      k   LLaMA s42   Qwen s42   Qwen 5-seed")
for k in (1, 2, 3, 4, 6, 8):
    g = lambda b: json.load(open(f"{b}/fixed{k}.json"))["avg_ll"] if os.path.exists(f"{b}/fixed{k}.json") else float("nan")
    print(f"{'':33}{k}   {g('results/' + RUN):9.2f}  {g(QD):9.2f}  {QW5[k]:10.2f}")
V = [json.loads(l) for l in open(f"logs/train/{RUN}.val.jsonl") if l.strip()]; S = json.load(open(f"ckpt/{RUN}/train_summary.json"))
print(f"\nfinal val {V[-1]} | train {S['minutes'] / 60:.2f} h | skipped {S['n_skipped']} | peak reserved {S['peak_reserved_gib']:.1f} GiB")
print("health gate (val_loss <= 0.25 and exact >= 90):", "PASS" if V[-1]["val_loss"] <= 0.25 and V[-1]["val_exact"] >= 90 else "FAIL")
