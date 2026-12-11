import json, math, sys
import numpy as np
L = json.load(open("results/tokstats_llama31.json")); Q = json.load(open("results/tokstats_qwen25.json"))
R = json.load(open("qwen_reference/preflight_qwen.json")); P = json.load(open("results/preflight.json"))
bad = []
KEYS = ("n", "parse_fail", "gold_not_in_choices", "avg", "max", "max_answer_tok", "full_gt256")
get = lambda S, t: S["train"] if t == "train" else S["tasks"][t]
for t in R:
    for tag, a, b in (("PARITY tokstats(qwen) vs original Qwen preflight", get(Q, t), R[t]), ("CROSS-CHECK tokstats(llama) vs results/preflight.json", get(L, t), P[t])):
        if not (all(a[k] == b[k] for k in KEYS) and math.isclose(a["p95"], b["p95"], abs_tol=1e-6)): bad.append(f"{tag}: {t}")
print(f"{'set':14}{'avgQ':>7}{'avgL':>7}{'ratio':>7}{'p95Q':>7}{'p95L':>7}{'maxQ':>6}{'maxL':>6}{'ansL':>5}{'  gt256 Q/L':>16}{'LLtok L/Q':>11}")
for t in R:
    q, l = get(Q, t), get(L, t); ratio = l["avg"] / q["avg"]
    llr = f"{l['ll_tokens'] / q['ll_tokens']:11.3f}" if "ll_tokens" in l else f"{'':>11}"
    print(f"{t:14}{q['avg']:7.1f}{l['avg']:7.1f}{ratio:7.3f}{q['p95']:7.0f}{l['p95']:7.0f}{q['max']:6d}{l['max']:6d}{l['max_answer_tok']:5d}{q['full_gt256']:8d}/{l['full_gt256']:<7d}{llr}")
    if not 0.85 <= ratio <= 1.15: bad.append(f"avg-token ratio out of [0.85,1.15]: {t} {ratio:.3f}")
    if l["max_answer_tok"] > 2 or l.get("max_choice_tok", 0) > 2: bad.append(f"answer/choice > 2 tokens: {t}")
    if t != "train" and l["max"] + 8 > 1024: bad.append(f"prompt+8 > 1024: {t}")
if L["ood"]["max"] + 8 > 1024: bad.append("OOD prompt+8 > 1024")
tq, tl = (sum(S["tasks"][t]["ll_tokens"] for t in S["tasks"]) for S in (Q, L)); r = tl / tq
dev = L["train"]["full_gt256"] / R["train"]["full_gt256"] - 1
if abs(dev) > 0.15: bad.append(f"train truncation deviates {dev:+.1%} from Qwen")
print(f"\ntrain examples > 256 tokens: Qwen {R['train']['full_gt256']} vs LLaMA+BOS {L['train']['full_gt256']} ({dev:+.1%}) | P(batch of 16 pads to 256): Q {Q['train']['p_batch16_at_256']:.2f} L {L['train']['p_batch16_at_256']:.2f}")
print(f"OOD prompt tokens avg/p95/max: Qwen {Q['ood']['avg']}/{Q['ood']['p95']:.0f}/{Q['ood']['max']}  LLaMA {L['ood']['avg']}/{L['ood']['p95']:.0f}/{L['ood']['max']} | ID pooled mean: Q {np.mean(Q['len_id_pooled']):.1f} L {np.mean(L['len_id_pooled']):.1f}")
print(f"total LL-scoring tokens L/Q = {r:.3f} -> projected fixed-k LL eval ~ {15.5 * r * 1.07:.1f} min (15.5 min Qwen x token ratio x 1.07 model-compute ratio; an estimate)")
print("\nS4 " + ("PASSED" if not bad else "FAILED:\n  " + "\n  ".join(bad))); sys.exit(1 if bad else 0)
