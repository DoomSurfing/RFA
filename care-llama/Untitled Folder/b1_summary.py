import json, os, statistics as S
import numpy as np
from paired_stats import paired_bootstrap

SEEDS = [42, 43, 44, 45, 46]
ARMS = [("results", "rfa_k8_bypass_B3"), ("results_b", "fixed_bypass_B3"), ("results_b", "random_skip_profile_B3"),
        ("results_b", "random_skip_uniform_B3"), ("results_b", "static_skip_B3"), ("results", "fixed3"), ("results", "fixed4")]
P = lambda root, tag, s, ext="json": f"{root}/llama31_moe_fixed4_s{s}/{tag}.{ext}"


def kbar(d):
    hs = [t["k_hist"] for t in d["tasks"].values() if "k_hist" in t]
    if not hs:
        return float("nan"), float("nan")
    h = np.sum(hs, 0)
    return float((h * np.arange(len(h))).sum() / h.sum()), float(h[0] / h.sum())


print(f"{'arm':26}" + "".join(f"{s:>8}" for s in SEEDS) + "    mean   k_bar   k0%")
acc = {}
for root, tag in ARMS:
    row, ks, k0s = [], [], []
    for s in SEEDS:
        p = P(root, tag, s)
        if os.path.exists(p):
            d = json.load(open(p))
            row.append(d["avg_ll"])
            k, k0 = kbar(d)
            ks.append(k)
            k0s.append(k0)
        else:
            row.append(float("nan"))
    acc[tag] = row
    ok = [v for v in row if v == v]
    kk = np.nanmean(ks) if ks else float("nan")
    print(f"{tag:26}" + "".join(f"{v:8.2f}" for v in row) + f"  {np.mean(ok) if ok else float('nan'):7.2f} {kk:6.2f} {100 * np.nanmean(k0s) if k0s else float('nan'):5.1f}")

print("\npaired bootstrap, macro LL accuracy, RFA-bypass B3 minus control (per seed delta [95% CI over test examples]):")
for root, tag in ARMS[1:]:
    out = []
    for s in SEEDS:
        a, b = P("results", "rfa_k8_bypass_B3", s, "preds.json"), P(root, tag, s, "preds.json")
        if not (os.path.exists(a) and os.path.exists(b)):
            continue
        A, B = json.load(open(a)), json.load(open(b))
        cA = {t: np.array(v["ll"]) == np.array(v["gold"]) for t, v in A.items()}
        cB = {t: np.array(v["ll"]) == np.array(v["gold"]) for t, v in B.items()}
        d, lo, hi = paired_bootstrap(cA, cB, 500, seed=s)
        out.append((s, d, lo, hi))
    if out:
        print(f"  vs {tag:24} " + "  ".join(f"s{s}:{d:+.2f}[{lo:+.2f},{hi:+.2f}]" for s, d, lo, hi in out) + f" | mean {np.mean([o[1] for o in out]):+.2f}")
