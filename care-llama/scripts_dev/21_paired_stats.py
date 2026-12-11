"""Paired comparison of two gate arms on saved LL predictions. usage:
  python scripts_dev/21_paired_stats.py --seeds 42 43 --a rfa_k8_B3 --b care_B3 [--boot 2000]
Per seed: macro-accuracy delta (A-B) with paired bootstrap 95% CI over test examples (same resample for both arms).
Across seeds: mean +- sample std of the per-seed deltas and the count of seeds with delta > 0 (5 seeds = LOW power; say so in the paper)."""
import argparse, json, statistics as st, numpy as np
from paired_stats import paired_bootstrap
from common import RUN_PREFIX
ap = argparse.ArgumentParser()
ap.add_argument("--seeds", nargs="+", type=int, required=True); ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--method", default=RUN_PREFIX)
args = ap.parse_args()
def corr(seed, tag):
    P = json.load(open(f"results/{args.method}_s{seed}/{tag}.preds.json"))
    return {t: np.array(p["ll"]) == np.array(p["gold"]) for t, p in P.items()}
ds = []
for s in args.seeds:
    d, lo, hi = paired_bootstrap(corr(s, args.a), corr(s, args.b), args.boot, seed=s)
    ds.append(d); print(f"seed {s}: {args.a} - {args.b} = {d:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
if len(ds) > 1:
    print(f"across seeds: {st.mean(ds):+.3f} +- {st.stdev(ds):.3f} (sample std) | seeds with delta>0: {sum(x > 0 for x in ds)}/{len(ds)}")
