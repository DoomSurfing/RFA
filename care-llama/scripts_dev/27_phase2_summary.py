"""Cross-seed tables from whatever Phase-2 outputs exist (safe to run any time, CPU only).
  python scripts_dev/27_phase2_summary.py [--seeds 42 43 44 45 46] [--ood ood_val_ood]
Writes results/phase2_summary/{summary.txt,accuracy.csv,uq.csv}. Mean +- sample std over seeds; n = number of seeds contributing."""
import argparse, csv, glob, json, os, re, statistics as st
import numpy as np
from uq_metrics import uq_report
from common import RUN_PREFIX
ap = argparse.ArgumentParser(); ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
ap.add_argument("--ood", default="ood_val_ood"); ap.add_argument("--np0", action="store_true"); ap.add_argument("--outdir", default="results/phase2_summary")
args = ap.parse_args(); os.makedirs(args.outdir, exist_ok=True)
ms = lambda v: (st.mean(v), st.stdev(v) if len(v) > 1 else float("nan"))
R = lambda s: f"results/{RUN_PREFIX}_s{s}"
lines, acc_rows, uq_rows = [], [["arm", "n_seeds", "avg_ll_mean", "avg_ll_std", "achieved_mean_k", "frac_k0"]], [["arm", "n_seeds", "metric", "mean", "std"]]

# ---- accuracy / achieved budget ----
tags = sorted({os.path.basename(f)[:-5] for s in args.seeds for f in glob.glob(f"{R(s)}/*.json")
               if re.fullmatch(r"(fixed\d+|.+_B\d+(\.\d+)?)", os.path.basename(f)[:-5]) and not f.endswith(".preds.json")})
lines.append("== LL accuracy (macro over 8 tasks), achieved mean active experts, k=0 fraction ==")
for t in sorted(tags, key=lambda x: (re.sub(r"\d+$", "", x), x)):
    a, ks, k0 = [], [], []
    for s in args.seeds:
        f = f"{R(s)}/{t}.json"
        if not os.path.exists(f): continue
        d = json.load(open(f)); 
        if "avg_ll" not in d: continue
        a.append(d["avg_ll"])
        kh = np.sum([x["k_hist"] for x in d["tasks"].values() if "k_hist" in x], axis=0) if any("k_hist" in x for x in d["tasks"].values()) else None
        if kh is not None: ks.append(float((kh * np.arange(len(kh))).sum() / kh.sum())); k0.append(float(kh[0] / kh.sum()))
    if not a: continue
    m, sd = ms(a); kk = f"{st.mean(ks):.3f}" if ks else "-"; z = f"{100 * st.mean(k0):.1f}%" if k0 else "-"
    lines.append(f"{t:34} n={len(a)}  {m:6.2f} +- {sd:4.2f}   k_bar {kk:>6}   k0 {z:>6}")
    acc_rows.append([t, len(a), round(m, 3), round(sd, 3) if sd == sd else "", kk, z])

# ---- UQ ----
def pool(s, tag, prefix):
    fs = sorted(glob.glob(f"{R(s)}/uq_{tag}__{prefix}*.json")); 
    if not fs: return None
    d = [json.load(open(f)) for f in fs]; keys = ["correct", "msp", "ent", "H", "D", "len"]
    out = {k: np.concatenate([np.array(x[k]) for x in d]) for k in keys if all(k in x for x in d)}
    if args.np0 and all("H_np0" in x for x in d): out["H"] = np.concatenate([np.array(x["H_np0"]) for x in d]); out["D"] = np.concatenate([np.array(x["D_np0"]) for x in d])
    return out
utags = sorted({re.match(r"uq_(.+)__id_", os.path.basename(f)).group(1) for s in args.seeds for f in glob.glob(f"{R(s)}/uq_*__id_*.json")})
lines.append(f"\n== UQ: pooled ID vs {args.ood}  (sink token {'EXCLUDED' if args.np0 else 'included'}; OOD-AUROC higher = better; PRIMARY = u(w=0.5)) ==")
if utags:
    per = {}
    for t in utags:
        for s in args.seeds:
            i, o = pool(s, t, "id_"), pool(s, t, args.ood)
            if i is None or o is None: continue
            r = uq_report(i, o, n_boot=0); per.setdefault(t, []).append(r)
    cols = ["acc", "ece_msp", "1-msp", "router_H", "disagreement_D", "u(w=0.5)", "prompt_len(confound)"]
    lines.append(f"{'arm':26}{'n':>3}" + "".join(f"{c:>22}" for c in cols))
    for t, rs in per.items():
        row, cells = [], []
        for c in cols:
            v = [100 * r["acc"] if c == "acc" else r["ece_msp"] if c == "ece_msp" else r["ood_auroc"].get(c, float("nan")) for r in rs]
            m, sd = ms(v); cells.append(f"{m:8.3f}+-{sd:5.3f}" if sd == sd else f"{m:8.3f}      "); uq_rows.append([t, len(rs), c, round(m, 4), round(sd, 4) if sd == sd else ""])
        lines.append(f"{t:26}{len(rs):>3}" + "".join(f"{x:>22}" for x in cells))
else: lines.append("(no UQ outputs yet)")
txt = "\n".join(lines); print(txt)
open(f"{args.outdir}/summary.txt", "w").write(txt + "\n")
csv.writer(open(f"{args.outdir}/accuracy.csv", "w", newline="")).writerows(acc_rows); csv.writer(open(f"{args.outdir}/uq.csv", "w", newline="")).writerows(uq_rows)
