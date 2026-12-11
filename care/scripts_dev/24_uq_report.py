"""Pool ID tasks, compare against OOD sets, print Accuracy / ECE(12 bins) / OOD-AUROC table per gate (CARE Table 3/4 style).
  python scripts_dev/24_uq_report.py --run moe_fixed4_s42 --gates fixed4 care_tau0.74 rfa_k8_B3 --ood ood_mmlu"""
import argparse, glob, json, os
import numpy as np
from uq_metrics import uq_report
ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--gates", nargs="+", required=True)
ap.add_argument("--ood", nargs="*", default=[]); ap.add_argument("--boot", type=int, default=500); ap.add_argument("--out", default=None); ap.add_argument("--np0", action="store_true", help="use H/D with the sink token (position 0) excluded")
args = ap.parse_args()
def _swap(r):
    if args.np0:
        assert "H_np0" in r, "files predate H_np0; re-run 23_eval_uq.py"
        r["H"], r["D"] = r["H_np0"], r["D_np0"]
    return r
def pool(gate, prefix):
    fs = sorted(glob.glob(f"results/{args.run}/uq_{gate}__{prefix}*.json")); assert fs, f"no files for {gate} {prefix}"
    d = [json.load(open(f)) for f in fs]
    return _swap({k: np.concatenate([np.array(x[k]) for x in d]) for k in ("correct", "msp", "ent", "H", "D", "len", "H_np0", "D_np0") if all(k in x for x in d)})
rep = {}
for g in args.gates:
    idd = pool(g, "id_")
    rep[g] = {o: uq_report(idd, pool(g, o), n_boot=args.boot) for o in args.ood} if args.ood else {"-": uq_report(idd, None)}
    print(f"\n=== {g} | pooled ID n={len(idd['correct'])} ===")
    for o, r in rep[g].items():
        print(f"acc {100 * r['acc']:.2f} | ECE(msp,12 bins) {r['ece_msp']:.3f} | AURC {r['aurc_msp']:.4f} | sel.acc@80% msp {100 * r['sel_acc80_msp']:.2f}"
              + (f" | sel.acc@80% u {100 * r['sel_acc80_u']:.2f}" if 'sel_acc80_u' in r else ""))
        for k, v in r.get("ood_auroc", {}).items():
            lo, hi = r["ood_auroc_ci95"][k]; print(f"   OOD-AUROC vs {o:12} {k:15} {v:.3f}  [{lo:.3f},{hi:.3f}]")
if args.out: json.dump(rep, open(args.out, "w"), indent=1, default=float)
