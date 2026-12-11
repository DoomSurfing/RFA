import glob, json, numpy as np, statistics as S
from uq_metrics import auroc
T = ["arc_challenge","arc_easy","openbookqa","social_iqa","winogrande","piqa","boolq","hellaswag"]
SC = {"1-msp": lambda d: 1-np.array(d["msp"]), "H": lambda d: np.array(d["H"]), "D": lambda d: np.array(d["D"]),
      "u.5": lambda d: .5*np.array(d["H"])+.5*np.array(d["D"]), "H_np0": lambda d: np.array(d["H_np0"]),
      "D_np0": lambda d: np.array(d["D_np0"]), "u.5_np0": lambda d: .5*np.array(d["H_np0"])+.5*np.array(d["D_np0"]), "len": lambda d: np.array(d["len"],float)}
for tag in ["fixed4","care_B4","rfa_k8_B3","rfa_k8_bypass_B3"]:
    res = {}
    for s in range(42,47):
        R = f"results/llama31_moe_fixed4_s{s}/uq_{tag}__"
        try: ood = json.load(open(R+"ood_val_ood.json"))
        except Exception: print(tag, s, "MISSING ood"); continue
        for k in ("msp","ent","H","D","H_np0","D_np0","len","correct"):
            v = np.array(ood[k], float); assert np.isfinite(v).all() and len(v) == len(ood["correct"]), (tag, s, k)
        for t in T:
            try: d = json.load(open(R+f"id_{t}.json"))
            except Exception: continue
            for nm, f in SC.items(): res.setdefault((t, nm), []).append(auroc(f(ood), f(d)))
    print(f"\n=== {tag} | OOD n={len(ood['correct'])} | AUROC(OOD vs ID task) mean±std over seeds (n={len(res[('arc_challenge','D')])})")
    for t in ["arc_challenge","arc_easy","openbookqa","boolq"]:
        print(f"{t:14}", "  ".join(f"{nm}:{S.mean(res[(t,nm)]):.3f}±{(S.stdev(res[(t,nm)]) if len(res[(t,nm)])>1 else 0):.3f}" for nm in SC))
    print("ID mean D / H on arc_challenge vs OOD (seed 42):", np.mean(json.load(open(f"results/llama31_moe_fixed4_s42/uq_{tag}__id_arc_challenge.json"))["D"]).round(4), np.mean(json.load(open(f"results/llama31_moe_fixed4_s42/uq_{tag}__ood_val_ood.json"))["D"]).round(4))
