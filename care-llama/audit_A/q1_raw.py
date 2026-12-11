import csv, json, os

SEEDS = [42, 43, 44, 45, 46]
R = lambda s: f"results/llama31_moe_fixed4_s{s}/"
ARMS = ["fixed2", "fixed3", "fixed4", "fixed6", "random_matched_rfa_k8_B2", "random_matched_rfa_k8_B3",
        "rfa_k8_bypass_B2", "rfa_k8_bypass_B3", "rfa_k8_bypass_B4", "rfa_k8_B2", "rfa_k8_B3", "rfa_k4_B2", "rfa_k4_B3",
        "entropy_B2", "entropy_B3", "care_B2", "care_B3", "nucleus_B2", "nucleus_B3", "contrib_B2", "contrib_B3"]

print("== per-seed TEST avg_ll (macro, 8 tasks)")
print(f"{'arm':28}" + "".join(f"{s:>8}" for s in SEEDS))
tab = {}
for a in ARMS:
    row = []
    for s in SEEDS:
        p = R(s) + a + ".json"
        row.append(json.load(open(p))["avg_ll"] if os.path.exists(p) else float("nan"))
    tab[a] = row
    print(f"{a:28}" + "".join(f"{v:8.2f}" for v in row))
print("\nbypass - fixed(same B) per seed:")
for B, f in ((2, "fixed2"), (3, "fixed3")):
    print(f"  bypass_B{B} - {f}: " + " ".join(f"{x - y:+.2f}" for x, y in zip(tab[f'rfa_k8_bypass_B{B}'], tab[f])))
print("  bypass_B3 - fixed4:      " + " ".join(f"{x - y:+.2f}" for x, y in zip(tab["rfa_k8_bypass_B3"], tab["fixed4"])))

print("\n== HOLDOUT flip rows (reference = fixed top-4)")
for s in SEEDS:
    for lab, path in (("kappa=0", f"results/flip_rate_llama31_moe_fixed4_s{s}.csv"),
                      ("kappa=0.25", f"results/flip_rate_llama31_moe_fixed4_s{s}_kappa0.25.csv")):
        if not os.path.exists(path):
            continue
        rows = list(csv.DictReader(open(path)))
        print(f"\n-- seed {s} {lab}")
        print(f"{'arm':10}{'param':>7}{'kbar':>7}{'k0%':>6}{'tokflip':>9}{'seqflip':>9}{'harm':>8}{'help':>8}{'net_acc':>9}{'kl':>10}")
        for r in rows:
            keep = r["arm"] in ("ref_repeat", "fixed1", "fixed2", "fixed3", "fixed6") or \
                (r["arm"] in ("rfa_k4", "rfa_k8") and r["param"] in ("0.2", "0.3", "0.5", "0.75", "1", "1.5"))
            if keep:
                print(f"{r['arm']:10}{r['param']:>7}{float(r['kbar']):7.2f}{100 * float(r['frac_k0']):6.1f}{float(r['tok_flip']):9.3f}"
                      f"{float(r['seq_flip']):9.3f}{float(r['harm']):8.3f}{float(r['help']):8.3f}{float(r['net_acc']):+9.3f}{float(r['kl']):10.5f}")
