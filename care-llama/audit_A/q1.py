import csv, glob, re, numpy as np
L = lambda p: list(csv.DictReader(open(p)))
F = lambda r, c: float(r[c])
for pat, lab in [("results/flip_rate_llama31_moe_fixed4_s4?.csv", "kappa=0"),
                 ("results/flip_rate_llama31_moe_fixed4_s4?_kappa0.25.csv", "kappa=0.25 (k0 tokens count as 0 in k_bar)")]:
    print("=====", lab)
    for path in sorted(glob.glob(pat)):
        s = re.search(r"_s(\d+)", path).group(1); rows = L(path)
        nf = next(r for r in rows if r["arm"] == "ref_repeat")
        print(f"-- seed {s}: noise floor seq_flip {nf['seq_flip']}")
        for ref in ("rfa_k4", "rfa_k8"):
            pts = sorted((F(r, "kbar"), F(r, "harm"), F(r, "net_acc")) for r in rows if r["arm"] == ref)
            xs = [q[0] for q in pts]
            for fx in ("fixed2", "fixed3"):
                fr = next(r for r in rows if r["arm"] == fx); x = F(fr, "kbar")
                if not xs[0] <= x <= xs[-1]:
                    print(f"   {ref} vs {fx}: k_bar {x:.2f} outside swept range {xs[0]:.2f}-{xs[-1]:.2f}"); continue
                h = np.interp(x, xs, [q[1] for q in pts]); n = np.interp(x, xs, [-q[2] for q in pts])
                nfx = -F(fr, "net_acc")
                print(f"   {ref} vs {fx} (k_bar {x:.2f}): harm {h:.3f} vs {F(fr,'harm'):.3f} | net-harm {n:+.3f} vs {nfx:+.3f} -> {'PASS' if n < nfx else 'FAIL'}")
