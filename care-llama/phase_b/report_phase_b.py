import json, os, numpy as np
SEEDS = [42, 43, 44, 45, 46]
load = lambda p: json.load(open(p)) if os.path.exists(p) else None

print("=== 1. B0b BATCHING NOISE FLOOR (avg_ll vs default ll_tokens=12288) ===")
for root_base, base_tag, root_alt, alt_tags in [
    ("results", "fixed4", "results", ["fixed4_ll8192", "fixed4_ll16384"]),
    ("results", "rfa_k8_bypass_B3", "results_b", ["rfa_k8_bypass_B3_ll8192", "rfa_k8_bypass_B3_ll16384"]),
]:
    deltas = []
    for s in SEEDS:
        b = load(f"{root_base}/llama31_moe_fixed4_s{s}/{base_tag}.json")
        if not b: continue
        for at in alt_tags:
            a = load(f"{root_alt}/llama31_moe_fixed4_s{s}/{at}.json")
            if a:
                d = a["avg_ll"] - b["avg_ll"]; deltas.append(abs(d))
                print(f"  s{s} {at:28s}: {a['avg_ll']:.2f} vs {b['avg_ll']:.2f} (delta={d:+.3f})")
    if deltas:
        print(f"  -> max |delta| ({base_tag}): {max(deltas):.3f}")

print("\n=== 2. B0c GENERATION SCORING (avg_gen, macro over 8 tasks) ===")
gen_arms = [
    ("results", "fixed4"),
    ("results_b", "fixed_bypass_B3_gen"),
    ("results_b", "rfa_k8_bypass_B3_gen"),
    ("results", "fixed3_gen"),
    ("results_b", "rfa_k8_bypass_B2_gen"),
    ("results", "fixed2_gen"),
]
print(f"{'arm':26s}" + "".join(f"{s:>8d}" for s in SEEDS) + "    mean")
for root, tag in gen_arms:
    vals = []
    for s in SEEDS:
        d = load(f"{root}/llama31_moe_fixed4_s{s}/{tag}.json")
        vals.append(d["avg_gen"] if (d and "avg_gen" in d) else float("nan"))
    ok = [v for v in vals if v == v]
    print(f"{tag:26s}" + "".join(f"{v:8.2f}" for v in vals) + f"  {np.mean(ok) if ok else float('nan'):7.2f}")

print("\n=== 3. STAGE 4: B=2 CAUSAL CONTROLS (avg_ll, macro over 8 tasks) ===")
b2_arms = [
    ("results", "rfa_k8_bypass_B2"),
    ("results_b", "fixed_bypass_B2"),
    ("results_b", "static_skip_B2"),
    ("results", "fixed2"),
]
print(f"{'arm':26s}" + "".join(f"{s:>8d}" for s in SEEDS) + "    mean")
for root, tag in b2_arms:
    vals = []
    for s in SEEDS:
        d = load(f"{root}/llama31_moe_fixed4_s{s}/{tag}.json")
        vals.append(d["avg_ll"] if (d and "avg_ll" in d) else float("nan"))
    ok = [v for v in vals if v == v]
    print(f"{tag:26s}" + "".join(f"{v:8.2f}" for v in vals) + f"  {np.mean(ok) if ok else float('nan'):7.2f}")
