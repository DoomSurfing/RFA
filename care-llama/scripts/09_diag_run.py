import json, sys
path = sys.argv[1] if len(sys.argv) > 1 else "logs/train/moe_fixed4_s42.jsonl"
rows = [json.loads(l) for l in open(path)]
print("logged points:", len(rows), "| last step:", rows[-1]["step"])
W = 25
means = []
print("\nstep    loss    aux    gn(sampled) lr")
for i in range(0, len(rows), W):
    w = rows[i:i + W]
    m = sum(r["loss"] for r in w) / len(w)
    means.append((w[0]["step"], m))
    print(f'{w[0]["step"]:6d}  {m:.4f}  {sum(r["aux"] for r in w)/len(w):.3f}  {max(r["grad_norm"] for r in w):6.2f}  {w[0]["lr"]:.2e}')
best = 1e9
for s, m in means:
    if s < 500: continue
    best = min(best, m)
    if m > 1.5 * best:
        print(f"\nDEGRADATION ONSET (window mean > 1.5x best-so-far {best:.4f}): step ~{s}, loss {m:.4f}")
        break
big = [(r["step"], round(r["grad_norm"], 1)) for r in rows if r["grad_norm"] > 3]
print("\nlogged steps with grad_norm > 3:", big[:40], "... total", len(big))