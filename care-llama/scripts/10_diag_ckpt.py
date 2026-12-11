import collections, torch
ck = torch.load("ckpt/moe_fixed4_s42/last.pt", map_location="cpu")
st = ck["state"]; print("checkpoint step:", ck["extra"]["step"], "| tensors:", len(st))
bad = [n for n, t in st.items() if not torch.isfinite(t).all()]
print("NON-FINITE tensors:", len(bad), bad[:5])
rows = collections.defaultdict(list)
for n, t in st.items():
    parts = n.split("."); proj, kind = parts[-2], parts[-1]
    li = int(parts[parts.index("layers") + 1])
    rms = t.float().pow(2).mean().sqrt().item()
    extra = t.float().norm(dim=1).mean().item() if kind == "router" else t.float().abs().max().item()
    rows[(proj, kind)].append((li, rms, extra, t.float().abs().max().item()))
print("\nproj      param   mean_rms   max_rms(layer)      max_abs")
for (proj, kind), v in sorted(rows.items()):
    mx = max(v, key=lambda x: x[1])
    print(f"{proj:9} {kind:7} {sum(x[1] for x in v)/len(v):9.4f}  {mx[1]:9.4f} (L{mx[0]:2d})   {max(x[3] for x in v):9.3f}")
print("\nrouter mean row-norm by proj (init ~ 0.6 for d=3584, ~1.4 for d=18944):")
for proj in ("gate_proj", "up_proj", "down_proj"):
    v = rows[(proj, "router")]; print(f"  {proj}: mean {sum(x[2] for x in v)/len(v):.2f}  max {max(x[2] for x in v):.2f} (L{max(v, key=lambda x: x[2])[0]})")