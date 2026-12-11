import torch.nn.functional as F
from lib import *
from gate_registry import gate_from_knobs

torch.set_grad_enabled(False)
KN = "results/calibrated_knobs.json"
model, st, N = load()
bts = batches(200)
mods = {m.name: m for m in model.modules() if isinstance(m, MoELoRALinear)}

gb = gate_from_knobs(KN, RUN, "rfa_k8_bypass", 3, seed=0)
print(f"[bypass B=3] eps={gb.eps:.4f} eps_b={gb.eps_b:.4f} (0.25*eps={0.25 * gb.eps:.4f}) ref_k={gb.ref_k}")
cap = {}
names = ("L5.gate_proj", "L20.down_proj", "L31.up_proj")
hh = [mods[n].register_forward_pre_hook(lambda mod, inp, n=n: cap.__setitem__(n, inp[0].detach())) for n in names]
bt = bts[len(bts) // 2]
rec = run(model, st, gb, [bt], keep=True)
for h in hh:
    h.remove()
m = bt[1].cuda().bool()
p0m = torch.zeros_like(m)
p0m[:, 0] = True
q = lambda t: np.percentile(t.float().cpu().numpy(), [10, 50, 90]).round(4)
for n in names:
    L = mods[n]
    x = cap[n]
    bn = L.base(x).float().norm(dim=-1)
    print(f"  {n}: hook ||Wx|| rel err {float(((L._base_norm - bn).abs() / bn.clamp_min(1e-9))[m].max()):.2e}")
    probs = F.softmax(F.linear(x, L.router.to(x.dtype)).float(), -1)
    z = torch.einsum("...d,nrd->...nr", x, L.A.to(x.dtype))
    R = L.scale * gb.analyse(probs, L, z)["n2"].sqrt() / bn.clamp_min(1e-9)
    _, kk = gb(probs, L, z)
    print(f"     ratio scale*||D_ref||/||Wx|| p10/50/90 rest {q(R[m & ~p0m])} pos0 {q(R[p0m & m])} | k0 == (ratio<=eps_b): "
          f"{bool(((kk == 0) == (R <= gb.eps_b))[m].all())} | k0 rest {float((kk == 0)[m & ~p0m].float().mean()):.3f} pos0 {float((kk == 0)[p0m & m].float().mean()):.3f}")

bad_sum = bad_supp = tot = 0
for c in rec.calls:
    w, k_, mm = c["w"], c["k"], c["m"]
    s_ = w.sum(-1)
    bad_sum += int((((s_ - 1).abs() > 1e-4) & (k_ > 0) & mm).sum() + ((s_ != 0) & (k_ == 0) & mm).sum())
    bad_supp += int((((w > 0).sum(-1) != k_) & (k_ > 0) & mm).sum())
    tot += int(mm.sum())
print(f"  weights: rows violating (sum==1 if k>0, ==0 if k==0): {bad_sum}/{tot} | support != k (zero-prob experts): {bad_supp}/{tot}")

# padding invariance
r = int(bt[1].sum(1).argmin())
ln = int(bt[1][r].sum())
solo = (bt[0][r:r + 1, :ln], bt[1][r:r + 1, :ln], bt[2][r:r + 1, :ln])
for nm, g in [("rfa_k8_bypass_B3", gb), ("care_B3", gate_from_knobs(KN, RUN, "care", 3, seed=0)), ("rfa_k8_B3", gate_from_knobs(KN, RUN, "rfa_k8", 3, seed=0))]:
    a = run(model, st, g, [bt])
    b = run(model, st, g, [solo])
    mism = tt = 0
    for ca, cb in zip(a.calls, b.calls):
        mism += int((ca["k"][r, :ln] != cb["k"][0, :ln]).sum())
        tt += ln
    print(f"  padding invariance {nm}: row len {ln}/{bt[0].shape[1]} k mismatches solo-vs-batch {mism}/{tt}")

# which tokens get k=0 (all batches) per projection
full = run(model, st, gb, bts)
V = model.config.vocab_size
for proj in ("gate_proj", "up_proj", "down_proj"):
    tot_t, k0_t = torch.zeros(V), torch.zeros(V)
    for c in full.calls:
        if not c["name"].endswith(proj):
            continue
        ids = c["ids"][c["m"]]
        k0 = c["k"][c["m"]] == 0
        tot_t += torch.bincount(ids, minlength=V).float()
        k0_t += torch.bincount(ids[k0], minlength=V).float()
    top = k0_t.argsort(descending=True)[:10]
    print(f"  top k=0 tokens ({proj}): ", [(tok.convert_ids_to_tokens(int(i)), int(k0_t[i]), round(float(k0_t[i] / tot_t[i]), 2)) for i in top],
          "| share of all k0:", round(float(k0_t[top].sum() / k0_t.sum()), 3))
# per-layer k0 for gate_proj (starvation profile)
agg = summarize(full.calls)
prof = {}
for (li, pj, sc), a in agg.items():
    if sc == "rest":
        prof.setdefault(pj, {})[li] = round(100 * a[2] / max(a[0], 1))
for pj in ("gate_proj", "up_proj", "down_proj"):
    print(f"  k0% by layer {pj}:", [prof[pj][i] for i in sorted(prof[pj])])
