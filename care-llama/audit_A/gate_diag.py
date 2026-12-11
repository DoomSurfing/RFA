from lib import *
import torch.nn.functional as F
from gate_registry import gate_from_knobs
from gates import CAREGate
from contrib_gate import ContribGate
from rfa_gate import RFAGate
from flip_analysis import flip_sweep, format_table

KN = "results/calibrated_knobs.json"
model, st, N = load()
bts = batches(200)
print("example tokens:", tok.convert_ids_to_tokens(bts[0][0][0, :6].tolist()), "| pos0 ids:",
      sorted({int(b[0][r, 0]) for b in bts for r in range(b[0].shape[0])}), "| bos", tok.bos_token_id, "pad", PAD_ID)
mods = {m.name: m for m in model.modules() if isinstance(m, MoELoRALinear)}
print("injection points:", len(mods))

# 1. per-gate k / k0 distributions
keep = {}
for name, B in [("fixed4", None)] + [(g, B) for B in (2, 3) for g in ("nucleus", "care", "contrib", "rfa_k8", "rfa_k4", "rfa_k8_bypass", "entropy")]:
    g = FixedTopKGate(4) if name == "fixed4" else gate_from_knobs(KN, RUN, name, B, seed=0)
    rec = run(model, st, g, bts)
    cfg_str = {k: round(v, 4) for k, v in vars(g).items() if isinstance(v, (int, float))} if name != "fixed4" else ""
    print(table(summarize(rec.calls), f"{name} B={B} {cfg_str}"))
    if (name, B) == ("rfa_k8_bypass", 3): keep["byp"] = rec.calls
    else: del rec

# 2. CARE internals vs nucleus
class CP:
    name = "cp"
    def __init__(s, g): s.g, s.rows = g, []
    @torch.no_grad()
    def __call__(s, probs, layer, z):
        w, k = s.g(probs, layer, z); g = s.g; n = probs.shape[-1]
        sp, idx = probs.sort(-1, descending=True); cum = sp.cumsum(-1)
        knu = ((cum < g.tau).sum(-1) + 1).clamp(max=n); rank = torch.arange(n, device=probs.device)
        adm = torch.zeros_like(probs, dtype=torch.bool).scatter(-1, idx, rank < knu.unsqueeze(-1))
        wt = probs * adm; wt = wt / wt.sum(-1, keepdim=True)
        D = g.disagreement(layer, z, wt); Dn = 1 - (wt ** 2).sum(-1)
        m = layer.state.token_mask.bool(); p0 = (torch.arange(m.shape[1], device=m.device) == 0).expand_as(m)
        s.rows.append(torch.stack([knu[m].float(), k[m].float(), D[m], Dn[m], sp[..., 0][m], p0[m].float()], -1).cpu())
        return w, k

for B in (2, 3, 4):
    for name in ("nucleus", "care"):
        g = gate_from_knobs(KN, RUN, name, B, seed=0); cp = CP(g); run(model, st, cp, bts)
        knu, k, D, Dn, top1, p0 = torch.cat(cp.rows).unbind(-1)
        print(f"\n[{name} B={B}] tau={g.tau:.3f} gamma={g.gamma} delta={g.delta} | router top1 mass p10/p50/p90 {np.percentile(top1,[10,50,90]).round(3)} | k_nu==1 share {float((knu==1).float().mean()):.3f}")
        h = torch.bincount(knu.long(), minlength=N + 1)[1:9].float()
        print("  k_nu hist 1..8", (h / knu.numel()).numpy().round(3), "| k mean", round(float(k.mean()), 3))
        fire = (k > knu).float()
        print("  extension fires overall", round(float(fire.mean()), 3), "| by k_nu", {i: round(float(fire[knu == i].mean()), 3) for i in range(1, 9) if (knu == i).any()})
        for i in range(2, 6):
            sel = knu == i
            if sel.any():
                print(f"  k_nu={i}: mean D {float(D[sel].mean()):.3f} | D_orthogonal-null {float(Dn[sel].mean()):.3f} | share D>=delta {float((D[sel]>=g.delta).float().mean()):.3f}")
        sel = knu >= 2
        if sel.sum() > 10:
            print("  corr(D, D_null) on k_nu>=2:", round(float(np.corrcoef(D[sel].numpy(), Dn[sel].numpy())[0, 1]), 3), "| pos0 fire", round(float(fire[p0 == 1].mean()), 3))

# 3. contrib at B=2
class XP:
    name = "xp"
    def __init__(s, g): s.g, s.rows, s.err = g, [], None
    @torch.no_grad()
    def __call__(s, probs, layer, z):
        w, k = s.g(probs, layer, z); nrm = s.g.expert_norms(layer, z)
        if layer.name == "L10.gate_proj" and s.err is None:
            e = torch.einsum("...nr,ndr->...nd", z.float(), layer.B.float())
            s.err = float((e.norm(dim=-1) - nrm).abs().max() / nrm.max())
        c = probs * nrm; t1p, t1c = probs.argmax(-1), c.argmax(-1)
        g1 = lambda x, i: x.gather(-1, i[..., None])[..., 0]
        m = layer.state.token_mask.bool(); p0 = (torch.arange(m.shape[1], device=m.device) == 0).expand_as(m)
        s.rows.append(torch.stack([(t1p != t1c).float()[m], g1(probs, t1c)[m], (g1(nrm, t1c) / g1(nrm, t1p).clamp_min(1e-12))[m], k.float()[m], p0[m].float()], -1).cpu())
        return w, k

xp = XP(gate_from_knobs(KN, RUN, "contrib", 2, seed=0)); run(model, st, xp, bts)
dis, pc, nr, k, p0 = torch.cat(xp.rows).unbind(-1)
print(f"\n[contrib B=2] Gram-norm vs explicit ||e|| rel err (L10.gate_proj): {xp.err:.2e}")
print(f"  top1-by-contribution != top1-by-router: {float(dis.mean()):.3f} | router prob of contribution-chosen expert p10/p50/p90 {np.percentile(pc,[10,50,90]).round(3)} | share p<0.1: {float((pc<0.1).float().mean()):.3f}")
print(f"  norm ratio ||e_chosen||/||e_top1p|| median {float(nr.median()):.2f} p90 {float(nr.quantile(0.9)):.2f} | k mean {float(k.mean()):.2f} | pos0: disagree {float(dis[p0==1].mean()):.3f} k {float(k[p0==1].mean()):.2f}")

fb = [(i, a, l) for i, a, l in bts]
arms = [
    ("fixed1", "", FixedTopKGate(1)),
    ("fixed2", "", FixedTopKGate(2)),
    ("contrib_k1", "", ContribGate(0.01, gamma=0)),
    ("contrib_B2", "", gate_from_knobs(KN, RUN, "contrib", 2)),
    ("nucleus_B2", "", gate_from_knobs(KN, RUN, "nucleus", 2)),
    ("care_B2", "", gate_from_knobs(KN, RUN, "care", 2)),
]
print(format_table(flip_sweep(model, st, fb, FixedTopKGate(4), arms, N, eos_id=EOS_ID, device="cuda")))

# 4. RFA / bypass internals
gb = gate_from_knobs(KN, RUN, "rfa_k8_bypass", 3, seed=0)
print(f"\n[bypass B=3] eps={gb.eps:.4f} eps_b={gb.eps_b:.4f} (kappa*eps={0.25*gb.eps:.4f}) ref_k={gb.ref_k}")
cap = {}; names = ("L5.gate_proj", "L20.down_proj", "L31.up_proj")
hh = [mods[n].register_forward_pre_hook(lambda mod, inp, n=n: cap.__setitem__(n, inp[0].detach())) for n in names]
bt = bts[len(bts) // 2]; rec = run(model, st, gb, [bt], keep=True)
for h in hh: h.remove()
m = bt[1].cuda().bool(); p0 = torch.zeros_like(m); p0[:, 0] = True
for n in names:
    L = mods[n]; x = cap[n]; bn = L.base(x).float().norm(dim=-1)
    print(f"  {n}: hook ||Wx|| rel err {float(((L._base_norm-bn).abs()/bn.clamp_min(1e-9))[m].max()):.2e}")
    probs = F.softmax(F.linear(x, L.router.to(x.dtype)).float(), -1)
    z = torch.einsum("...d,nrd->...nr", x, L.A.to(x.dtype))
    R = L.scale * gb.analyse(probs, L, z)["n2"].sqrt() / bn.clamp_min(1e-9)
    _, kk = gb(probs, L, z)
    print(f"     ratio scale*||D_ref||/||Wx|| quantiles(10/50/90) rest {np.percentile(R[m&~p0].cpu(),[10,50,90]).round(4)} pos0 {np.percentile(R[p0&m].cpu(),[10,50,90]).round(4)} | k0 == (ratio<=eps_b): {bool(((kk==0)==(R<=gb.eps_b))[m].all())} | k0 rest {float((kk==0)[m&~p0].float().mean()):.3f} pos0 {float((kk==0)[p0&m].float().mean()):.3f}")

bad_sum = bad_supp = tot = 0
for c in rec.calls:
    w, k, mm = c["w"], c["k"], c["m"]; s = w.sum(-1)
    bad_sum += int((((s - 1).abs() > 1e-4) & (k > 0) & mm).sum() + ((s != 0) & (k == 0) & mm).sum())
    bad_supp += int((((w > 0).sum(-1) != k) & (k > 0) & mm).sum())
    tot += int(mm.sum())
print(f"  weights: rows violating (sum==1 if k>0, ==0 if k==0): {bad_sum}/{tot} | support != k (zero-prob experts): {bad_supp}/{tot}")

r = int(bt[1].sum(1).argmin()); ln = int(bt[1][r].sum())
solo = (bt[0][r:r+1, :ln], bt[1][r:r+1, :ln], bt[2][r:r+1, :ln])
for nm, g in [("rfa_k8_bypass_B3", gb), ("care_B3", gate_from_knobs(KN, RUN, "care", 3, seed=0)), ("rfa_k8_B3", gate_from_knobs(KN, RUN, "rfa_k8", 3, seed=0))]:
    a = run(model, st, g, [bt]); b = run(model, st, g, [solo]); mism = tot = 0
    for ca, cb in zip(a.calls, b.calls):
        mism += int((ca["k"][r, :ln] != cb["k"][0, :ln]).sum()); tot += ln
    print(f"  padding invariance {nm}: row len {ln}/{bt[0].shape[1]} k mismatches solo-vs-batch {mism}/{tot}")

V = model.config.vocab_size; tot_t = torch.zeros(V); k0_t = torch.zeros(V)
for c in keep["byp"]:
    if not c["name"].endswith("down_proj"): continue
    ids = c["ids"][c["m"]]; k0 = c["k"][c["m"]] == 0
    tot_t += torch.bincount(ids, minlength=V).float(); k0_t += torch.bincount(ids[k0], minlength=V).float()
top = k0_t.argsort(descending=True)[:12]
print("  top k=0 tokens (down_proj):", [(tok.convert_ids_to_tokens(int(i)), int(k0_t[i]), round(float(k0_t[i] / tot_t[i]), 2)) for i in top], "| share of all k0:", round(float(k0_t[top].sum() / k0_t.sum()), 3))
