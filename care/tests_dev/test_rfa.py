import json, math, os, tempfile, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM
from moe_lora import MoEState, MoELoRALinear, FixedTopKGate, inject_moe_lora
from rfa_gate import RFAGate, attach_base_norm_hooks
from baseline_gates import RandomKGate, EntropyGate
from gate_registry import make_gate_factory, gate_from_knobs
from thermostat import bisect_threshold, make_kbar_fn
from paired_stats import paired_bootstrap
torch.manual_seed(0)

def make_layer(N=8, r=4, d_in=32, d_out=64, bscale=0.3):
    st = MoEState(FixedTopKGate(2))
    L = MoELoRALinear(nn.Linear(d_in, d_out, bias=False), st, N, r, alpha=2 * r, dropout=0.0, name="t")
    with torch.no_grad(): L.B.normal_(0, bscale)
    L.eval(); return st, L
zof = lambda L, x: torch.einsum("...d,nrd->...nr", x, L.A)

# ---- T1: closed-form residuals == explicit output subtraction (both references) ----
st, L = make_layer(N=16, bscale=0.3)
x = torch.randn(3, 9, 32); z = zof(L, x); probs = F.softmax(torch.randn(3, 9, 16) * 1.5, -1)
e = torch.einsum("...nr,ndr->...nd", z, L.B)                                   # explicit expert outputs [..,N,d_out]
for ref in (8, 4):
    g = RFAGate(0.3, ref_k=ref); an = g.analyse(probs, L, z); K = an["K"]
    refm = torch.zeros_like(probs, dtype=torch.bool).scatter(-1, probs.topk(K, -1).indices, True)
    wref = probs * refm; wref = wref / wref.sum(-1, keepdim=True)
    dref = (wref.unsqueeze(-1) * e).sum(-2)
    assert torch.allclose(an["n2"], (dref ** 2).sum(-1), rtol=1e-3, atol=1e-6)
    for kk in range(1, K + 1):
        keep = torch.zeros_like(probs, dtype=torch.bool).scatter(-1, an["order"], (torch.arange(16) < kk).expand_as(probs))
        wk = probs * keep; wk = wk / wk.sum(-1, keepdim=True)
        resid2 = ((dref - (wk.unsqueeze(-1) * e).sum(-2)) ** 2).sum(-1)
        assert (resid2 - an["r2"][..., kk - 1]).abs().max() <= 1e-4 * an["n2"].max() + 1e-8, (ref, kk)
    assert an["r2"][..., K - 1].max() < 1e-5 * an["n2"].max()                  # full reference -> zero residual
    # order really is by contribution among reference members
    c = (probs * e.norm(dim=-1)).masked_fill(~refm, -1.0)
    assert (an["order"][..., :K] == c.argsort(-1, descending=True)[..., :K]).all()
    # chosen k == explicit first-k search
    w, k = RFAGate(0.3, ref_k=ref)(probs, L, z)
    for kk in (1, 2, 3):                                                       # spot-check minimality
        sat = an["r2"][..., kk - 1] <= 0.09 * an["n2"]
        assert not ((k == kk) & ~sat & (kk < K)).any()
    assert torch.allclose(w.sum(-1), torch.ones(3, 9), atol=1e-5) and ((w > 0).sum(-1) == k).all() and (k <= ref).all()
print("T1 closed-form Gram residual == explicit ||Dref - Dk|| (ref=8 and ref=4); order by contribution; |S|==k<=ref: ok")

# ---- T2: k_bar non-increasing in eps ; eps=0 -> full reference ; eps=1 -> mostly 1 ----
probs = F.softmax(torch.randn(4, 200, 16) * 1.5, -1); z = zof(L, torch.randn(4, 200, 32))
for ref in (8, 4):
    prev = 99
    for eps in (0.0, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0):
        kb = RFAGate(eps, ref_k=ref)(probs, L, z)[1].float().mean().item()
        assert kb <= prev + 1e-9, (ref, eps, kb, prev); prev = kb
    assert RFAGate(0.0, ref_k=ref)(probs, L, z)[1].eq(ref).all()
    print(f"T2 ref={ref}: k_bar(eps=0)={ref}, k_bar(eps=1)={prev:.2f}, monotone non-increasing in eps: ok")

# ---- T3: k=0 bypass ----
st, L = make_layer(N=8, bscale=0.3)
probs = F.softmax(torch.randn(1, 5, 8) * 1.5, -1); z = zof(L, torch.randn(1, 5, 32))
g0 = RFAGate(0.2, ref_k=8); n2 = g0.analyse(probs, L, z)["n2"]; dn = L.scale * n2.sqrt()
L._base_norm = dn / 0.05 * 1.01                                                # ||D|| just under 0.05*||Wx||  -> bypass
w, k = RFAGate(0.2, eps_bypass=0.05)(probs, L, z); assert (k == 0).all() and (w == 0).all()
L._base_norm = dn / 0.05 * 0.99                                                # just over -> no bypass
w, k = RFAGate(0.2, eps_bypass=0.05)(probs, L, z); assert (k >= 1).all() and torch.allclose(w.sum(-1), torch.ones(1, 5), atol=1e-5)
L._base_norm = dn / 0.05; L._base_norm[0, :2] *= 0.1                           # per-token: first two tokens not bypassed
w, k = RFAGate(0.2, eps_bypass=0.05)(probs, L, z); assert (k[0, :2] >= 1).all() and (k[0, 2:] == 0).all()
w, k = RFAGate(0.2, eps_bypass=0.0)(probs, L, z); assert (k >= 1).all()        # bypass off by default
try: del L._base_norm; RFAGate(0.2, eps_bypass=0.05)(probs, L, z); raise SystemExit("missing hook not caught")
except AssertionError: pass
st, Ltiny = make_layer(N=8, bscale=1e-4)                                       # near-zero adapter vs real base output: bypass fires
xx = torch.randn(2, 6, 32); Ltiny._base_norm = Ltiny.base(xx).float().norm(dim=-1)
p = F.softmax(torch.randn(2, 6, 8), -1)
_, k = RFAGate(0.5, bypass_kappa=0.1)(p, Ltiny, zof(Ltiny, xx)); assert (k == 0).all()
print("T3 k=0 bypass: threshold exact (+-1%), per-token, off by default, requires hook, tiny adapter bypassed: ok")

# ---- T4: tiny Qwen2: hooks fill _base_norm; bisection reaches B in {2,3,4}; padding excluded ----
torch.manual_seed(1)
m = Qwen2ForCausalLM(Qwen2Config(vocab_size=200, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)).eval()
S = MoEState(FixedTopKGate(2)); N = 8
inject_moe_lora(m, S, N=N, r=2, alpha=4, dropout=0.0)
for mod in m.modules():
    if isinstance(mod, MoELoRALinear): mod.B.data.normal_(0, 0.1); mod.router.data.normal_(0, 1.0)
hs = attach_base_norm_hooks(m); assert len(hs) == 6
ids = torch.randint(0, 200, (6, 12)); att = torch.ones(6, 12, dtype=torch.long); att[3:, 8:] = 0
n_real = int(att.sum()) * 6
for gname in ("rfa_k8", "rfa_k4", "rfa_k8_bypass"):
    spec = make_gate_factory(gname, kappa=0.25)
    kfn = make_kbar_fn(m, S, [(ids, att)], spec.factory, N)
    for B in (2, 3, 4):
        r = bisect_threshold(kfn, B, lo=spec.lo, hi=spec.hi, tol=0.05)
        if gname == "rfa_k4" and B == 4: assert abs(r["kbar"] - 4) <= 0.05
        assert abs(r["kbar"] - B) <= 0.05 or gname == "rfa_k8_bypass" and r["status"] != "unreachable_high", (gname, B, r["kbar"], r["status"])
        assert int(r["extra"].sum()) == n_real
        f0 = float(r["extra"][0] / r["extra"].sum())
        if gname != "rfa_k8_bypass": assert f0 == 0
    print(f"T4 {gname}: B=2,3,4 reached; last: eps*={2 * (1 - r['theta']):.4f} k_bar={r['kbar']:.3f} frac_k0={f0:.3f} [{r['status']}]")
assert hasattr(next(mm for mm in m.modules() if isinstance(mm, MoELoRALinear)), "_base_norm")
print("T4 tiny-Qwen2 hooks + bisection incl. bypass variant, pad tokens excluded: ok")

# ---- T5: baseline gates ----
probs = F.softmax(torch.randn(8, 400, 16) * 1.5, -1); z = None
hist = torch.tensor([0.1, 0.4, 0.3, 0.1, 0.1] + [0.0] * 12)
g = RandomKGate(k_hist=hist, seed=0); w, k = g(probs, None, None)
emp = torch.bincount(k.flatten(), minlength=17).float() / k.numel()
assert (emp - hist).abs().max() < 0.02 and torch.allclose(w.sum(-1)[k > 0], torch.ones(1), atol=1e-5) and (w[k == 0] == 0).all()
assert ((w > 0).sum(-1) == k).all()
w2, k2 = RandomKGate(k_hist=hist, seed=0)(probs, None, None); assert torch.equal(k, k2) and torch.equal(w, w2)   # seeded
assert not torch.equal(k, RandomKGate(k_hist=hist, seed=1)(probs, None, None)[1])
_, kb = RandomKGate(budget=2.6)(probs, None, None); assert abs(kb.float().mean().item() - 2.6) < 0.03 and set(kb.unique().tolist()) == {2, 3}
wr, kr = RandomKGate(k_hist=hist, which="random")(probs, None, None); assert ((wr > 0).sum(-1) == kr).all()
wt, kt = RandomKGate(k_hist=hist, which="topk")(probs, None, None)
mass_top = ((wt > 0).float() * probs).sum(-1)[kt == 2].mean(); mass_rnd = ((wr > 0).float() * probs).sum(-1)[kr == 2].mean()
assert mass_top > mass_rnd * 1.2, (mass_top, mass_rnd)          # random SET admits far less router mass than top-k SET
uni = torch.full((1, 1, 16), 1 / 16); hot = torch.zeros(1, 1, 16); hot[..., 0] = 1.0
for mode in ("entropy", "margin"):
    assert EntropyGate(1.0, mode)(uni, None, None)[1].item() == 8 and EntropyGate(1.0, mode)(hot, None, None)[1].item() == 1
    prev = 0
    for th in (0.1, 0.3, 0.6, 1.0, 2.0, 4.0):
        kb = EntropyGate(th, mode)(probs, None, None)[1].float().mean().item(); assert kb >= prev - 1e-9; prev = kb
    r = bisect_threshold(lambda u: (EntropyGate(u, mode)(probs, None, None)[1].float().mean().item(), None), 3.0, lo=1e-3, hi=4.0, tol=0.02)
    assert abs(r["kbar"] - 3.0) <= 0.02, (mode, r)
print("T5 RandomKGate (hist-matched, two-point, seeded, topk/random sets) and EntropyGate (entropy/margin, monotone, bisectable): ok")

# ---- T6: registry + knobs round-trip ----
for name in ("nucleus", "care", "contrib", "contrib_g0", "entropy", "margin", "rfa_k8", "rfa_k4", "rfa_k8_bypass", "rfa_k4_bypass"):
    s = make_gate_factory(name); g = s.factory(0.5); assert callable(g) and s.lo < s.hi
    assert make_gate_factory(name).factory(s.hi) is not None
kn = dict(meta=dict(bypass_kappa=0.25), runs={"r": {"rfa_k8": {"3": dict(u=0.9, status="ok")}, "random_matched_rfa_k8": {"3": dict(k_hist=hist.tolist(), status="ok")},
          "random_two_point": {"3": dict(status="ok")}}})
p = os.path.join(tempfile.mkdtemp(), "k.json"); json.dump(kn, open(p, "w"))
g = gate_from_knobs(p, "r", "rfa_k8", 3); assert abs(g.eps - 0.2) < 1e-9 and g.ref_k == 8
assert isinstance(gate_from_knobs(p, "r", "random_matched_rfa_k8", 3), RandomKGate) and gate_from_knobs(p, "r", "random_two_point", 3).budget == 3.0
kn["runs"]["r"]["rfa_k8"]["3"]["status"] = "unreachable_low"; json.dump(kn, open(p, "w"))
try: gate_from_knobs(p, "r", "rfa_k8", 3); raise SystemExit("bad calibration status not caught")
except AssertionError: pass
print("T6 registry orientation + calibrated-knob round trip (bad status refused): ok")

# ---- T7: paired bootstrap ----
rng = np.random.default_rng(0)
A = {t: rng.random(500) < 0.9 for t in ("a", "b")}
d, lo, hi = paired_bootstrap(A, {t: v.copy() for t, v in A.items()}, 300); assert d == 0 and lo == 0 == hi
Bv = {t: v & (rng.random(500) > 0.05) for t, v in A.items()}
d, lo, hi = paired_bootstrap(A, Bv, 500); assert d > 0 and lo > 0
print(f"T7 paired bootstrap: identical arms -> 0; degraded arm -> delta {d:.2f} CI [{lo:.2f},{hi:.2f}]: ok")
print("\nALL RFA TESTS PASSED")
