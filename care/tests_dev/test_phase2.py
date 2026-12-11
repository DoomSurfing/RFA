import math, torch, torch.nn as nn, torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM
from moe_lora import MoEState, MoELoRALinear, FixedTopKGate, inject_moe_lora
from gates import CAREGate
from thermostat import bisect_threshold, make_kbar_fn
from diagnostics import ProbeGate
from contrib_gate import ContribGate
torch.manual_seed(0)

def make_layer(N=8, r=4, d_in=32, d_out=64, bscale=0.3):
    st = MoEState(FixedTopKGate(2))
    L = MoELoRALinear(nn.Linear(d_in, d_out, bias=False), st, N, r, alpha=2 * r, dropout=0.0, name="t")
    with torch.no_grad(): L.B.normal_(0, bscale)
    L.eval(); return st, L
def zof(L, x): return torch.einsum("...d,nrd->...nr", x, L.A)

# ---------------- thermostat: pure bisection ----------------
step = lambda t: (1 + min(7, int(t * 8)), None)                    # staircase 1..8, monotone
r = bisect_threshold(step, 4.0, tol=1e-9); assert r["status"] == "ok" and abs(r["kbar"] - 4) < 1e-9 and r["n_evals"] <= 26
smooth = lambda t: (1 + 7 * t, None)
r = bisect_threshold(smooth, 4.0, tol=0.01); assert r["status"] == "ok" and abs(r["kbar"] - 4) <= 0.01 and abs(r["theta"] - 3 / 7) < 0.01
assert bisect_threshold(smooth, 0.2)["status"] == "unreachable_low" and bisect_threshold(smooth, 9.0)["status"] == "unreachable_high"
r = bisect_threshold(step, 4.5, tol=0.1); assert r["status"] == "step_limited" and abs(r["kbar"] - 4.5) == 0.5   # target between stair levels
bumpy = lambda t: (1 + 7 * t + 0.6 * math.sin(40 * t), None)       # non-monotone: must still return a point within tol
r = bisect_threshold(bumpy, 4.0, tol=0.05); assert abs(r["kbar"] - 4.0) <= 0.05, r
print("T1 bisection: staircase / smooth / unreachable / step-limited / non-monotone: ok")

# ---------------- thermostat on real gates, synthetic routers ----------------
st, L = make_layer(N=16); probs = F.softmax(torch.randn(4, 300, 16) * 2.0, -1); z = zof(L, torch.randn(4, 300, 32))
for gam in (0, 2):
    fn = lambda t: (CAREGate(t, gamma=gam)(probs, L, z)[1].float().mean().item(), None)
    r = bisect_threshold(fn, 4.0, tol=0.02)
    assert abs(r["kbar"] - 4.0) <= 0.02, (gam, r["kbar"], r["status"])
    print(f"T2 CAREGate gamma={gam}: tau*={r['theta']:.4f} k_bar={r['kbar']:.3f} in {r['n_evals']} evals [{r['status']}]")
fnc = lambda t: (ContribGate(t)(probs, L, z)[1].float().mean().item(), None)
r = bisect_threshold(fnc, 4.0, tol=0.02); assert abs(r["kbar"] - 4.0) <= 0.02
print(f"T2b ContribGate: tau_c*={r['theta']:.4f} k_bar={r['kbar']:.3f} [{r['status']}]")

# ---------------- diagnostics ----------------
st, L = make_layer(N=8)
inner = FixedTopKGate(2); pg = ProbeGate(inner, taus=(0.5, 0.85))
st.gate = pg; st.token_mask = torch.ones(1, 3, dtype=torch.bool)
P = torch.tensor([[[1.0, 0, 0, 0, 0, 0, 0, 0], [0.125] * 8, [0.6, 0.3, 0.1, 0, 0, 0, 0, 0]]]); zz = zof(L, torch.randn(1, 3, 32))
w, k = pg(P, L, zz); w2, k2 = inner(P, L, zz)
assert torch.equal(w, w2) and torch.equal(k, k2), "ProbeGate must not change the gate output"
rep = pg.report("all")["t"]
assert rep["n"] == 3 and abs(rep["top1_mean"] - (1 + 0.125 + 0.6) / 3) < 1e-6
ent_expected = (0 + 1.0 + (-(0.6 * math.log(.6) + .3 * math.log(.3) + .1 * math.log(.1))) / math.log(8)) / 3
assert abs(rep["ent_mean"] - ent_expected) < 1e-5, (rep["ent_mean"], ent_expected)
assert abs(rep["knu"][0.5]["frac_k1"] - 2 / 3) < 1e-6          # tok0: k=1, tok2: 0.6>=0.5 -> k=1, tok1 uniform: k=4
assert abs(rep["knu"][0.85]["mean"] - (1 + 7 + 2) / 3) < 1e-6   # uniform needs 7 (7/8=.875>=.85); third needs 2 (.9>=.85)
rep0 = pg.report("no_pos0")["t"]; assert rep0["n"] == 2 and abs(rep0["top1_mean"] - (0.125 + 0.6) / 2) < 1e-6
print("T3 diagnostics: top1 / entropy / k_nu / pos-0 exclusion exact, wrapper is transparent: ok")

# ---------------- contribution gate ----------------
torch.manual_seed(3)
st, L = make_layer(N=8); x = torch.randn(2, 6, 32); z = zof(L, x)
probs = F.softmax(torch.randn(2, 6, 8) * 1.5, -1)
w, k = ContribGate(0.7)(probs, L, z)
assert torch.allclose(w.sum(-1), torch.ones(2, 6), atol=1e-5) and ((w > 0).sum(-1) == k).all() and k.min() >= 1 and k.max() <= 8
# norms match explicit expert outputs
e = torch.einsum("...nr,ndr->...nd", z, L.B); assert torch.allclose(ContribGate(0.7).expert_norms(L, z), e.norm(dim=-1), atol=1e-4)
print("T4a weights sum to 1, |S|==k, k in [1,8], Gram norms == explicit ||e_i||: ok")
# (b) ranking by contribution, not by router prob: expert 1 has lower p but 10x larger output
st, L = make_layer(N=8)
with torch.no_grad(): L.B[1] *= 10
p = torch.tensor([[[0.5, 0.4, 0.04, 0.02, 0.02, 0.01, 0.005, 0.005]]]); z = zof(L, torch.randn(1, 1, 32))
w, k = ContribGate(0.8, gamma=0)(p, L, z); assert k.item() == 1 and w[..., 1].item() == 1.0
wc, kc = CAREGate(0.8, gamma=0)(p, L, z); assert wc[..., 0].item() > 0 and kc.item() == 2     # router-mass nucleus picks {0,1}, expert 0 first
print("T4b contribution ranking overrides router-mass ranking: ok")
# (c) probe fixes CARE's k_nu=1 blind spot: opposite experts 0,1 but nucleus is only expert 0
st, L2 = make_layer(N=8)
with torch.no_grad(): L2.A[1] = L2.A[0]; L2.B[1] = -L2.B[0]
p = torch.tensor([[[0.55, 0.40, 0.02, 0.01, 0.01, 0.005, 0.0025, 0.0025]]]); z = zof(L2, torch.randn(1, 1, 32))
assert CAREGate(0.5, gamma=2, delta=0.55)(p, L2, z)[1].item() == 1                          # CARE: D==0 by construction
w, k = ContribGate(0.4, gamma=2, delta=0.55)(p, L2, z); assert k.item() == 3, k
assert ContribGate(0.4, gamma=2, delta=0.55, use_probe=False)(p, L2, z)[1].item() == 1      # ablation switch recovers old behaviour
print("T4c probe disagreement extends k=1 -> 3 where CARE cannot (and switch-off reverts): ok")
# (d) k_bar monotone in tau (gamma=0)
probs = F.softmax(torch.randn(2, 200, 8) * 2, -1); zz = zof(L, torch.randn(2, 200, 32)); prev = 0
for t in (0.2, 0.4, 0.6, 0.8, 0.95, 1.0):
    kb = ContribGate(t, gamma=0)(probs, L, zz)[1].float().mean().item(); assert kb >= prev - 1e-9; prev = kb
print("T4d k_bar monotone in tau_c: ok")

# ---------------- end-to-end on tiny real Qwen2: thermostat through the model ----------------
torch.manual_seed(1)
m = Qwen2ForCausalLM(Qwen2Config(vocab_size=200, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)).eval()
S = MoEState(FixedTopKGate(2)); N = 8
inject_moe_lora(m, S, N=N, r=2, alpha=4, dropout=0.0)
for mod in m.modules():
    if isinstance(mod, MoELoRALinear): mod.B.data.normal_(0, 0.1); mod.router.data.normal_(0, 1.0)
ids = torch.randint(0, 200, (4, 12)); att = torch.ones(4, 12, dtype=torch.long); att[2:, 8:] = 0     # right padding on 2 rows
for name, fac in [("care", lambda t: CAREGate(t)), ("contrib", lambda t: ContribGate(t))]:
    kfn = make_kbar_fn(m, S, [(ids, att)], fac, N)
    r = bisect_threshold(kfn, 4.0, tol=0.05)
    assert abs(r["kbar"] - 4.0) <= 0.05, (name, r["kbar"], r["status"])
    n_real = int(att.sum()) * 6; assert int(r["extra"].sum()) == n_real, "pad tokens leaked into k statistics"
    assert r["extra"][0] == 0 and r["extra"][9:].sum() == 0 if N == 8 else True
    print(f"T5 tiny-Qwen2 {name}: theta*={r['theta']:.4f} k_bar={r['kbar']:.3f} k-hist={r['extra'].tolist()} [{r['status']}]")
print("\nALL PHASE-2 TESTS PASSED")
