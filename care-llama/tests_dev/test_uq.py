import math, numpy as np, torch, torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM
from moe_lora import MoEState, MoELoRALinear, FixedTopKGate, inject_moe_lora
from gates import CAREGate
from rfa_gate import RFAGate
from uq_metrics import ece, auroc, risk_coverage, selective_acc, blend, choice_confidence, bootstrap, uq_report
from uq_probe import UQProbeGate
rng = np.random.default_rng(0)

# ---- ECE ----
e, bins = ece([0.95] * 10, [1] * 10); assert abs(e - 0.05) < 1e-12 and len(bins) == 1                       # all in last bin, acc 1 vs conf .95
e, _ = ece([0.55] * 100, [1] * 55 + [0] * 45); assert abs(e) < 1e-12                                         # perfectly calibrated
e, _ = ece([1.0, 1.0, 0.1, 0.1], [1, 0, 1, 0]); assert abs(e - (0.5 * 0.5 + 0.5 * 0.4)) < 1e-12              # conf 1.0 lands in last bin (closed)
c = rng.random(5000); y = rng.random(5000) < c; e, _ = ece(c, y); assert e < 0.03                            # calibrated by construction
e, _ = ece(c, rng.random(5000) < 0.5); assert e > 0.15                                                       # uninformative confidence is miscalibrated
e12, b12 = ece(c, y, 12); assert len(b12) == 12 and abs(sum(b["n"] for b in b12) - 5000) == 0
print("T1 ECE: hand-computed cases, closed last bin, 12 bins, calibrated vs not: ok")

# ---- AUROC vs brute force, ties ----
for _ in range(5):
    a, b = rng.integers(0, 6, 40).astype(float), rng.integers(0, 6, 60).astype(float)                       # heavy ties
    bf = np.mean([(x > y) + 0.5 * (x == y) for x in a for y in b]); assert abs(auroc(a, b) - bf) < 1e-12
assert auroc([2, 3], [0, 1]) == 1.0 and auroc([0, 1], [2, 3]) == 0.0 and auroc([1, 1], [1, 1]) == 0.5
x = rng.normal(1, 1, 3000); y = rng.normal(0, 1, 3000); assert abs(auroc(x, y) - 0.760) < 0.02              # Phi(1/sqrt2)=0.760
print("T2 AUROC == brute-force pairwise (with ties), degenerate cases, gaussian closed form: ok")

# ---- risk-coverage / misc ----
conf = np.array([.9, .8, .7, .6]); cor = np.array([1, 1, 0, 1])
cov, risk, aurc = risk_coverage(conf, cor); assert np.allclose(risk, [0, 0, 1 / 3, 0.25]) and abs(aurc - (0 + 0 + 1 / 3 + .25) / 4) < 1e-12
assert selective_acc(conf, cor, 0.5) == 1.0 and abs(selective_acc(conf, cor, 1.0) - 0.75) < 1e-12
assert np.allclose(blend([1, 0], [0, 1], 0.5), [0.5, 0.5]) and np.allclose(blend([1, 0], [0, 1], 0.0), [1, 0])
p, m, en = choice_confidence([[0.0, -np.log(3)]]); assert p[0] == 0 and abs(m[0] - 0.75) < 1e-9
assert abs(en[0] - (-(0.75 * math.log(.75) + .25 * math.log(.25)) / math.log(2))) < 1e-9
lo, hi = bootstrap(lambda a, b: auroc(a, b), [x[:500], y[:500]], 200); assert lo < auroc(x[:500], y[:500]) < hi
print("T3 risk-coverage, selective acc, Eq.6 blend, choice confidence, bootstrap CI: ok")

# ---- probe on tiny Qwen2 ----
torch.manual_seed(1); N = 8
m_ = Qwen2ForCausalLM(Qwen2Config(vocab_size=200, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=64)).eval()
S = MoEState(FixedTopKGate(4)); inject_moe_lora(m_, S, N=N, r=2, alpha=4, dropout=0.0)
for mod in m_.modules():
    if isinstance(mod, MoELoRALinear): mod.B.data.normal_(0, 0.2); mod.router.data.normal_(0, 1.0)
ids = torch.randint(0, 200, (4, 12)); att = torch.ones(4, 12, dtype=torch.long); att[2:, 9:] = 0
def run(gate, row_mask=None, excl=False):
    pg = UQProbeGate(gate, exclude_pos0=excl); pg.row_mask = row_mask; S.gate = pg; S.reset(); S.token_mask = att.bool()
    with torch.no_grad(): h = m_.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
    S.reset(); return pg, h
base_h = None
S.gate = FixedTopKGate(4); S.reset(); S.token_mask = att.bool()
with torch.no_grad(): base_h = m_.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
pg, h = run(FixedTopKGate(4)); assert torch.equal(h, base_h), "probe must not change the forward pass"
H, D = pg.rows(); assert ((H >= 0) & (H <= 1)).all() and ((D >= 0) & (D <= 1)).all() and (D > 0).all()
pg1, _ = run(FixedTopKGate(1)); assert (pg1.rows()[1] == 0).all()                                            # single expert -> D = 0
# explicit recomputation for row 2 (padded row, 9 real tokens), all modules
Hs, Ds, cnt = 0.0, 0.0, 0
class Spy:
    name = "spy"
    def __call__(s, probs, layer, z):
        global Hs, Ds, cnt
        w, k = FixedTopKGate(4)(probs, layer, z); r = 2; t = att[r].bool()
        pr = probs[r][t]; Hs += float((-(pr * pr.log()).sum(-1) / math.log(N)).sum())
        Ds += float(CAREGate(0.9).disagreement(layer, z[r][t], w[r][t]).sum()); cnt += int(t.sum()); return w, k
S.gate = Spy(); S.reset(); S.token_mask = att.bool()
with torch.no_grad(): m_.model(input_ids=ids, attention_mask=att, use_cache=False)
assert abs(H[2] - Hs / cnt) < 1e-5 and abs(D[2] - Ds / cnt) < 1e-5 and cnt == 9 * 6
rm = torch.zeros(4, 12, dtype=torch.bool); rm[:, :5] = True; rm &= att.bool()                                # prompt-only mask
pgm, _ = run(FixedTopKGate(4), rm); assert not torch.allclose(pgm.rows()[0], H) and pgm.n[0] == 5 * 6 and pgm.n[2] == 5 * 6
pgx, _ = run(FixedTopKGate(4), None, excl=True); assert pgx.n[0] == 11 * 6 and pgx.n[2] == 8 * 6
pgb, _ = run(RFAGate(0.5, ref_k=8, eps_bypass=0.0)); assert pgb.rows()[0].shape == (4,)                    # works with other gates
Hn, Dn = pg.rows_np0(); assert pg.n0[0] == pg.n[0] - 6 and pg.n0[2] == pg.n[2] - 6 and not torch.allclose(Hn, H)
pgp, _ = run(FixedTopKGate(4), None, excl=True); assert torch.allclose(pgp.rows()[0], Hn, atol=1e-6) and torch.allclose(pgp.rows()[1], Dn, atol=1e-6)   # np0 accumulators == exclude_pos0 mode
print("T4 probe: transparent, H/D in [0,1], D=0 for k=1, matches explicit per-row loop, row_mask / pos0 exclusion: ok")

# ---- end-to-end report on synthetic arrays ----
n = 2000
idd = dict(correct=rng.random(n) < 0.85); idd["msp"] = np.where(idd["correct"], rng.beta(8, 1.5, n), rng.beta(3, 3, n))
idd["ent"] = 1 - idd["msp"]; idd["H"] = rng.beta(2, 5, n); idd["D"] = rng.beta(2, 6, n)
ood = dict(correct=rng.random(n) < 0.5, msp=rng.beta(3, 3, n)); ood["ent"] = 1 - ood["msp"]; ood["H"] = rng.beta(3, 4, n); ood["D"] = rng.beta(4, 4, n)
r = uq_report(idd, ood, n_boot=100)
assert 0 <= r["ece_msp"] <= 1 and r["ood_auroc"]["u(w=0.5)"] > r["ood_auroc"]["u(w=0)"] - 0.2
assert all(r["ood_auroc_ci95"][k][0] <= r["ood_auroc"][k] <= r["ood_auroc_ci95"][k][1] for k in r["ood_auroc"])
assert abs(r["ood_auroc"]["u(w=0)"] - r["ood_auroc"]["router_H"]) < 1e-12 and abs(r["ood_auroc"]["u(w=1)"] - r["ood_auroc"]["disagreement_D"]) < 1e-12
idd["len"] = rng.integers(20, 120, n); ood["len"] = rng.integers(80, 400, n)
r = uq_report(idd, ood, n_boot=50); assert r["ood_auroc"]["prompt_len(confound)"] > 0.9
r = uq_report({k: v for k, v in idd.items() if k != "len"}, ood, n_boot=20); assert "prompt_len(confound)" not in r["ood_auroc"]
print("T5 uq_report: keys, CIs bracket estimates, w=0 == router-H and w=1 == D: ok")
print("\nALL UQ TESTS PASSED")
