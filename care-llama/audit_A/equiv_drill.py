import torch.nn.functional as F
from lib import *
from baseline_gates import RandomKGate

torch.set_grad_enabled(False)

# ---- A. synthetic equivalence, no model: FixedTopKGate(4) vs RandomKGate(budget=4.0) ----
torch.manual_seed(0)
cases = {"spread": F.softmax(torch.randn(2, 200, 16) * 2, -1), "peaky": F.softmax(torch.randn(2, 200, 16) * 30, -1),
         "onehot": F.one_hot(torch.randint(0, 16, (2, 200)), 16).float(),
         "ties": F.softmax(torch.randint(0, 3, (2, 200, 16)).float(), -1), "uniform": torch.full((2, 200, 16), 1 / 16)}
print("== A. synthetic")
for name, p in cases.items():
    wf, kf = FixedTopKGate(4)(p, None, None)
    wr, kr = RandomKGate(budget=4.0, seed=0)(p, None, None)
    d = (wf - wr).abs().max(-1).values
    print(f"{name:8} max|dw| {float(d.max()):.4g} | rows differing {int((d > 1e-6).sum())}/{d.numel()} | k_random values {kr.unique().tolist()} "
          f"| rowsum random {float(wr.sum(-1).min()):.4f}..{float(wr.sum(-1).max()):.4f}")

# ---- B. on the model: first call where the gate outputs differ ----
model, st, N = load()
bts = batches(100)
bt = bts[len(bts) // 2]
A = run(model, st, FixedTopKGate(4), [bt], keep=True)
C = run(model, st, RandomKGate(budget=4.0, seed=0), [bt], keep=True)
print("\n== B. model, first differing gate call (fixed4 vs random_two_point 4.0)")
ndiff = 0
first = None
for i, (x, y) in enumerate(zip(A.calls, C.calls)):
    d = (x["w"] - y["w"]).abs().max(-1).values
    bad = (d > 1e-6) & x["m"]
    if bad.any():
        ndiff += 1
        if first is None:
            first = (i, x["name"], bad)
            b, t = [int(v[0]) for v in bad.nonzero(as_tuple=True)]
            show = lambda w: {int(j): round(float(w[j]), 4) for j in (w > 0).nonzero().flatten()}
            print(f"first differing call #{i} {x['name']} | real tokens differing {int(bad.sum())}/{int(x['m'].sum())} | example (b={b}, t={t}, id={int(x['ids'][b, t])}):")
            print("  fixed4 w:", show(x["w"][b, t]), "k", int(x["k"][b, t]))
            print("  random w:", show(y["w"][b, t]), "k", int(y["k"][b, t]))
print("calls with any difference:", ndiff, "/", len(A.calls))
if first is None:
    print("no differing call (gates equivalent on this batch)")
else:
    ks = torch.cat([c["k"][c["m"]] for c in C.calls])
    print("random gate k histogram over real tokens:", torch.bincount(ks, minlength=N + 1).tolist())

# ---- C. solo-vs-batched sensitivity of fixed4 routing ----
print("\n== C. shortest row alone vs inside padded batch (fixed4)")
r = int(bt[1].sum(1).argmin())
ln = int(bt[1][r].sum())
S = run(model, st, FixedTopKGate(4), [(bt[0][r:r + 1, :ln], bt[1][r:r + 1, :ln], bt[2][r:r + 1, :ln])], keep=True)
mis = tot = 0
firstc = None
for i, (x, y) in enumerate(zip(A.calls, S.calls)):
    bad = ((x["w"][r, :ln] > 1e-4) != (y["w"][0, :ln] > 1e-4)).any(-1)
    mis += int(bad.sum())
    tot += ln
    if bad.any() and firstc is None:
        firstc = (i, x["name"], int(bad.nonzero()[0]))
print(f"row len {ln}/{bt[0].shape[1]} | expert-support mismatches {mis}/{tot} | first at {firstc}")
dh = (A.hs[0][r, :ln] - S.hs[0][0]).abs()
print(f"hidden diff: median {float(dh.median()):.3e} p99 {float(dh.flatten().quantile(0.99)):.3e} max {float(dh.max()):.3e} "
      f"at position {int(dh.max(-1).values.argmax())} | per-position max (first 5): {[round(float(v), 2) for v in dh.max(-1).values[:5]]}")
