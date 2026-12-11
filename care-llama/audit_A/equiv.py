from lib import *
from baseline_gates import RandomKGate
model, st, N = load(); bts = batches(100); bt = bts[len(bts)//2]; m = bt[1].cuda().bool()
A = run(model, st, FixedTopKGate(4), [bt], keep=True)
B = run(model, st, FixedTopKGate(4), [bt], keep=True)
C = run(model, st, RandomKGate(budget=4.0, seed=0), [bt], keep=True)
d = lambda X, Y: max(float((x["w"] - y["w"]).abs().max()) for x, y in zip(X.calls, Y.calls))
print("gate weights  max|fixed4 - fixed4(rerun)|", d(A, B), "| max|fixed4 - random_two_point(4.0)|", d(A, C))
dh = lambda X, Y: float((X.hs[0] - Y.hs[0]).abs()[m.cpu()].max())
print("hidden states max|fixed4 - rerun|", dh(A, B), "| max|fixed4 - random_two_point|", dh(A, C))
r = int(bt[1].sum(1).argmin()); ln = int(bt[1][r].sum())
S = run(model, st, FixedTopKGate(4), [(bt[0][r:r+1,:ln], bt[1][r:r+1,:ln], bt[2][r:r+1,:ln])], keep=True)
print(f"hidden states solo-vs-batched row (len {ln}): max abs diff {float((A.hs[0][r,:ln]-S.hs[0][0]).abs().max()):.3e} (scale {float(A.hs[0][r,:ln].abs().max()):.1f})")
