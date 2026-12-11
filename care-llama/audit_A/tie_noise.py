from lib import *
from flip_analysis import flip_sweep, format_table
from baseline_gates import RandomKGate

torch.set_grad_enabled(False)


class StableTopK:
    """Top-k with an explicit tie-break: ties prefer the LOWER index (high=False) or the HIGHER index (high=True)."""
    name = "stable_topk"

    def __init__(s, k, high=False):
        s.k, s.high = k, high

    def __call__(s, probs, layer, z):
        n = probs.shape[-1]
        p = probs.flip(-1) if s.high else probs
        order = torch.sort(p, dim=-1, descending=True, stable=True).indices
        if s.high:
            order = n - 1 - order
        rank = torch.arange(n, device=probs.device)
        keep = torch.zeros_like(probs, dtype=torch.bool).scatter(-1, order, (rank < s.k).expand_as(probs))
        w = probs * keep
        w = w / w.sum(-1, keepdim=True)
        return w, torch.full(probs.shape[:-1], s.k, dtype=torch.long, device=probs.device)


class TieProbe:
    """Counts consequential exact ties (equal, non-negligible probabilities) at the k=2/3/4 selection boundaries."""
    name = "tieprobe"

    def __init__(s):
        s.inner = FixedTopKGate(4)
        s.cnt = collections.defaultdict(lambda: [0, 0, 0, 0])

    def __call__(s, probs, layer, z):
        sp = probs.sort(-1, descending=True).values
        m = layer.state.token_mask.bool()
        c = s.cnt[layer.name.split(".")[1]]
        c[0] += int(m.sum())
        for j, b in enumerate((2, 3, 4)):
            c[1 + j] += int(((sp[..., b - 1] == sp[..., b]) & (sp[..., b] > 1e-6) & m).sum())
        return s.inner(probs, layer, z)


model, st, N = load()
bts = batches(2000)

print("== 1. frequency of exact ties at the selection boundary (fixed top-k, 2000 holdout examples)")
tp = TieProbe()
run(model, st, tp, bts)
for pj, c in tp.cnt.items():
    print(f"  {pj:10} tokens {c[0]} | tie at k=2 boundary {100 * c[1] / c[0]:.2f}% | k=3 {100 * c[2] / c[0]:.2f}% | k=4 {100 * c[3] / c[0]:.2f}%")

print("\n== 2. tie-break sensitivity on the holdout (reference = torch.topk gate; any flip is pure tie-break)")
for k in (4, 3, 2):
    arms = [(f"stable_low{k}", "", StableTopK(k)), (f"stable_high{k}", "", StableTopK(k, high=True)),
            (f"random_pt{k}", "", RandomKGate(budget=float(k), seed=0))]
    print(f"\n-- k={k}")
    print(format_table(flip_sweep(model, st, bts, FixedTopKGate(k), arms, N, eos_id=EOS, device="cuda")))

print("\n== 3. shortest row: alone vs alone+extra right pad vs 4 identical copies (fixed4 expert-support mismatches, w>1e-4)")
bt = batches(100)[-3]
r = int(bt[1].sum(1).argmin())
ln = int(bt[1][r].sum())
row = [t[r:r + 1, :ln] for t in bt]
padn = 64
padded = (torch.cat([row[0], torch.full((1, padn), PAD)], 1), torch.cat([row[1], torch.zeros(1, padn, dtype=torch.long)], 1),
          torch.cat([row[2], torch.full((1, padn), -100)], 1))
copies = tuple(t.repeat(4, 1) for t in row)
base = run(model, st, FixedTopKGate(4), [tuple(row)], keep=True)
for nm, b in (("alone+64 pad", padded), ("4 identical copies", copies)):
    o = run(model, st, FixedTopKGate(4), [b], keep=True)
    mis = tot = 0
    for x, y in zip(base.calls, o.calls):
        bad = ((x["w"][0, :ln] > 1e-4) != (y["w"][0, :ln] > 1e-4)).any(-1)
        mis += int(bad.sum())
        tot += ln
    print(f"  {nm}: expert-support mismatches vs alone {mis}/{tot} ({100 * mis / tot:.2f}%)")
