from lib import *
from gate_registry import gate_from_knobs
from gates import CAREGate
from uq_metrics import auroc

KN = "results/calibrated_knobs.json"; model, st, N = load()
class SeqRec:
    name = "seq"
    def __init__(s, inner): s.inner, s.d = inner, CAREGate(0.9); s.pm = None; s.z()
    def z(s): s.k0 = s.k = s.D = s.n = 0
    @torch.no_grad()
    def __call__(s, probs, layer, z):
        w, k = s.inner(probs, layer, z); mf = s.pm.float(); D = s.d.disagreement(layer, z, w.float())
        s.k0 = s.k0 + ((k == 0).float()*mf).sum(1); s.k = s.k + (k.float()*mf).sum(1); s.D = s.D + (D*mf).sum(1); s.n = s.n + mf.sum(1)
        return w, k

def seqstats(gate, items, drop0):
    out = []
    for ids, att, lab in pack(items, 8192):
        pl = torch.tensor([int(next(i for i in range(len(l)) if l[i] != -100)) for l in lab])
        pm = (torch.arange(ids.shape[1])[None] < pl[:, None]) & att.bool()
        if drop0: pm[:, 0] = False
        g = SeqRec(gate); g.pm = pm.cuda(); st.gate = g; st.reset(); st.token_mask = att.cuda().bool()
        with torch.no_grad(): model.model(input_ids=ids.cuda(), attention_mask=att.cuda(), use_cache=False)
        n = g.n.clamp_min(1)
        out += list(zip((g.k0/n).cpu().tolist(), (g.k/n).cpu().tolist(), (g.D/n).cpu().tolist(), pl.tolist()))
    return np.array(out)

def items(f, n):
    ex = json.load(open(f)); ex = random.Random(0).sample(ex, n) if n < len(ex) else ex
    return SFTDataset(None, tok, max_len=1024, examples=ex).items

ood = items("data/val_ood.json", 1000)
ids_ = {
    "arc_challenge": items("data/test/ARC-Challenge.json", 1172),
    "arc_easy": items("data/test/ARC-Easy.json", 600),
    "openbookqa": items("data/test/openbookqa.json", 500),
    "siqa": items("data/test/social_i_qa.json", 600),
    "boolq": items("data/test/boolq.json", 600),
}
for nm, g in [("rfa_k8_bypass_B3", gate_from_knobs(KN, RUN, "rfa_k8_bypass", 3, seed=0)), ("fixed4", FixedTopKGate(4))]:
    for drop0 in (False, True):
        O = seqstats(g, ood, drop0)
        print(f"\n=== {nm} | exclude pos0={drop0} | OOD mean k0 {O[:,0].mean():.3f} kbar {O[:,1].mean():.3f} D {O[:,2].mean():.4f} len {O[:,3].mean():.0f}")
        for t, it in ids_.items():
            I = seqstats(g, it, drop0)
            lo, hi = max(I[:,3].min(), O[:,3].min()), min(I[:,3].max(), O[:,3].max())
            sI, sO = I[(I[:,3]>=lo)&(I[:,3]<=hi)], O[(O[:,3]>=lo)&(O[:,3]<=hi)]
            f = lambda c, sg=1: auroc(sg*O[:,c], sg*I[:,c])
            print(f"{t:14} ID k0 {I[:,0].mean():.3f} D {I[:,2].mean():.4f} | AUROC(OOD+): D {f(2):.3f} -D {f(2,-1):.3f} k0rate {f(0):.3f} -kbar {f(1,-1):.3f} len {f(3):.3f}"
                  f" | length-overlap-only ({len(sI)}/{len(sO)}): D {auroc(sO[:,2], sI[:,2]):.3f} k0 {auroc(sO[:,0], sI[:,0]):.3f}")
        print("corr(Dbar, k0rate) over OOD seqs:", round(float(np.corrcoef(O[:,2], O[:,0])[0,1]), 3) if O[:,0].std() > 0 else "k0==0 everywhere")
