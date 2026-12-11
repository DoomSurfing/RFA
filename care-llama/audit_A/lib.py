import os, json, random, collections
import numpy as np, torch
from common import MODEL_NAME, ASSUMPTIONS, PAPER, load_tok, load_model
from tokpolicy import get_pad_id, get_eos_id
from data import SFTDataset
from moe_lora import MoEState, FixedTopKGate, inject_moe_lora, load_moe_checkpoint, MoELoRALinear
from rfa_gate import attach_base_norm_hooks

assert "llama" in MODEL_NAME.lower(), f"env_llama_gpu.sh not sourced! MODEL_NAME={MODEL_NAME}"
RUN = os.environ.get("RUN", "llama31_moe_fixed4_s42")
tok = load_tok()
PAD_ID = get_pad_id(tok)
EOS_ID = get_eos_id(tok)

def load():
    ck = f"ckpt/{RUN}/final.pt"
    meta = torch.load(ck, map_location="cpu", weights_only=False)["extra"]["config"]
    model = load_model()
    st = MoEState(FixedTopKGate(4))
    inject_moe_lora(
        model, st,
        N=meta["N"], r=meta["r"],
        alpha=meta.get("alpha", ASSUMPTIONS["lora_alpha"]),
        dropout=meta.get("dropout", PAPER["dropout"]),
    )
    load_moe_checkpoint(model, ck)
    attach_base_norm_hooks(model)
    model.eval()
    st.collect_aux = False
    return model, st, meta["N"]

def pack(items, tpb=8192):
    items = sorted(items, key=lambda x: len(x[0]))
    groups, cur = [], []
    for it in items:
        if cur and (len(cur) + 1) * len(it[0]) > tpb:
            groups.append(cur); cur = []
        cur.append(it)
    if cur: groups.append(cur)
    res = []
    for b in groups:
        L = max(len(x[0]) for x in b); n = len(b)
        ids = torch.full((n, L), PAD_ID, dtype=torch.long)
        att = torch.zeros((n, L), dtype=torch.long)
        lab = torch.full((n, L), -100, dtype=torch.long)
        for r, (x, y) in enumerate(b):
            ids[r, :len(x)] = torch.tensor(x)
            att[r, :len(x)] = 1
            lab[r, :len(y)] = torch.tensor(y)
        res.append((ids, att, lab))
    return res

def batches(n=200, tpb=8192):
    ex = random.Random(0).sample(json.load(open("data/val_holdout.json")), n)
    return pack(SFTDataset(None, tok, max_len=1024, examples=ex).items, tpb)

class Rec:
    """Transparent gate wrapper: records k / token mask / ids per call."""
    cur_ids = None
    def __init__(self, inner, keep=False):
        self.inner, self.keep, self.calls, self.name = inner, keep, [], "rec"
    @torch.no_grad()
    def __call__(self, probs, layer, z):
        w, k = self.inner(probs, layer, z)
        self.calls.append(dict(
            name=layer.name, m=layer.state.token_mask.bool().cpu(), k=k.cpu(),
            ids=Rec.cur_ids, w=(w.cpu() if self.keep else None)
        ))
        return w, k

@torch.no_grad()
def run(model, st, gate, bts, keep=False):
    rec = Rec(gate, keep); st.gate = rec; hs = []
    for ids, att, lab in bts:
        Rec.cur_ids = ids; st.reset(); st.token_mask = att.cuda().bool()
        h = model.model(input_ids=ids.cuda(), attention_mask=att.cuda(), use_cache=False).last_hidden_state
        if keep: hs.append(h.float().cpu())
    st.reset(); rec.hs = hs
    return rec

def summarize(calls):
    agg = collections.defaultdict(lambda: [0, 0.0, 0])
    for c in calls:
        li, proj = c["name"].split("."); li = int(li[1:]); m = c["m"]
        p0 = torch.zeros_like(m); p0[:, 0] = True; p0 &= m
        for sc, mm in (("pos0", p0), ("rest", m & ~p0)):
            k = c["k"][mm]; a = agg[(li, proj, sc)]
            a[0] += k.numel(); a[1] += float(k.sum()); a[2] += int((k == 0).sum())
    return agg

def table(agg, label):
    def red(f):
        t = collections.defaultdict(lambda: [0, 0.0, 0])
        for (li, pj, sc), a in agg.items():
            key = f(li, pj, sc)
            if key is None: continue
            for i in range(3): t[key][i] += a[i]
        return {k: (v[1] / max(v[0], 1), v[2] / max(v[0], 1)) for k, v in t.items()}
    fmt = lambda r: "  ".join(f"{k}: k={v[0]:.2f}/k0={100*v[1]:.1f}%" for k, v in sorted(r.items(), key=lambda kv: str(kv[0])))
    out = [f"--- {label}"]
    out.append("ALL    " + fmt(red(lambda l, p, s: "all")))
    out.append("scope  " + fmt(red(lambda l, p, s: s)))
    out.append("proj   " + fmt(red(lambda l, p, s: p if s == "rest" else None)))
    out.append("band   " + fmt(red(lambda l, p, s: f"L{l//8*8:02d}-{l//8*8+7:02d}" if s == "rest" else None)))
    r = red(lambda l, p, s: (l, p) if s == "rest" else None)
    ks = sorted((v[0], k) for k, v in r.items())
    out.append(
        f"per-(layer,proj) k(rest): min {ks[0][0]:.2f}@{ks[0][1]}  max {ks[-1][0]:.2f}@{ks[-1][1]}  "
        f"n<1.5: {sum(x<1.5 for x,_ in ks)}/{len(ks)}  n with k0>50%: {sum(v[1]>0.5 for v in r.values())}"
    )
    return "\n".join(out)

EOS, PAD = EOS_ID, PAD_ID
