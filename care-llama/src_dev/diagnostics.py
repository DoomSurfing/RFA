"""Router-health diagnostics: ProbeGate wraps ANY gate, records router statistics, and returns the inner gate's output unchanged.
Reports are computed with and without position 0 (the attention-sink '###' token) because sink activations are massive."""
import math, torch

class ProbeGate:
    def __init__(self, inner, taus=(0.5, 0.7, 0.8, 0.9, 0.95), bins=20):
        self.inner, self.taus, self.bins = inner, tuple(taus), bins
        self.name = "probe(" + getattr(inner, "name", "gate") + ")"
        self.acc = {}                                   # (layer, scope) -> accumulators; scope in {all, no_pos0}

    def _masks(self, layer, probs):
        m = layer.state.token_mask
        m = torch.ones(probs.shape[:-1], dtype=torch.bool, device=probs.device) if m is None else m.bool()
        m0 = m.clone()
        if m0.dim() == 2: m0[:, 0] = False
        return {"all": m, "no_pos0": m0}

    @torch.no_grad()
    def __call__(self, probs, layer, z):
        out = self.inner(probs, layer, z)
        N = probs.shape[-1]
        sp = probs.float().sort(-1, descending=True).values
        cum = sp.cumsum(-1)
        top1 = sp[..., 0]
        ent = -(probs.float().clamp_min(1e-12).log() * probs.float()).sum(-1) / math.log(N)
        for scope, m in self._masks(layer, probs).items():
            if m.sum() == 0: continue
            a = self.acc.setdefault((layer.name, scope), dict(n=0, top1=0.0, ent=0.0,
                                    top1_hist=torch.zeros(self.bins), ent_hist=torch.zeros(self.bins),
                                    knu={t: torch.zeros(N + 1) for t in self.taus}))
            a["n"] += int(m.sum()); a["top1"] += float(top1[m].sum()); a["ent"] += float(ent[m].sum())
            a["top1_hist"] += torch.histc(top1[m], bins=self.bins, min=0, max=1).cpu()
            a["ent_hist"] += torch.histc(ent[m], bins=self.bins, min=0, max=1).cpu()
            for t in self.taus:
                knu = ((cum < t).sum(-1) + 1).clamp(max=N)
                a["knu"][t] += torch.bincount(knu[m], minlength=N + 1).cpu().float()
        return out

    def report(self, scope="all"):
        """Per-layer + pooled summary: mean top-1 mass, mean normalized entropy, k_nu mean/frac(k_nu==1) per tau."""
        rows, pooled = {}, dict(n=0, top1=0.0, ent=0.0, knu={t: None for t in self.taus})
        for (name, sc), a in sorted(self.acc.items()):
            if sc != scope: continue
            rows[name] = self._row(a)
            pooled["n"] += a["n"]; pooled["top1"] += a["top1"]; pooled["ent"] += a["ent"]
            for t in self.taus:
                pooled["knu"][t] = a["knu"][t].clone() if pooled["knu"][t] is None else pooled["knu"][t] + a["knu"][t]
        rows["POOLED"] = self._row(pooled) if pooled["n"] else {}
        return rows

    def _row(self, a):
        r = dict(n=a["n"], top1_mean=a["top1"] / a["n"], ent_mean=a["ent"] / a["n"], knu={})
        for t in self.taus:
            h = a["knu"][t]; tot = h.sum()
            r["knu"][t] = dict(mean=float((h * torch.arange(len(h))).sum() / tot), frac_k1=float(h[1] / tot))
        return r
