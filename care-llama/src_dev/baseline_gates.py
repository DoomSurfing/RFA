"""Matched-budget baselines. All return (weights [...,N] summing to 1 over the admitted set (all-zero if k=0), k [...])."""
import torch

def _finish(probs, order, k):
    N = probs.shape[-1]
    rank = torch.arange(N, device=probs.device)
    keep = torch.zeros_like(probs, dtype=torch.bool).scatter(-1, order, rank < k.unsqueeze(-1))
    w = probs * keep
    return w / w.sum(-1, keepdim=True).clamp_min(1e-30), k

class RandomKGate:
    """k ~ target distribution, independent per token. Give `k_hist` (counts/probs over k=0..N, e.g. the k-histogram of RFA at the
    calibrated budget -> same budget AND same k distribution) or `budget` (two-point mix of floor/ceil -> same mean only).
    which='topk': random COUNT, set = top-k by router prob.  which='random': random COUNT and random SET."""
    name = "random_k"
    def __init__(self, k_hist=None, budget=None, which="topk", seed=0):
        assert (k_hist is None) != (budget is None) and which in ("topk", "random")
        self.k_hist = None if k_hist is None else torch.as_tensor(k_hist, dtype=torch.float)
        self.budget, self.which = budget, which
        self.g = torch.Generator().manual_seed(seed)

    def _dist(self, N):
        if self.k_hist is not None:
            h = torch.zeros(N + 1); n = min(N + 1, len(self.k_hist)); h[:n] = self.k_hist[:n]
            return h / h.sum()
        lo = int(self.budget); fr = self.budget - lo
        h = torch.zeros(N + 1); h[lo] += 1 - fr; h[min(lo + 1, N)] += fr
        return h

    def __call__(self, probs, layer, z):
        N = probs.shape[-1]; shp = probs.shape[:-1]; n = int(torch.tensor(shp).prod())
        k = torch.multinomial(self._dist(N), n, replacement=True, generator=self.g).reshape(shp).to(probs.device)
        if self.which == "topk":
            order = probs.argsort(-1, descending=True)
        else:
            order = torch.rand(*shp, N, generator=self.g).argsort(-1).to(probs.device)
        return _finish(probs, order, k)

class EntropyGate:
    """Confidence-driven count: k = clip(ceil(theta * k_max * s), k_min, k_max), s = normalised entropy ('entropy') or
    1 - (p1 - p2) ('margin'). Monotone non-decreasing in theta. Set = top-k by router prob."""
    name = "entropy"
    def __init__(self, theta, mode="entropy", k_min=1, k_max=8):
        assert theta > 0 and mode in ("entropy", "margin") and 1 <= k_min <= k_max
        self.theta, self.mode, self.k_min, self.k_max = theta, mode, k_min, k_max

    def __call__(self, probs, layer, z):
        N = probs.shape[-1]
        if self.mode == "entropy":
            s = -(probs.clamp_min(1e-12).log() * probs).sum(-1) / torch.log(torch.tensor(float(N)))
        else:
            t2 = probs.topk(2, -1).values; s = 1.0 - (t2[..., 0] - t2[..., 1])
        k = torch.ceil(self.theta * self.k_max * s.clamp(0, 1)).long().clamp(self.k_min, self.k_max)
        return _finish(probs, probs.argsort(-1, descending=True), k)
