"""Residual-Faithful Admission (RFA), test-time drop-in gate for MoELoRALinear.
For each token the layer's update is Delta = sum_i w_i e_i with e_i = B_i A_i x (LoRA scale alpha/r applied outside, cancels in ratios).
  Delta_ref = reference committee: top-K_ref experts by router prob, weights renormalised (K_ref = 8 'kmax' or 4 'ktrain').
  Experts are ADMITTED in descending contribution c_i = p_i ||e_i|| (restricted to the reference set); S_k = first k of that order,
  Delta_k = sum_{i in S_k} (p_i / P_k) e_i  (Eq.1 renormalisation over the admitted set, exactly what the layer will compute).
  k(h) = min{k : ||Delta_ref - Delta_k|| <= eps ||Delta_ref||}, clipped to [k_min, k_max].
All norms are exact quadratic forms in M_nm = e_n . e_m = z_n^T (B_n^T B_m) z_m (Gram trick: no expert output is materialised):
  ||Delta_ref - Delta_k||^2 = u_k^T M u_k with u_k = a - b_k   (PSD form: no cancellation error).
Bypass (k=0): scale * ||Delta_ref|| <= eps_bypass * ||W x||, where ||W x|| is the frozen base-layer output norm (captured by
attach_base_norm_hooks, so src/moe_lora.py needs no change). eps_bypass is given directly or as kappa * eps.
Monotonicity: the set {k : residual_k <= eps ||Delta_ref||} only grows with eps, so its minimum (hence k_bar) is non-increasing in eps."""
import torch
from gates import CAREGate

def attach_base_norm_hooks(model):
    """Store ||W x|| (L2 over d_out, fp32) on every MoELoRALinear as `_base_norm` [...]. Returns handles (call .remove())."""
    from moe_lora import MoELoRALinear
    handles = []
    for m in model.modules():
        if isinstance(m, MoELoRALinear):
            def hook(mod, inp, out, layer=m):
                layer._base_norm = out.detach().float().norm(dim=-1)
            handles.append(m.base.register_forward_hook(hook))
    return handles

class RFAGate:
    name = "rfa"
    def __init__(self, eps, ref_k=8, k_min=1, k_max=8, bypass_kappa=0.0, eps_bypass=None):
        assert 0.0 <= eps <= 4.0 and ref_k >= 1 and 1 <= k_min <= k_max
        self.eps, self.ref_k, self.k_min, self.k_max = eps, ref_k, k_min, k_max
        self.eps_b = float(eps_bypass) if eps_bypass is not None else float(bypass_kappa) * eps
        assert self.eps_b >= 0.0

    @staticmethod
    def pair_matrix(layer, z):
        """M[..., n, m] = e_n . e_m (no LoRA scale), exact via Gram matrices. z: [..., N, r] = A_i x."""
        G = CAREGate.gram(layer)                                   # [N,N,r,r]
        z = z.float()
        Gz = torch.einsum("nmrs,...ms->...nmr", G, z)
        return torch.einsum("...nr,...nmr->...nm", z, Gz)

    def analyse(self, probs, layer, z):
        N = probs.shape[-1]; K = min(self.ref_k, N)
        M = self.pair_matrix(layer, z)
        nrm = torch.diagonal(M, dim1=-2, dim2=-1).clamp_min(0).sqrt()
        ref = torch.zeros_like(probs, dtype=torch.bool).scatter(-1, probs.topk(K, -1).indices, True)
        c = torch.where(ref, probs * nrm, torch.full_like(probs, -1.0))
        order = c.argsort(-1, descending=True)                     # reference members first, by contribution
        idx = order[..., :K]
        ps = probs.gather(-1, idx)
        Mr = M.gather(-2, idx.unsqueeze(-1).expand(*idx.shape, N))
        Ms = Mr.gather(-1, idx.unsqueeze(-2).expand(*idx.shape[:-1], K, K))     # [..., K, K] in admission order
        a = ps / ps.sum(-1, keepdim=True)
        tri = torch.tril(torch.ones(K, K, device=probs.device, dtype=ps.dtype))
        pk = ps.unsqueeze(-2) * tri                                # row k: first k+1 experts
        b = pk / pk.sum(-1, keepdim=True)
        u = a.unsqueeze(-2) - b
        r2 = torch.einsum("...ki,...ij,...kj->...k", u, Ms, u).clamp_min(0)
        n2 = torch.einsum("...i,...ij,...j->...", a, Ms, a).clamp_min(0)
        return dict(order=order, r2=r2, n2=n2, K=K)

    def __call__(self, probs, layer, z):
        N = probs.shape[-1]
        an = self.analyse(probs, layer, z)
        K = an["K"]
        ok = an["r2"] <= (self.eps ** 2) * an["n2"].unsqueeze(-1)
        ok[..., K - 1] = True                                      # full reference always satisfies (kills float noise at eps~0)
        k = (ok.float().argmax(-1) + 1).clamp(self.k_min, self.k_max)
        if self.eps_b > 0.0:
            bn = getattr(layer, "_base_norm", None)
            assert bn is not None and bn.shape == k.shape, "bypass needs attach_base_norm_hooks(model) and a fresh forward"
            bypass = layer.scale * an["n2"].sqrt() <= self.eps_b * bn
            k = torch.where(bypass, torch.zeros_like(k), k)
        rank = torch.arange(N, device=probs.device)
        keep = torch.zeros_like(probs, dtype=torch.bool).scatter(-1, an["order"], rank < k.unsqueeze(-1))
        w = probs * keep
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-30)           # k=0 -> all-zero weights -> delta = 0
        return w, k
