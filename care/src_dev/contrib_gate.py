"""Contribution-aware admission (test-time, drop-in for MoELoRALinear). Differences from CAREGate:
 (1) experts are RANKED/ADMITTED by output contribution c_i = p_i * ||e_i(h)||  (not router mass alone);
     ||e_i||^2 = z_i^T G_ii z_i from the Gram diagonal, the LoRA scale cancels after normalisation.
 (2) the disagreement D is measured on a PROBE set of size >= `probe` (default 2), so it is no longer identically 0
     when the nucleus has a single expert (CARE's blind spot).
 Output weights stay Eq.1: router probs renormalised over the admitted set."""
import torch
from gates import CAREGate

class ContribGate:
    name = "contrib"
    def __init__(self, tau, k_min=1, k_max=8, gamma=2, delta=0.55, probe=2, eps=1e-8, use_probe=True):
        assert 0.0 < tau <= 1.0 and 1 <= k_min <= k_max and 0.0 <= delta < 1.0 and probe >= 2
        self.tau, self.k_min, self.k_max, self.gamma, self.delta = tau, k_min, k_max, gamma, delta
        self.probe, self.eps, self.use_probe = probe, eps, use_probe
        self._care = CAREGate(tau, k_min, k_max, gamma, delta, eps)      # reused for Gram + exact disagreement

    def expert_norms(self, layer, z):
        G = CAREGate.gram(layer)                                         # [N,N,r,r]
        N = G.shape[0]; ar = torch.arange(N, device=G.device)
        Gii = G[ar, ar]                                                  # [N,r,r]
        n2 = torch.einsum("...nr,nrs,...ns->...n", z.float(), Gii, z.float())
        return n2.clamp_min(0).sqrt()

    @staticmethod
    def _topset(order, size, N):
        rank = torch.arange(N, device=order.device)
        return torch.zeros(order.shape, dtype=torch.bool, device=order.device).scatter(-1, order, rank < size.unsqueeze(-1))

    def __call__(self, probs, layer, z):
        N = probs.shape[-1]
        c = probs * self.expert_norms(layer, z)
        c = c / c.sum(-1, keepdim=True).clamp_min(1e-30)
        sc, order = c.sort(-1, descending=True)
        k_c = ((sc.cumsum(-1) < self.tau).sum(-1) + 1).clamp(max=N)
        if self.gamma > 0:
            m = torch.clamp(k_c, min=self.probe) if self.use_probe else k_c
            probe_set = self._topset(order, m, N)
            wt = probs * probe_set; wt = wt / wt.sum(-1, keepdim=True)
            D = self._care.disagreement(layer, z, wt)
            rho = ((D - self.delta) / (1.0 - self.delta)).clamp(min=0.0)
            k = (k_c + torch.ceil(self.gamma * rho).long()).clamp(self.k_min, self.k_max)
        else:
            k = k_c.clamp(self.k_min, self.k_max)
        w = probs * self._topset(order, k, N)
        return w / w.sum(-1, keepdim=True), k

def make_gate_v2(name, **kw):
    """Superset of gates.make_gate (kept separate so the running queue's gates.py is never touched)."""
    from gates import make_gate
    if name == "contrib":
        return ContribGate(**kw)
    return make_gate(name, **kw)
