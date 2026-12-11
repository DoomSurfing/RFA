"""Phase B1 control gates. Lives OUTSIDE src/ src_dev/ scripts_dev/ so the preregistered code hash is untouched.
All controls start from FixedTopKGate(4) (torch.topk tie-break = what training used) and then add k=0 skipping."""
import json, os
import torch
from moe_lora import FixedTopKGate
from rfa_gate import RFAGate

EPSB_MAX = 3.0   # eps_b = EPSB_MAX * (1 - u); u is the calibrated knob (k_bar non-decreasing in u)


class FixedBypass:
    """Fixed top-k + the SAME relative-magnitude bypass as RFA: k=0 when scale*||Delta_ref|| <= eps_b*||Wx||,
    Delta_ref = the fixed top-k committee (weights renormalised). No RFA admission."""
    name = "fixed_bypass"

    def __init__(self, eps_b, k=4):
        self.eps_b, self.k, self.inner = float(eps_b), k, FixedTopKGate(k)
        self._ref = RFAGate(eps=0.0, ref_k=k)            # only used for ||Delta_ref||^2 via analyse()

    def __call__(self, probs, layer, z):
        w, k = self.inner(probs, layer, z)
        if self.eps_b > 0.0:
            bn = getattr(layer, "_base_norm", None)
            assert bn is not None and bn.shape == k.shape, "needs attach_base_norm_hooks(model) and a fresh forward"
            n2 = self._ref.analyse(probs, layer, z)["n2"]
            bypass = layer.scale * n2.sqrt() <= self.eps_b * bn
            w = torch.where(bypass.unsqueeze(-1), torch.zeros_like(w), w)
            k = torch.where(bypass, torch.zeros_like(k), k)
        return w, k


class RandomSkip:
    """Fixed top-k; each (module, token) is skipped (k=0) independently with prob p (uniform) or table[layer.name] (profile)."""
    name = "random_skip"

    def __init__(self, p=0.0, table=None, k=4, seed=0):
        self.p, self.table, self.inner = p, table, FixedTopKGate(k)
        self.g = torch.Generator().manual_seed(seed)

    def __call__(self, probs, layer, z):
        w, k = self.inner(probs, layer, z)
        p = self.p if self.table is None else self.table.get(layer.name, 0.0)
        if p <= 0.0:
            return w, k
        skip = (torch.rand(k.shape, generator=self.g) < p).to(k.device)
        w = torch.where(skip.unsqueeze(-1), torch.zeros_like(w), w)
        k = torch.where(skip, torch.zeros_like(k), k)
        return w, k


class StaticSkip:
    """Fixed top-k, but the adapter is switched off entirely in a fixed set of modules."""
    name = "static_skip"

    def __init__(self, skip_set, k=4):
        self.skip, self.inner = set(skip_set), FixedTopKGate(k)

    def __call__(self, probs, layer, z):
        w, k = self.inner(probs, layer, z)
        if layer.name in self.skip:
            return torch.zeros_like(w), torch.zeros_like(k)
        return w, k


def build_b_gate(name, run, budget):
    """budget = target mean active experts (3 => skip fraction 25% of fixed-4)."""
    frac = max(0.0, 1.0 - budget / 4.0)
    if name == "fixed_bypass":
        e = json.load(open("results_b/b_knobs.json"))[run]["fixed_bypass"][f"{budget:g}"]
        assert e["status"] in ("ok", "step_limited"), e
        return FixedBypass(e["eps_b"])
    if name == "random_skip_uniform":
        return RandomSkip(p=frac)
    tab = json.load(open(f"results_b/module_k0_{run}.json"))
    if name == "random_skip_profile":
        m = sum(tab.values()) / len(tab)
        return RandomSkip(table={k: min(1.0, v * frac / max(m, 1e-9)) for k, v in tab.items()})
    if name == "static_skip":
        M = int(round(frac * len(tab)))
        return StaticSkip([k for k, _ in sorted(tab.items(), key=lambda kv: -kv[1])[:M]])
    raise KeyError(name)
