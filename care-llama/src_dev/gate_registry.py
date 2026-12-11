"""Single place that maps (gate name, scalar knob u) -> gate, so calibration, eval and tests cannot drift apart.
Every knob u is oriented so that k_bar is NON-DECREASING in u (RFA uses eps = EPS_MAX * (1 - u), EPS_MAX = 2)."""
import json
from types import SimpleNamespace
from gates import CAREGate
from contrib_gate import ContribGate
from rfa_gate import RFAGate
from baseline_gates import RandomKGate, EntropyGate

EPS_MAX = 2.0   # residual can exceed ||Dref|| (near-orthogonal experts), so the eps range must go above 1
P2_ASSUMPTIONS = dict(bypass_kappa=0.25,          # eps_bypass = kappa * eps ; NOT from any paper, ablate kappa in {0, 0.25, 1}
                      calib_tol=0.02, calib_n=600, calib_max_len=1024, random_seed=0)

def make_gate_factory(name, kappa=P2_ASSUMPTIONS["bypass_kappa"]):
    R = lambda ref, kap: SimpleNamespace(factory=lambda u: RFAGate(eps=EPS_MAX * (1.0 - u), ref_k=ref, bypass_kappa=kap),
                                         lo=1e-4, hi=1.0, params=lambda u: dict(eps=EPS_MAX * (1.0 - u), ref_k=ref, bypass_kappa=kap))
    T = lambda f, lo=1e-4, hi=1.0: SimpleNamespace(factory=f, lo=lo, hi=hi, params=lambda u: dict(theta=u))
    table = {
        "nucleus": lambda: T(lambda u: CAREGate(u, gamma=0)),
        "care": lambda: T(lambda u: CAREGate(u)),
        "contrib": lambda: T(lambda u: ContribGate(u)),
        "contrib_g0": lambda: T(lambda u: ContribGate(u, gamma=0)),
        "entropy": lambda: T(lambda u: EntropyGate(u, "entropy"), 1e-3, 4.0),
        "margin": lambda: T(lambda u: EntropyGate(u, "margin"), 1e-3, 4.0),
        "rfa_k8": lambda: R(8, 0.0), "rfa_k4": lambda: R(4, 0.0),
        "rfa_k8_bypass": lambda: R(8, kappa), "rfa_k4_bypass": lambda: R(4, kappa),
    }
    if name not in table: raise KeyError(f"unknown gate {name}; options {sorted(table)} + random_matched / random_two_point")
    return table[name]()

def gate_from_knobs(knobs_path, run, gname, budget, seed=0):
    """Rebuild the exact calibrated gate used at evaluation. Random baselines come from stored k-histograms / the budget."""
    K = json.load(open(knobs_path))
    ent = K["runs"][run][gname][f"{budget:g}"]
    if gname.startswith("random_matched"):
        return RandomKGate(k_hist=ent["k_hist"], seed=seed)
    if gname == "random_two_point":
        return RandomKGate(budget=float(budget), seed=seed)
    assert ent["status"] in ("ok", "step_limited"), f"{gname} B={budget}: calibration status {ent['status']}"
    return make_gate_factory(gname, kappa=K["meta"]["bypass_kappa"]).factory(ent["u"])
