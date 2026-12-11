"""Uncertainty metrics, following CARE's stated protocol (Appendix B): ECE with 12 equal-width bins on the RAW confidence (MSP-style),
OOD-AUROC with OOD as the positive class and a higher score = more uncertain, risk-coverage / selective accuracy, Eq.6 blend
u = (1-w) H + w D. The paper does NOT define its 'harder-and-flatter' shift split; the OOD set is therefore an input here."""
import numpy as np

def ece(conf, correct, n_bins=12):
    """Expected calibration error in [0,1] (the paper reports it on that scale, e.g. 0.175). Equal-width bins on [0,1], last bin closed."""
    conf = np.asarray(conf, float); correct = np.asarray(correct, float); n = len(conf)
    b = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    tot, bins = 0.0, []
    for i in range(n_bins):
        m = b == i
        if m.any():
            c, a = conf[m].mean(), correct[m].mean(); tot += m.sum() / n * abs(a - c)
            bins.append(dict(bin=i, lo=i / n_bins, hi=(i + 1) / n_bins, n=int(m.sum()), conf=float(c), acc=float(a)))
    return float(tot), bins

def auroc(score_ood, score_id):
    """P(score_ood > score_id) + 0.5 P(tie) (Mann-Whitney U, tie-aware average ranks). Higher score must mean 'more OOD'."""
    s = np.concatenate([np.asarray(score_ood, float), np.asarray(score_id, float)])
    n1, n0 = len(score_ood), len(score_id)
    assert n1 > 0 and n0 > 0
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    ends = np.cumsum(cnt); avg_rank = ends - (cnt - 1) / 2.0                      # 1-based average rank per unique value
    r = avg_rank[inv]
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def risk_coverage(conf, correct):
    """Sort by confidence (desc). Returns coverage[], risk[] (= 1 - accuracy of the kept set) and AURC (mean risk over coverages)."""
    conf = np.asarray(conf, float); correct = np.asarray(correct, float)
    o = np.argsort(-conf, kind="stable"); c = correct[o]
    cov = np.arange(1, len(c) + 1) / len(c); risk = 1 - np.cumsum(c) / np.arange(1, len(c) + 1)
    return cov, risk, float(risk.mean())

def selective_acc(conf, correct, coverage=0.8):
    cov, risk, _ = risk_coverage(conf, correct)
    i = int(np.searchsorted(cov, coverage - 1e-12)); return float(1 - risk[min(i, len(risk) - 1)])

def blend(H, D, w=0.5):
    return (1 - w) * np.asarray(H, float) + w * np.asarray(D, float)

def choice_confidence(sum_logprobs):
    """sum_logprobs: list over examples of per-choice summed log-probs. Returns (pred idx, softmax prob of pred = MSP, normalised choice entropy)."""
    pred, msp, ent = [], [], []
    for sc in sum_logprobs:
        x = np.asarray(sc, float); p = np.exp(x - x.max()); p /= p.sum()
        pred.append(int(np.argmax(x))); msp.append(float(p.max()))
        ent.append(float(-(p * np.log(np.clip(p, 1e-12, 1))).sum() / np.log(len(p))) if len(p) > 1 else 0.0)
    return np.array(pred), np.array(msp), np.array(ent)

def bootstrap(fn, arrays, n_boot=1000, seed=0):
    """95% percentile CI of fn(*arrays) with the SAME resampled indices applied to every (equal-length) array."""
    rng = np.random.default_rng(seed); n = len(arrays[0]); vals = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n); vals.append(fn(*[np.asarray(a)[i] for a in arrays]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

def uq_report(idd, ood=None, w_grid=(0.0, 0.25, 0.5, 0.75, 1.0), n_boot=500, seed=0):
    """idd/ood: dict of equal-length arrays: correct (bool), msp, ent (choice entropy), H (mean router entropy), D (mean disagreement).
    ID metrics: acc, ECE(msp), AURC, selective acc@80. OOD-AUROC for each score: 1-msp, ent, H, D, blend(w) (Eq.6)."""
    out = dict(n_id=len(idd["correct"]), acc=float(np.mean(idd["correct"])))
    out["ece_msp"], out["reliability"] = ece(idd["msp"], idd["correct"])
    out["aurc_msp"] = risk_coverage(idd["msp"], idd["correct"])[2]; out["sel_acc80_msp"] = selective_acc(idd["msp"], idd["correct"], 0.8)
    if "H" in idd:
        u = blend(idd["H"], idd["D"], 0.5); out["sel_acc80_u"] = selective_acc(-u, idd["correct"], 0.8); out["aurc_u"] = risk_coverage(-u, idd["correct"])[2]
    if ood is not None:
        out["n_ood"] = len(ood["msp"]); sc = {"1-msp": lambda d: 1 - np.asarray(d["msp"]), "choice_entropy": lambda d: np.asarray(d["ent"])}
        if "len" in idd and "len" in ood: sc["prompt_len(confound)"] = lambda d: np.asarray(d["len"], float)   # length-only baseline: if this is high, the shift is partly length
        if "H" in idd:
            sc.update({"router_H": lambda d: np.asarray(d["H"]), "disagreement_D": lambda d: np.asarray(d["D"])})
            for w in w_grid: sc[f"u(w={w:g})"] = (lambda w: lambda d: blend(d["H"], d["D"], w))(w)
        out["ood_auroc"] = {k: auroc(f(ood), f(idd)) for k, f in sc.items()}
        rng = np.random.default_rng(seed); ci = {k: [] for k in sc}
        for _ in range(n_boot):
            ii, oo = rng.integers(0, len(idd["msp"]), len(idd["msp"])), rng.integers(0, len(ood["msp"]), len(ood["msp"]))
            for k, f in sc.items(): ci[k].append(auroc(f(ood)[oo], f(idd)[ii]))
        out["ood_auroc_ci95"] = {k: ((float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v else (float("nan"), float("nan"))) for k, v in ci.items()}
    return out
