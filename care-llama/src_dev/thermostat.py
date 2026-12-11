"""CARE budget thermostat (Eq. 5): find the scalar knob theta* (tau for CARE/nucleus, tau_c for ContribGate,
epsilon for future gates) such that the mean active-expert count k_bar(theta) == B.
Pure logic + one model-bound helper. k_bar is a STEP function of theta (discrete k), and with the epistemic
extension it is not guaranteed monotone, so we keep the best |k_bar - B| seen instead of trusting the last midpoint."""
import torch

def bisect_threshold(kbar_fn, target, lo=1e-4, hi=1.0, tol=0.02, max_iter=24, min_width=1e-6):
    """kbar_fn(theta) -> (k_bar: float, extra). Assumes k_bar roughly non-decreasing in theta.
    Returns dict(theta, kbar, extra, status, n_evals, trace). status in {ok, step_limited, unreachable_low, unreachable_high}."""
    trace = []
    def ev(t):
        kb, ex = kbar_fn(t); trace.append((float(t), float(kb))); return float(kb), ex
    kb_lo, ex_lo = ev(lo); kb_hi, ex_hi = ev(hi)
    if target < kb_lo - tol:
        return dict(theta=lo, kbar=kb_lo, extra=ex_lo, status="unreachable_low", n_evals=len(trace), trace=trace)
    if target > kb_hi + tol:
        return dict(theta=hi, kbar=kb_hi, extra=ex_hi, status="unreachable_high", n_evals=len(trace), trace=trace)
    best = min([(abs(kb_lo - target), lo, kb_lo, ex_lo), (abs(kb_hi - target), hi, kb_hi, ex_hi)], key=lambda x: x[0])
    a, b = lo, hi
    for _ in range(max_iter):
        if best[0] <= tol or (b - a) < min_width:
            break
        mid = 0.5 * (a + b)
        kb, ex = ev(mid)
        if abs(kb - target) < best[0]:
            best = (abs(kb - target), mid, kb, ex)
        if kb < target: a = mid
        else: b = mid
    status = "ok" if best[0] <= tol else "step_limited"
    return dict(theta=best[1], kbar=best[2], extra=best[3], status=status, n_evals=len(trace), trace=trace)

def make_kbar_fn(model, state, batches, gate_factory, N, device="cpu"):
    """Model-bound k_bar(theta). batches: list of (input_ids [B,T] long, attention_mask [B,T] long), RIGHT-padded.
    k_bar = token-weighted mean of the admitted count over every (injection point, real token) pair."""
    def fn(theta):
        state.gate = gate_factory(theta)
        kh = torch.zeros(N + 1, dtype=torch.long)
        for ids, att in batches:
            ids, att = ids.to(device), att.to(device)
            state.reset(); state.token_mask = att.bool(); state.collect_stats = True
            with torch.no_grad():
                model.model(input_ids=ids, attention_mask=att, use_cache=False)
            for _, h in state.stats: kh += h
        state.reset(); state.collect_stats = False
        kbar = float((kh * torch.arange(N + 1)).sum() / kh.sum())
        return kbar, kh
    return fn
