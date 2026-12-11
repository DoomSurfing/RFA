"""Flip-rate analysis: how often does an adaptive/cheaper gate change the model's PREDICTIONS relative to the reference gate
(fixed top-k_train)? Teacher-forced on gold sequences (prompt + gold answer): at every supervised answer position we compare the
argmax token under the arm with the argmax under the reference. EOS positions are excluded (trivially predicted).
Per arm we report:
  kbar, frac_k0   mean active experts (token-weighted over all injection points) and fraction of (module,token) pairs with k=0
  tok_flip %      argmax differs from reference, per answer token
  seq_flip %      at least one answer token differs, per example   (+ Wilson 95% CI)
  harm % / help % reference-correct -> arm-wrong / reference-wrong -> arm-correct (exact match vs GOLD answer), per example
  net_acc         help - harm  (= arm exact-match minus reference exact-match)
  kl              mean KL(ref || arm) over answer tokens
The reference and the arm are run on the SAME batch, so nothing large is stored and batch composition cannot confound the comparison."""
import math, torch, torch.nn.functional as F

def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)

@torch.no_grad()
def flip_sweep(model, state, batches, ref_gate, arms, N, eos_id=None, device="cpu", log=None):
    """batches: list of (input_ids [B,T], attention_mask [B,T], labels [B,T] with -100 on unsupervised), right-padded.
    arms: list of (name, param, gate). The reference is re-run once as arm 'ref_repeat' (determinism / noise-floor check)."""
    arms = [("ref_repeat", "", ref_gate)] + list(arms)
    acc = {i: dict(tok=0, tok_flip=0, ex=0, ex_flip=0, harm=0, help=0, ok_ref=0, ok_new=0, kl=0.0,
                   kh=torch.zeros(N + 1, dtype=torch.long)) for i in range(len(arms))}
    model.eval(); state.collect_aux = False

    def fwd(gate, ids, att, sel, collect):
        state.gate = gate; state.reset(); state.token_mask = att.bool(); state.collect_stats = collect
        h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
        hist = None
        if collect:
            hist = torch.zeros(N + 1, dtype=torch.long)
            for _, hh in state.stats: hist += hh
        state.reset(); state.collect_stats = False
        return model.lm_head(h[:, :-1][sel]).float(), hist

    for bi, (ids, att, lab) in enumerate(batches):
        ids, att, lab = ids.to(device), att.to(device), lab.to(device)
        lab1 = lab[:, 1:]; sel = lab1 != -100
        if eos_id is not None: sel &= lab1 != eos_id
        if not sel.any(): continue
        exs = sel.nonzero()[:, 0]; tgt = lab1[sel]; Bn = ids.shape[0]
        has = torch.zeros(Bn, device=ids.device).index_add_(0, exs, torch.ones_like(exs, dtype=torch.float)) > 0
        cnt = lambda bad: torch.zeros(Bn, device=ids.device).index_add_(0, exs, bad.float())
        ref_lg, _ = fwd(ref_gate, ids, att, sel, False)
        ref_arg = ref_lg.argmax(-1); ref_lp = F.log_softmax(ref_lg, -1); ref_p = ref_lp.exp()
        ref_ok = (cnt(ref_arg != tgt) == 0) & has
        for i, (_, _, gate) in enumerate(arms):
            lg, hist = fwd(gate, ids, att, sel, True)
            arg = lg.argmax(-1); flip = arg != ref_arg
            kl = (ref_p * (ref_lp - F.log_softmax(lg, -1))).sum(-1)
            new_ok = (cnt(arg != tgt) == 0) & has; ex_flip = (cnt(flip) > 0) & has
            a = acc[i]
            a["tok"] += int(sel.sum()); a["tok_flip"] += int(flip.sum()); a["kl"] += float(kl.sum())
            a["ex"] += int(has.sum()); a["ex_flip"] += int(ex_flip.sum())
            a["harm"] += int((ref_ok & ~new_ok).sum()); a["help"] += int((~ref_ok & new_ok & has).sum())
            a["ok_ref"] += int(ref_ok.sum()); a["ok_new"] += int(new_ok.sum()); a["kh"] += hist
        if log and (bi + 1) % 20 == 0: log(f"  batch {bi + 1}/{len(batches)}")

    rows = []
    for i, (name, param, _) in enumerate(arms):
        a = acc[i]; kh = a["kh"].float(); tot = kh.sum().clamp_min(1)
        lo, hi = wilson(a["ex_flip"], a["ex"])
        rows.append(dict(arm=name, param=param, kbar=float((kh * torch.arange(N + 1)).sum() / tot), frac_k0=float(kh[0] / tot),
                         tok_flip=100 * a["tok_flip"] / max(1, a["tok"]), seq_flip=100 * a["ex_flip"] / max(1, a["ex"]),
                         seq_flip_lo=lo, seq_flip_hi=hi, harm=100 * a["harm"] / max(1, a["ex"]), help=100 * a["help"] / max(1, a["ex"]),
                         net_acc=100 * (a["ok_new"] - a["ok_ref"]) / max(1, a["ex"]), kl=a["kl"] / max(1, a["tok"]),
                         n_ex=a["ex"], n_tok=a["tok"]))
    return rows

def matched_kbar_comparison(rows, target_arm_prefix, fixed_prefix="fixed"):
    """For every fixed-k arm, linearly interpolate the RFA-family arm's seq_flip at the SAME k_bar. Returns list of
    (fixed_arm, k_bar, fixed_seq_flip, interp_rfa_seq_flip). Interpolation only inside the swept k_bar range (else None)."""
    pts = sorted((r["kbar"], r["seq_flip"]) for r in rows if r["arm"].startswith(target_arm_prefix))
    out = []
    for f in (r for r in rows if r["arm"].startswith(fixed_prefix)):
        if len(pts) >= 2 and pts[0][0] <= f["kbar"] <= pts[-1][0]:
            xs, ys = zip(*pts); out.append((f["arm"], f["kbar"], f["seq_flip"], _interp(f["kbar"], xs, ys)))
        else: out.append((f["arm"], f["kbar"], f["seq_flip"], None))
    return out

def _interp(x, xs, ys):
    for (x0, x1), (y0, y1) in zip(zip(xs, xs[1:]), zip(ys, ys[1:])):
        if x0 <= x <= x1: return y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return float("nan")

COLS = ["arm", "param", "kbar", "frac_k0", "tok_flip", "seq_flip", "seq_flip_lo", "seq_flip_hi", "harm", "help", "net_acc", "kl", "n_ex", "n_tok"]
def format_table(rows):
    h = f"{'arm':12}{'param':>10}{'kbar':>7}{'k0%':>6}{'tokflip%':>9}{'seqflip%':>9}{'  95%CI':>14}{'harm%':>7}{'help%':>7}{'net':>7}{'KL':>9}"
    ls = [h, "-" * len(h)]
    for r in rows:
        ls.append(f"{r['arm']:12}{r['param']:>10}{r['kbar']:7.3f}{100 * r['frac_k0']:6.1f}{r['tok_flip']:9.3f}{r['seq_flip']:9.3f}"
                  f"  [{r['seq_flip_lo']:5.2f},{r['seq_flip_hi']:5.2f}]{r['harm']:7.3f}{r['help']:7.3f}{r['net_acc']:+7.3f}{r['kl']:9.5f}")
    return "\n".join(ls)
