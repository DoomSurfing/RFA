"""Calibrate each gate's scalar knob so that mean active experts k_bar == B on the HOLDOUT (never on test).
usage: PYTHONPATH=src:src_dev python scripts_dev/19_calibrate.py --run moe_fixed4_s42 --gates rfa_k8 rfa_k8_bypass care --budgets 2 3 4
Needs the GPU. Calibration data = holdout prompt + gold answer + EOS (padding excluded), no truncation (max_len 1024).
Output: results/calibrated_knobs.json  {meta, runs: {run: {gate: {"B": {u, params, kbar, status, k_hist, frac_k0, ...}}}}}"""
import argparse, json, os, random, subprocess, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from common import MODEL_NAME
from data import SFTDataset
from moe_lora import MoEState, FixedTopKGate, inject_moe_lora, load_moe_checkpoint, MoELoRALinear
from thermostat import bisect_threshold, make_kbar_fn
from rfa_gate import attach_base_norm_hooks
from gate_registry import make_gate_factory, P2_ASSUMPTIONS as PA
import wb_log

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--ckpt", default="final")
ap.add_argument("--gates", nargs="+", default=["rfa_k8", "rfa_k8_bypass", "rfa_k4", "care", "contrib", "nucleus", "entropy", "margin"])
ap.add_argument("--budgets", nargs="+", type=float, default=[2, 3, 4])
ap.add_argument("--n", type=int, default=PA["calib_n"], help="holdout examples used (seeded subsample); 0 = all 2000")
ap.add_argument("--tol", type=float, default=PA["calib_tol"]); ap.add_argument("--max_iter", type=int, default=24)
ap.add_argument("--kappa", type=float, default=PA["bypass_kappa"]); ap.add_argument("--max_len", type=int, default=PA["calib_max_len"])
ap.add_argument("--tokens_per_batch", type=int, default=8192)
ap.add_argument("--holdout", default="data/val_holdout.json"); ap.add_argument("--out", default="results/calibrated_knobs.json")
wb_log.add_args(ap)
args = ap.parse_args()
t_start = time.time()
wb = wb_log.init(args, f"{args.run}/calibrate", "calibrate", vars(args))
_n = 0

tok = AutoTokenizer.from_pretrained(MODEL_NAME)
ex = json.load(open(args.holdout))
if args.n and args.n < len(ex): ex = random.Random(0).sample(ex, args.n)          # fixed subsample, same for every run/gate
items = SFTDataset(None, tok, max_len=args.max_len, examples=ex)
assert items.n_trunc == 0, f"{items.n_trunc} calibration examples truncated; raise --max_len"
seqs = sorted((x[0] for x in items.items), key=len)
batches, cur = [], []
for s in seqs:
    if cur and (len(cur) + 1) * len(s) > args.tokens_per_batch: batches.append(cur); cur = []
    cur.append(s)
if cur: batches.append(cur)
pad = tok.pad_token_id; B_ = []
for b in batches:
    L = max(len(s) for s in b); ids = torch.full((len(b), L), pad, dtype=torch.long); att = torch.zeros((len(b), L), dtype=torch.long)
    for r, s in enumerate(b): ids[r, :len(s)] = torch.tensor(s); att[r, :len(s)] = 1
    B_.append((ids, att))
print(f"calibration set: {len(seqs)} examples, {sum(len(s) for s in seqs)} real tokens, {len(B_)} batches")

ck_path = f"ckpt/{args.run}/{args.ckpt}.pt"
meta = torch.load(ck_path, map_location="cpu")["extra"]["config"]; N = meta["N"]
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
state = MoEState(FixedTopKGate(4))
inject_moe_lora(model, state, N=N, r=meta["r"], alpha=meta["alpha"], dropout=meta["dropout"])
load_moe_checkpoint(model, ck_path)
assert min(m.B.detach().abs().mean().item() for m in model.modules() if isinstance(m, MoELoRALinear)) > 0, "untrained checkpoint"
model.eval(); state.collect_aux = False; attach_base_norm_hooks(model)

out = json.load(open(args.out)) if os.path.exists(args.out) else dict(meta={}, runs={})
out["meta"].update(bypass_kappa=args.kappa, tol=args.tol, n=len(seqs), max_len=args.max_len, holdout=args.holdout,
                   note="knobs calibrated on holdout only; u is oriented so k_bar is non-decreasing in u (RFA eps = EPS_MAX*(1-u))")
runrec = out["runs"].setdefault(args.run, {})
fix = lambda h: [int(v) for v in h]
for gname in args.gates:
    spec = make_gate_factory(gname, kappa=args.kappa); cache = {}
    raw = make_kbar_fn(model, state, B_, spec.factory, N, device="cuda")
    def kfn(u):
        key = round(float(u), 10)
        if key not in cache: cache[key] = raw(u)
        return cache[key]
    for B in args.budgets:
        t0 = time.time()
        r = bisect_threshold(kfn, B, lo=spec.lo, hi=spec.hi, tol=args.tol, max_iter=args.max_iter)
        h = r["extra"]; tot = float(h.sum())
        rec = dict(u=r["theta"], params=spec.params(r["theta"]), kbar=r["kbar"], status=r["status"], n_evals=r["n_evals"],
                   k_hist=fix(h), frac_k0=float(h[0]) / tot, frac_k1=float(h[1]) / tot, sec=time.time() - t0)
        runrec.setdefault(gname, {})[f"{B:g}"] = rec
        print(f"[{args.run}] {gname:14} B={B:g} -> u={rec['u']:.5f} {rec['params']} k_bar={rec['kbar']:.3f} k0={rec['frac_k0']:.3f} [{rec['status']}] ({rec['n_evals']} evals)", flush=True)
        # random baselines share this budget: same k-distribution as RFA (matched), and a two-point mix (mean only)
        if gname == "rfa_k8" and r["status"] in ("ok", "step_limited"):
            runrec.setdefault("random_matched_rfa_k8", {})[f"{B:g}"] = dict(k_hist=fix(h), status="ok", kbar=r["kbar"])
            runrec.setdefault("random_two_point", {})[f"{B:g}"] = dict(status="ok", kbar=B)
        _n += 1; wb.log({f'{gname}/B{B:g}/u': rec['u'], f'{gname}/B{B:g}/kbar': rec['kbar'], f'{gname}/B{B:g}/frac_k0': rec['frac_k0'],
                        f'{gname}/B{B:g}/n_evals': rec['n_evals'], f'{gname}/B{B:g}/ok': int(rec['status'] in ('ok', 'step_limited')), 'calibrations_done': _n})
        tmp = args.out + ".tmp"; os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(out, open(tmp, "w"), indent=1); os.replace(tmp, args.out)
print(f"saved {args.out} | total {(time.time() - t_start) / 60:.1f} min | [mem] peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
wb.summary(dict(minutes=(time.time() - t_start) / 60, peak_mem_gib=torch.cuda.max_memory_allocated() / 2**30)); wb.finish()
