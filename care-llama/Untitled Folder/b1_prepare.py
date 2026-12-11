"""For one checkpoint: (1) per-module k=0 table from the calibrated rfa_k8_bypass gate at the same budget,
(2) calibrate fixed_bypass eps_b on the same 600-example holdout subsample used by 19_calibrate so that k_bar == budget.
usage: python phase_b/b1_prepare.py --run llama31_moe_fixed4_s42 --budget 3"""
import argparse, json, os, random
import torch
import common
from common import MODEL_NAME, load_tok, load_model
from tokpolicy import get_pad_id
from data import SFTDataset
from moe_lora import MoEState, FixedTopKGate, inject_moe_lora, load_moe_checkpoint
from rfa_gate import attach_base_norm_hooks
from thermostat import bisect_threshold, make_kbar_fn
from gate_registry import gate_from_knobs
from b_gates import FixedBypass, EPSB_MAX

assert "llama" in MODEL_NAME.lower(), f"source env_llama_gpu.sh first (MODEL_NAME={MODEL_NAME})"
ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--budget", type=float, default=3.0)
args = ap.parse_args()
torch.set_grad_enabled(False)
os.makedirs("results_b", exist_ok=True)

tok = load_tok()
PAD = get_pad_id(tok)
ck = f"ckpt/{args.run}/final.pt"
meta = torch.load(ck, map_location="cpu", weights_only=False)["extra"]["config"]
model = load_model()
st = MoEState(FixedTopKGate(4))
N = meta["N"]
inject_moe_lora(model, st, N=N, r=meta["r"], alpha=meta["alpha"], dropout=meta["dropout"])
load_moe_checkpoint(model, ck)
attach_base_norm_hooks(model)
model.eval()
st.collect_aux = False

ex = random.Random(0).sample(json.load(open("data/val_holdout.json")), 600)
seqs = sorted((x[0] for x in SFTDataset(None, tok, max_len=1024, examples=ex).items), key=len)
groups, cur = [], []
for s in seqs:
    if cur and (len(cur) + 1) * len(s) > 8192:
        groups.append(cur)
        cur = []
    cur.append(s)
if cur:
    groups.append(cur)
bts = []
for b in groups:
    L = max(len(s) for s in b)
    ids = torch.full((len(b), L), PAD, dtype=torch.long)
    att = torch.zeros((len(b), L), dtype=torch.long)
    for r, s in enumerate(b):
        ids[r, :len(s)] = torch.tensor(s)
        att[r, :len(s)] = 1
    bts.append((ids, att))

# 1. per-module k=0 rates of the calibrated RFA bypass gate
st.gate = gate_from_knobs("results/calibrated_knobs.json", args.run, "rfa_k8_bypass", args.budget, seed=0)
tab = {}
for ids, att in bts:
    st.reset()
    st.token_mask = att.cuda().bool()
    st.collect_stats = True
    model.model(input_ids=ids.cuda(), attention_mask=att.cuda(), use_cache=False)
    for name, h in st.stats:
        tab[name] = tab.get(name, 0) + h
st.reset()
st.collect_stats = False
k0 = {n: float(h[0] / h.sum()) for n, h in tab.items()}
json.dump(k0, open(f"results_b/module_k0_{args.run}.json", "w"), indent=1)
print(f"[{args.run}] modules {len(k0)} | mean k0 {sum(k0.values()) / len(k0):.3f} | modules with k0>50%: {sum(v > 0.5 for v in k0.values())}")

# 2. calibrate fixed_bypass
fn = make_kbar_fn(model, st, bts, lambda u: FixedBypass(EPSB_MAX * (1 - u)), N, device="cuda")
r = bisect_threshold(fn, args.budget, lo=1e-4, hi=1.0, tol=0.02)
kh = r["extra"]
rec = dict(eps_b=EPSB_MAX * (1 - r["theta"]), u=r["theta"], kbar=r["kbar"], status=r["status"], frac_k0=float(kh[0] / kh.sum()),
           k_hist=[int(x) for x in kh])
print(f"[{args.run}] fixed_bypass B={args.budget:g}: eps_b={rec['eps_b']:.4f} k_bar={rec['kbar']:.3f} k0={rec['frac_k0']:.3f} [{rec['status']}]")
path = "results_b/b_knobs.json"
knobs = json.load(open(path)) if os.path.exists(path) else {}
knobs.setdefault(args.run, {}).setdefault("fixed_bypass", {})[f"{args.budget:g}"] = rec
json.dump(knobs, open(path, "w"), indent=1)
