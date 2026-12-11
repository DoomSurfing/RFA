"""Flip-rate analysis on the HOLDOUT for one checkpoint (default seed 42). GPU. usage:
  PYTHONPATH=src:src_dev python scripts_dev/22_flip_rate.py --run moe_fixed4_s42
Compares RFA (ref k_train=4 and ref k_max=8, eps sweep) and plain fixed-k gates (k=1,2,3,6,8) against the fixed top-4 reference.
Outputs results/flip_rate_<run>.csv/.json and a printed table, plus a matched-k_bar comparison RFA vs fixed-k."""
import argparse, csv, json, os, random, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from common import MODEL_NAME
from data import SFTDataset
from moe_lora import MoEState, FixedTopKGate, inject_moe_lora, load_moe_checkpoint, MoELoRALinear
from rfa_gate import RFAGate, attach_base_norm_hooks
from flip_analysis import flip_sweep, matched_kbar_comparison, format_table, COLS
import wb_log

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="moe_fixed4_s42"); ap.add_argument("--ckpt", default="final")
ap.add_argument("--holdout", default="data/val_holdout.json"); ap.add_argument("--n", type=int, default=0, help="0 = all 2000")
ap.add_argument("--eps", nargs="+", type=float, default=[0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0])
ap.add_argument("--refs", nargs="+", type=int, default=[4, 8]); ap.add_argument("--fixed_k", nargs="+", type=int, default=[1, 2, 3, 6, 8])
ap.add_argument("--kappa", type=float, default=0.0, help="bypass eps_bypass = kappa*eps (0 = bypass off)")
ap.add_argument("--k_train", type=int, default=4); ap.add_argument("--tokens_per_batch", type=int, default=8192)
ap.add_argument("--max_len", type=int, default=1024); ap.add_argument("--out", default=None)
wb_log.add_args(ap)
args = ap.parse_args()
out = args.out or f"results/flip_rate_{args.run}"; os.makedirs("results", exist_ok=True)

tok = AutoTokenizer.from_pretrained(MODEL_NAME)
ex = json.load(open(args.holdout))
if args.n and args.n < len(ex): ex = random.Random(0).sample(ex, args.n)
ds = SFTDataset(None, tok, max_len=args.max_len, examples=ex); assert ds.n_trunc == 0, "raise --max_len"
items = sorted(ds.items, key=lambda x: len(x[0])); batches, cur = [], []
for it in items:
    if cur and (len(cur) + 1) * len(it[0]) > args.tokens_per_batch: batches.append(cur); cur = []
    cur.append(it)
if cur: batches.append(cur)
tb = []
for b in batches:
    L = max(len(x[0]) for x in b); n = len(b)
    ids = torch.full((n, L), tok.pad_token_id, dtype=torch.long); att = torch.zeros((n, L), dtype=torch.long); lab = torch.full((n, L), -100, dtype=torch.long)
    for r, (x, y) in enumerate(b): ids[r, :len(x)] = torch.tensor(x); att[r, :len(x)] = 1; lab[r, :len(y)] = torch.tensor(y)
    tb.append((ids, att, lab))
print(f"{len(items)} holdout examples, {len(tb)} batches")

ck = f"ckpt/{args.run}/{args.ckpt}.pt"; meta = torch.load(ck, map_location="cpu")["extra"]["config"]; N = meta["N"]
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
state = MoEState(FixedTopKGate(args.k_train))
inject_moe_lora(model, state, N=N, r=meta["r"], alpha=meta["alpha"], dropout=meta["dropout"])
load_moe_checkpoint(model, ck)
assert min(m.B.detach().abs().mean().item() for m in model.modules() if isinstance(m, MoELoRALinear)) > 0
model.eval(); attach_base_norm_hooks(model)

arms = [(f"rfa_k{R}", f"{e:g}", RFAGate(e, ref_k=R, bypass_kappa=args.kappa)) for R in args.refs for e in args.eps]
arms += [(f"fixed{k}", "", FixedTopKGate(k)) for k in args.fixed_k]
wb = wb_log.init(args, f"{args.run}/flip_kappa{args.kappa:g}", "flip", vars(args))
t0 = time.time()
rows = flip_sweep(model, state, tb, FixedTopKGate(args.k_train), arms, N, eos_id=tok.eos_token_id, device="cuda", log=print)
print(f"\nreference: fixed top-{args.k_train} | bypass kappa={args.kappa} | {time.time() - t0:.0f}s\n"); print(format_table(rows))
rr = next(r for r in rows if r["arm"] == "ref_repeat")
print(f"\nNOISE FLOOR (reference re-run): seq_flip {rr['seq_flip']:.3f}% tok_flip {rr['tok_flip']:.3f}% -> any arm below this is indistinguishable from nondeterminism")
for R in args.refs:
    print(f"\nmatched-k_bar: seq_flip of fixed-k vs interpolated rfa_k{R}")
    for name, kb, f, r in matched_kbar_comparison(rows, f"rfa_k{R}"):
        print(f"  {name:8} k_bar {kb:5.2f}  fixed {f:7.3f}%   rfa_k{R} {'n/a (outside swept range)' if r is None else f'{r:7.3f}%'}")
with open(out + ".csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=COLS); w.writeheader(); [w.writerow({c: r[c] for c in COLS}) for r in rows]
json.dump(dict(args=vars(args), rows=rows), open(out + ".json", "w"), indent=1); print(f"\nsaved {out}.csv / .json")
for i, r in enumerate(rows):
    wb.log({"arm_idx": i, "kbar": r["kbar"], "seq_flip": r["seq_flip"], "tok_flip": r["tok_flip"], "harm": r["harm"], "net_acc": r["net_acc"], "kl": r["kl"],
            f"seq_flip/{r['arm']}_{r['param']}": r["seq_flip"], f"harm/{r['arm']}_{r['param']}": r["harm"]}, step=i)
wb.summary({"noise_floor_seq_flip": rows[0]["seq_flip"], "peak_mem_gib": torch.cuda.max_memory_allocated() / 2**30}); wb.finish()
