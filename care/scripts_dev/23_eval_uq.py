"""Collect per-example uncertainty data for one checkpoint + one gate (GPU). LL scoring only.
  PYTHONPATH=src:src_dev python scripts_dev/23_eval_uq.py --run moe_fixed4_s42 --gate_name fixed4
  PYTHONPATH=src:src_dev python scripts_dev/23_eval_uq.py --run moe_fixed4_s42 --gate_name rfa_k8 --budget 3
  ... --ood_json path/to/ood.json [more.json]       (LLM-Adapters schema: instruction with 'Answer format:' line, answer)
Per example saves: correct (sum-logprob argmax == gold), msp (softmax over choices of SUMMED log-probs), choice entropy, router entropy H-bar and
disagreement D-bar (prompt tokens only, all injection points; D over the set the gate admitted). Output: results/<run>/uq_<tag>__<set>.json"""
import argparse, json, os, random, time
import numpy as np, torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from common import MODEL_NAME
from prompts import TASKS, build_prompt, parse_choices
from moe_lora import MoEState, FixedTopKGate, inject_moe_lora, load_moe_checkpoint, MoELoRALinear
from gates import make_gate
from gate_registry import gate_from_knobs
from rfa_gate import attach_base_norm_hooks
from uq_probe import UQProbeGate
from uq_metrics import choice_confidence, uq_report
import wb_log

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--ckpt", default="final")
ap.add_argument("--gate_name", required=True, help="fixed<k> (e.g. fixed4) | care (needs --tau) | any calibrated gate from gate_registry (needs --budget)")
ap.add_argument("--budget", type=float, default=None); ap.add_argument("--tau", type=float, default=None)
ap.add_argument("--knobs", default="results/calibrated_knobs.json"); ap.add_argument("--tag", default=None)
ap.add_argument("--tasks", nargs="*", default=list(TASKS)); ap.add_argument("--ood_json", nargs="*", default=[])
ap.add_argument("--limit", type=int, default=None); ap.add_argument("--ll_tokens", type=int, default=12288)
ap.add_argument("--exclude_pos0", action="store_true", help="(legacy) both variants are always saved: H/D and H_np0/D_np0")
ap.add_argument("--results_root", default="results")
wb_log.add_args(ap)
args = ap.parse_args()
tag = args.tag or (args.gate_name if args.budget is None else f"{args.gate_name}_B{args.budget:g}")
outdir = f"{args.results_root}/{args.run}"; os.makedirs(outdir, exist_ok=True)
_t_start = time.time()

tok = AutoTokenizer.from_pretrained(MODEL_NAME); pad_id = tok.pad_token_id
ck = f"ckpt/{args.run}/{args.ckpt}.pt"; meta = torch.load(ck, map_location="cpu")["extra"]["config"]
if args.gate_name.startswith("fixed"): gate = FixedTopKGate(int(args.gate_name[5:]))
elif args.gate_name == "care" and args.tau is not None: gate = make_gate("care", tau=args.tau)
else: gate = gate_from_knobs(args.knobs, args.run, args.gate_name, args.budget, seed=0)
probe = UQProbeGate(gate, exclude_pos0=args.exclude_pos0); state = MoEState(probe)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
inject_moe_lora(model, state, N=meta["N"], r=meta["r"], alpha=meta["alpha"], dropout=meta["dropout"])
load_moe_checkpoint(model, ck); attach_base_norm_hooks(model)
assert min(m.B.detach().abs().mean().item() for m in model.modules() if isinstance(m, MoELoRALinear)) > 0
model.eval(); state.collect_aux = False; state.collect_stats = False
wb = wb_log.init(args, f"{args.run}/uq_{tag}", "uq", dict(vars(args), tag=tag, seed=meta["seed"]))
ALL = {}

@torch.no_grad()
def run_set(data):
    chs = [parse_choices(ex["instruction"]) for ex in data]
    assert all(c is not None for c in chs) and all(ex["answer"] in c for ex, c in zip(data, chs))
    gold = [c.index(ex["answer"]) for ex, c in zip(data, chs)]
    pids = [tok(build_prompt(ex["instruction"], ex.get("input", "")), add_special_tokens=False).input_ids for ex in data]
    seqs = [(i, j, p + (cid := tok(c, add_special_tokens=False).input_ids), len(p), len(cid))
            for i, (p, cs) in enumerate(zip(pids, chs)) for j, c in enumerate(cs)]
    ssum = [[None] * len(cs) for cs in chs]; Hs = [[] for _ in data]; Ds = [[] for _ in data]; H0s = [[] for _ in data]; D0s = [[] for _ in data]; smean = [[None] * len(cs) for cs in chs]
    order = sorted(range(len(seqs)), key=lambda s: len(seqs[s][2]))
    def flush(batch):
        L = max(len(seqs[s][2]) for s in batch)
        ids = torch.full((len(batch), L), pad_id, dtype=torch.long); att = torch.zeros((len(batch), L), dtype=torch.long)
        rm = torch.zeros((len(batch), L), dtype=torch.bool)
        for r, s in enumerate(batch):
            x = seqs[s][2]; ids[r, :len(x)] = torch.tensor(x); att[r, :len(x)] = 1; rm[r, :seqs[s][3]] = True      # prompt tokens only
        ids, att = ids.cuda(), att.cuda()
        state.reset(); probe.clear(); probe.row_mask = rm.cuda(); state.token_mask = att.bool()
        h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
        H, D = probe.rows(); H0, D0 = probe.rows_np0(); state.reset(); probe.clear()
        for r, s in enumerate(batch):
            i, j, x, start, n = seqs[s]
            lp = F.log_softmax(model.lm_head(h[r, start - 1:start - 1 + n]).float(), -1)
            g = lp.gather(-1, torch.tensor(x[start:start + n], device=lp.device)[:, None])
            ssum[i][j] = g.sum().item(); smean[i][j] = g.mean().item(); Hs[i].append(float(H[r])); Ds[i].append(float(D[r])); H0s[i].append(float(H0[r])); D0s[i].append(float(D0[r]))
    batch = []
    for s in order:
        if batch and (len(batch) + 1) * len(seqs[s][2]) > args.ll_tokens: flush(batch); batch = []
        batch.append(s)
    if batch: flush(batch)
    pred, msp, ent = choice_confidence(ssum)
    return dict(correct=(pred == np.array(gold)).tolist(), msp=msp.tolist(), ent=ent.tolist(), len=[len(p) for p in pids],
                H=[float(np.mean(h)) for h in Hs], D=[float(np.mean(d)) for d in Ds],
                H_np0=[float(np.mean(h)) for h in H0s], D_np0=[float(np.mean(d)) for d in D0s],
                agree_mean_vs_sum=float(np.mean([int(np.argmax(m)) == int(p) for m, p in zip(smean, pred)])))

def load(path, limit):
    d = json.load(open(path))
    return [d[i] for i in sorted(random.Random(0).sample(range(len(d)), limit))] if limit and limit < len(d) else d

sets = {f"id_{t}": f"data/test/{TASKS[t]}.json" for t in args.tasks}
sets.update({f"ood_{os.path.splitext(os.path.basename(p))[0]}": p for p in args.ood_json})
for name, path in sets.items():
    t0 = time.time(); res = run_set(load(path, args.limit)); res.update(gate=tag, run=args.run, exclude_pos0=args.exclude_pos0)
    json.dump(res, open(f"{outdir}/uq_{tag}__{name}.json", "w")); ALL[name] = res
    wb.log({f'{name}/acc': 100 * np.mean(res['correct']), f'{name}/msp': np.mean(res['msp']), f'{name}/H': np.mean(res['H']), f'{name}/D': np.mean(res['D']),
            f'{name}/prompt_len': np.mean(res['len']), 'sets_done': len(ALL)})
    print(f"[{name}] n={len(res['correct'])} acc={100 * np.mean(res['correct']):.2f} msp={np.mean(res['msp']):.3f} H={np.mean(res['H']):.3f} "
          f"D={np.mean(res['D']):.3f} mean-vs-sum agree {res['agree_mean_vs_sum']:.3f} ({time.time() - t0:.0f}s)", flush=True)

# ---- pooled live metrics (ID tasks pooled vs the OOD set(s)); full tables come from 24_uq_report.py ----
ids = [r for k, r in ALL.items() if k.startswith("id_")]; oods = {k: r for k, r in ALL.items() if k.startswith("ood_")}
cat = lambda rs: {k: np.concatenate([np.array(r[k]) for r in rs]) for k in ("correct", "msp", "ent", "H", "D", "len")}
_peak = torch.cuda.max_memory_allocated() / 2**30; summ = dict(peak_mem_gib=_peak, minutes=(time.time() - _t_start) / 60, gate=args.gate_name, budget=args.budget)
if ids:
    I = cat(ids); rep = uq_report(I, None); summ.update(id_acc=100 * rep["acc"], ece_msp=rep["ece_msp"])
    for o, r in oods.items():
        rr = uq_report(I, cat([r]), n_boot=0); summ.update({f"{o}/auroc_{k}": v for k, v in rr["ood_auroc"].items()})
print(f"[mem] peak allocated {_peak:.1f} GiB | " + " ".join(f"{k}={v:.3f}" for k, v in summ.items() if isinstance(v, float)))
wb.summary(summ); wb.finish()
