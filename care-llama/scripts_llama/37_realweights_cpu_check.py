"""S10a: REAL LLaMA-3.1-8B weights on CPU: embeddings, left-pad generation, LL batching, BOS sink, zero-B adapters."""
import argparse, json, os, sys, time
import torch, torch.nn.functional as F
from common import MODEL_NAME, DEVICE, TINY, load_tok, load_model
from prompts import build_prompt, parse_choices
from tokpolicy import encode_prompt, encode_choice, get_pad_id, bos_ids
from data import SFTDataset, DynamicPadCollate, split_holdout
from moe_lora import MoEState, FixedTopKGate, inject_moe_lora

ap = argparse.ArgumentParser(); ap.add_argument("--n_sink", type=int, default=6); ap.add_argument("--sink_len", type=int, default=128); args = ap.parse_args()
assert DEVICE == "cpu" and not TINY, "run with CARE_DEVICE=cpu and CARE_TINY unset (real weights)"
torch.set_grad_enabled(False)
bad, res = [], {}
def check(c, m):
    print(("  ok   " if c else "  FAIL ") + m, flush=True)
    if not c: bad.append(m)
t0 = time.time(); stage = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)
tok = load_tok(); pad = get_pad_id(tok); bos = bos_ids(tok)
model = load_model().eval(); stage("real model loaded")

print("== weights")
check(sum(p.numel() for p in model.parameters()) == 8_030_261_248, "parameters == 8,030,261,248")
check(next(model.parameters()).dtype == torch.bfloat16, "bf16 weights")
E = model.model.embed_tokens.weight
check(model.lm_head.weight.data_ptr() != E.data_ptr(), "lm_head untied from the embeddings")
for name, i in (("BOS", bos[0]), ("EOS", tok.eos_token_id), ("pad", pad)):
    v = E[i].float(); check(bool(torch.isfinite(v).all()), f"{name} embedding (id {i}) finite, norm {float(v.norm()):.4f}"); res[f"embed_norm_{name}"] = float(v.norm())

print("== BOS sink on real weights (base model, forward pre-hooks on gate_proj/down_proj)")
tr, _ = split_holdout("data/train/commonsense_170k.json", 2000, 1234)
ds = SFTDataset(None, tok, max_len=args.sink_len, examples=tr, limit=args.n_sink, seed=0)
b = DynamicPadCollate(pad)([ds[i] for i in range(len(ds))]); ids, att = b["input_ids"], b["attention_mask"]; m = att.bool()
check(bool((ids[:, 0] == bos[0]).all()), f"all {len(ds)} sink-test sequences start with BOS; lengths {att.sum(1).tolist()}")
LAYERS, stats = sorted({0, 1, 2, 3, 4, 8, 16, 30, 31}), {}
def hook(name):
    def f(mod, inp):
        x = inp[0].float().abs().amax(-1); xm = x.masked_fill(~m, 0.0); med = torch.median(xm[m]); rest = xm[:, 1:][m[:, 1:]]
        stats[name] = dict(max=float(xm.max()), frac_seq_max_at_pos0=float((xm.argmax(-1) == 0).float().mean()), median_token_max=float(med),
                           median_seq_ratio=float((xm.max(-1).values / med).median()), nonbos_ge20x_median=float((rest > 20 * med).float().mean()))
    return f
hs = [getattr(model.model.layers[li].mlp, p).register_forward_pre_hook(hook(f"L{li}.{p}")) for li in LAYERS for p in ("gate_proj", "down_proj")]
h0 = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
for h in hs: h.remove()
stage("sink forward done")
print(f"  {'module':14}{'max|x|':>10}{'frac max@pos0':>15}{'median tok max':>16}{'median seq/median':>19}{'non-BOS >20x med':>18}")
for k, s in stats.items(): print(f"  {k:14}{s['max']:10.1f}{s['frac_seq_max_at_pos0']:15.2f}{s['median_token_max']:16.2f}{s['median_seq_ratio']:19.1f}{s['nonbos_ge20x_median']:18.3f}")
res["sink"] = stats
check(bool(torch.isfinite(h0.float()).all()), "final hidden states finite on a padded batch (pad rows included)")

data = sorted(json.load(open("data/test/ARC-Challenge.json")), key=lambda e: len(e["instruction"]))
pick = [data[0], data[len(data) // 3], data[2 * len(data) // 3], data[-1]]
pids = [encode_prompt(tok, build_prompt(e["instruction"], e.get("input", ""))) for e in pick]
print("== left-padded generation vs unpadded (the exact generate() path of the eval scripts)  prompt lengths:", [len(p) for p in pids])
def gen(batch, k=6):
    L = max(len(p) for p in batch); x = torch.full((len(batch), L), pad, dtype=torch.long); a = torch.zeros_like(x)
    for r, p in enumerate(batch): x[r, L - len(p):] = torch.tensor(p); a[r, L - len(p):] = 1
    o = model.generate(input_ids=x, attention_mask=a, max_new_tokens=k, do_sample=False, pad_token_id=pad, output_scores=True, return_dict_in_generate=True)
    return o.sequences[:, L:], o.scores[0].float()
bt, bs = gen(pids); diffs, am_ok, same = [], True, 0
for i, p in enumerate(pids):
    st, ss = gen([p]); d = float((ss[0] - bs[i]).abs().max()); diffs.append(d); am_ok &= int(ss[0].argmax()) == int(bs[i].argmax()); same += int(torch.equal(st[0], bt[i]))
    print(f"   {i}: single {tok.decode(st[0])!r} | padded batch {tok.decode(bt[i])!r} | max|dlogit| {d:.3f}")
check(am_ok and max(diffs) < 0.5, f"first-step argmax identical for all prompts, max |dlogit| {max(diffs):.3f} < 0.5 (bf16 noise); identical 6-token continuations {same}/4")
res["gen_max_dlogit"] = max(diffs); res["gen_identical_continuations"] = same
stage("generation check done")

print("== LL scoring: batched right-padded vs one-by-one")
def ll(batch):
    L = max(len(p) + len(c) for p, c in batch); x = torch.full((len(batch), L), pad, dtype=torch.long); a = torch.zeros_like(x)
    for r, (p, c) in enumerate(batch): s = p + c; x[r, :len(s)] = torch.tensor(s); a[r, :len(s)] = 1
    h = model.model(input_ids=x, attention_mask=a, use_cache=False).last_hidden_state; out = []
    for r, (p, c) in enumerate(batch):
        lp = F.log_softmax(model.lm_head(h[r, len(p) - 1:len(p) - 1 + len(c)]).float(), -1); out.append(float(lp.gather(-1, torch.tensor(c)[:, None]).mean()))
    return out
items, sizes = [], []
for p, e in zip(pids[:3], pick[:3]):
    cs = parse_choices(e["instruction"]); sizes.append(len(cs)); items += [(p, encode_choice(tok, c)) for c in cs]
allb = ll(items); one = [ll([it])[0] for it in items]; dmax = max(abs(a - b) for a, b in zip(allb, one)); o = 0; arg_ok = True
for n in sizes: arg_ok &= max(range(n), key=lambda j: allb[o + j]) == max(range(n), key=lambda j: one[o + j]); o += n
check(arg_ok and dmax < 0.1, f"{len(items)} choice sequences: argmax identical per example, max |d mean-logprob| {dmax:.4f} < 0.1"); res["ll_max_d"] = dmax
stage("LL check done")

print("== zero-initialised adapters on the REAL model")
state = MoEState(FixedTopKGate(4)); n = inject_moe_lora(model, state, N=16, r=8, alpha=16, dropout=0.05)
model.eval(); state.token_mask = att.bool()
h1 = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
check(n == 96 and sum(p.numel() for p in model.parameters() if p.requires_grad) == 238_026_752, "96 injection points, 238,026,752 trainable on the real model")
check(torch.equal(h0, h1), "zero-B adapters: hidden states bit-identical to the base model")
json.dump(res, open("results/realweights_cpu_llama31.json", "w"), indent=1)
print("\nS10a " + ("PASSED" if not bad else "FAILED:\n  " + "\n  ".join(bad)) + f"  ({time.time() - t0:.0f}s)"); sys.exit(1 if bad else 0)
