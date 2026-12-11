"""S11c: GPU memory/throughput probe on the REAL model. Worst case = 16 real training sequences padded to exactly 256 tokens."""
import gc, json, statistics as stat, sys, time
import torch
from common import ASSUMPTIONS, PAPER, load_tok, load_model, peak_gib, reset_peak, cuda_ok
from prompts import build_prompt
from data import SFTDataset, DynamicPadCollate, split_holdout
from tokpolicy import get_pad_id, encode_prompt
from moe_lora import MoEState, FixedTopKGate, inject_moe_lora
from gates import CAREGate
from rfa_gate import RFAGate, attach_base_norm_hooks

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 6
assert cuda_ok(), "CUDA not available: source env_llama_gpu.sh"
bad, res = [], {}
def check(c, m):
    print(("  ok   " if c else "  FAIL ") + m, flush=True)
    if not c: bad.append(m)
free, total = torch.cuda.mem_get_info(); res.update(total_gib=total / 2**30, free_gib_at_start=free / 2**30)
print(f"GPU {torch.cuda.get_device_name(0)} | free {free / 2**30:.2f} / total {total / 2**30:.2f} GiB")
check(total / 2**30 > 60, "device has > 60 GiB (the ~69.75 GiB MIG slice)")
tok = load_tok(); pad = get_pad_id(tok); model = load_model(); model.config.use_cache = False
state = MoEState(FixedTopKGate(PAPER["train_k"]))
inject_moe_lora(model, state, N=PAPER["N"], r=PAPER["r"], alpha=ASSUMPTIONS["lora_alpha"], dropout=PAPER["dropout"], router_std=ASSUMPTIONS["router_init_std"])
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=PAPER["lr"], betas=(0.9, ASSUMPTIONS["adam_beta2"]), weight_decay=ASSUMPTIONS["weight_decay"])
res["loaded_gib"] = torch.cuda.memory_allocated() / 2**30; print(f"loaded: {res['loaded_gib']:.2f} GiB (weights + adapters)")
tr, _ = split_holdout("data/train/commonsense_170k.json", 2000, 1234)
ds = SFTDataset(None, tok, max_len=256, examples=tr[:30000])
full = [it for it in ds.items if len(it[0]) == 256][:16]; assert len(full) == 16, "not enough 256-token examples"
b = {k: v.to("cuda") for k, v in DynamicPadCollate(pad)(full).items()}; assert tuple(b["input_ids"].shape) == (16, 256)

print(f"== training worst case 16x256, {STEPS} steps (AdamW fp32 adapters, clip 1.0, aux 0.01)")
model.train(); state.collect_aux = True; reset_peak(); times = []
for s in range(STEPS):
    t0 = time.time(); state.reset(); state.token_mask = b["attention_mask"].bool()
    out = model(**b); aux = state.aux_loss(); loss = out.loss + ASSUMPTIONS["aux_coef"] * aux; lm = out.loss.item()
    loss.backward(); gn = torch.nn.utils.clip_grad_norm_(params, ASSUMPTIONS["grad_clip"]); opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize(); times.append(time.time() - t0)
    print(f"   step {s + 1}: loss {lm:.3f} aux {float(aux):.3f} gn {float(gn):.2f} {times[-1]:.2f}s | peak alloc {peak_gib('alloc'):.1f} reserved {peak_gib('reserved'):.1f} GiB", flush=True)
pa, pr = peak_gib("alloc"), peak_gib("reserved"); step_s = stat.median(times[2:]) if len(times) > 3 else times[-1]
res.update(train_peak_alloc_gib=pa, train_peak_reserved_gib=pr, step_s_worst_case=step_s, projected_train_h_worst_case=step_s * 31578 / 3600)
check(bool(torch.isfinite(torch.tensor(lm))), f"last loss {lm:.3f} finite")
check(pr <= 66.0, f"training peak reserved {pr:.1f} GiB <= 66.0 (95% of the slice); a failure needs an APPROVED deviation (micro-batching/checkpointing), not a silent fix")
print(f"   median step {step_s:.2f}s -> {step_s * 31578 / 3600:.1f} h for 31,578 steps if EVERY batch were 16x256 (Qwen: ~0.63 s/step, 5.5 h actual; ~85% of batches pad to 256)")

del opt, out, loss, aux
for p in params: p.grad = None
gc.collect(); torch.cuda.empty_cache()
print("== eval path: 12,288-token forward (the --ll_tokens default), no grad, adapters + gates")
model.eval(); state.collect_aux = False; attach_base_norm_hooks(model)
ids, att = b["input_ids"].repeat(3, 1), b["attention_mask"].repeat(3, 1)
for name, gate in [("fixed4", FixedTopKGate(4)), ("care", CAREGate(0.8)), ("rfa_k8", RFAGate(0.5, ref_k=8)), ("rfa_k8_bypass", RFAGate(0.5, ref_k=8, bypass_kappa=0.25))]:
    torch.cuda.empty_cache(); reset_peak(); state.gate = gate; state.reset(); state.token_mask = att.bool(); torch.cuda.synchronize(); t0 = time.time()
    with torch.no_grad(): h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
    torch.cuda.synchronize(); res[f"eval_{name}_peak_gib"] = peak_gib("alloc"); res[f"eval_{name}_s"] = time.time() - t0
    check(bool(torch.isfinite(h.float()).all()) and peak_gib("alloc") <= 45, f"{name}: finite, peak {peak_gib('alloc'):.1f} GiB (<= 45), {time.time() - t0:.2f}s per 12,288 tokens")

print("== left-padded batch generation vs single (GPU bf16, the eval generate() path)")
data = sorted(json.load(open("data/test/ARC-Challenge.json")), key=lambda e: len(e["instruction"]))
pids = [encode_prompt(tok, build_prompt(e["instruction"], e.get("input", ""))) for e in (data[0], data[-1])]
model.config.use_cache = True; state.gate = FixedTopKGate(4); state.token_mask = None; state.collect_stats = False
def gen(batch):
    L = max(map(len, batch)); x = torch.full((len(batch), L), pad, dtype=torch.long); a = torch.zeros_like(x)
    for r, p in enumerate(batch): x[r, L - len(p):] = torch.tensor(p); a[r, L - len(p):] = 1
    o = model.generate(input_ids=x.cuda(), attention_mask=a.cuda(), max_new_tokens=4, do_sample=False, pad_token_id=pad, output_scores=True, return_dict_in_generate=True)
    return o.sequences[:, L:].cpu(), o.scores[0].float().cpu()
bt, bs = gen(pids); worst, am = 0.0, True
for i, p in enumerate(pids):
    one, sc = gen([p]); worst = max(worst, float((sc[0] - bs[i]).abs().max())); am &= int(sc[0].argmax()) == int(bs[i].argmax())
    print(f"   len {len(p):4d}: single {tok.decode(one[0])!r} | padded {tok.decode(bt[i])!r}")
check(am and worst < 1.0, f"first-step argmax identical, max |dlogit| {worst:.3f} < 1.0"); res["gen_max_dlogit"] = worst
res["failures"] = bad; json.dump(res, open("results/gpu_memprobe_llama31.json", "w"), indent=1)
print("\nS11c-probe " + ("PASSED" if not bad else "FAILED:\n  " + "\n  ".join(bad))); sys.exit(1 if bad else 0)
