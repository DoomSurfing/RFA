"""Token statistics under the ACTIVE tokenizer + BOS policy (env-driven) -> results/tokstats_<CARE_TAG>.json"""
import json, os
import numpy as np
from common import MODEL_NAME, MODEL_TAG, load_tok
from prompts import TASKS, build_prompt, parse_choices
from tokpolicy import bos_ids, encode_prompts, encode_choice, get_eos_id

tok = load_tok(); eos = get_eos_id(tok); _c = {}
def ntok(s):
    if s not in _c: _c[s] = len(encode_choice(tok, s))
    return _c[s]
def prompts(data): return [build_prompt(e["instruction"], e.get("input", "")) for e in data]

def describe(data):
    chs = [parse_choices(e["instruction"]) for e in data]
    pf = sum(c is None for c in chs)
    gb = sum(1 for e, c in zip(data, chs) if c is not None and e["answer"] not in c)
    pl = np.array([len(x) for x in encode_prompts(tok, prompts(data))])
    al = np.array([ntok(e["answer"]) for e in data]); full = pl + al + 1
    r = dict(n=len(data), parse_fail=pf, gold_not_in_choices=gb, avg=round(float(pl.mean()), 1), p95=float(np.percentile(pl, 95)),
             max=int(pl.max()), max_answer_tok=int(al.max()), full_gt256=int((full > 256).sum()))
    if pf == 0:
        r["max_choice_tok"] = int(max(ntok(x) for c in chs for x in c))
        r["ll_tokens"] = int(sum(int(p) * len(c) + sum(ntok(x) for x in c) for p, c in zip(pl, chs)))   # tokens fed to the LL-scoring pass
    return r, pl, full

out = dict(model=MODEL_NAME, tag=MODEL_TAG, bos=bos_ids(tok), eos=eos, tasks={}, len_id_pooled=[])
print(f"tokenizer: {MODEL_NAME} | bos={out['bos']} eos={eos}")
for t, stem in TASKS.items():
    r, pl, _ = describe(json.load(open(f"data/test/{stem}.json"))); out["tasks"][t] = r; out["len_id_pooled"] += pl.tolist(); print(f"{t:14}", r)
r, pl, _ = describe(json.load(open("data/val_ood.json"))); out["ood"] = r; out["len_ood"] = pl.tolist(); print(f"{'ood':14}", r)
r, pl, full = describe(json.load(open("data/train/commonsense_170k.json"))); r.pop("ll_tokens", None)
r["frac_full_ge256"] = float((full >= 256).mean()); r["p_batch16_at_256"] = float(1 - (1 - r["frac_full_ge256"]) ** 16)   # P(a batch of 16 pads to 256)
out["train"] = r; print(f"{'train':14}", r)
os.makedirs("results", exist_ok=True); json.dump(out, open(f"results/tokstats_{MODEL_TAG}.json", "w"))
