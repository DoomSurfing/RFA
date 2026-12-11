import json, random
from common import MODEL_NAME, load_tok
from data import SFTDataset
from prompts import build_prompt
from tokpolicy import encode_prompt, get_pad_id, get_eos_id, bos_ids

tok = load_tok()
print(MODEL_NAME, "bos", bos_ids(tok), "eos", get_eos_id(tok), "pad", get_pad_id(tok))
for f in ["data/test/ARC-Challenge.json", "data/test/boolq.json", "data/val_ood.json", "data/val_holdout.json"]:
    ex = random.Random(0).sample(json.load(open(f)), 100)
    ds = SFTDataset(None, tok, max_len=1024, examples=ex)
    ok_ep = ok_t = ok_f = 0
    for e, (ids, lab) in zip(ex, ds.items):
        p = ids[:next(i for i, l in enumerate(lab) if l != -100)]
        s = build_prompt(e["instruction"], e.get("input", ""))
        ok_ep += p == encode_prompt(tok, s)
        ok_t += p == tok(s, add_special_tokens=True).input_ids
        ok_f += p == tok(s, add_special_tokens=False).input_ids
    print(f"{f:32} SFT==encode_prompt: {ok_ep}/100 | ==add_special=True: {ok_t}/100 | ==False: {ok_f}/100 | first ids {ds.items[0][0][:3]}")
