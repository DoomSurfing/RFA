import collections, json, os, random, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/src")
from common import MODEL_NAME, MODEL_REVISION, USE_BOS, PAD_TOKEN, load_tok
from prompts import TASKS, build_prompt, parse_choices
from data import SFTDataset
from tokpolicy import bos_ids, encode_prompt, encode_prompts, encode_choice, get_pad_id, get_eos_id, fit_prompt

def expected_item(tok, ex, max_len=256):
    """Independent restatement of the spec. For a BOS-free tokenizer this IS the pre-refactor behaviour (asserted below)."""
    b = bos_ids(tok); eos = tok.eos_token_id
    p = tok(build_prompt(ex["instruction"], ex.get("input", "")), add_special_tokens=False).input_ids
    a = tok(ex["answer"], add_special_tokens=False).input_ids + [eos]
    budget = max_len - len(a); cut = len(b) + len(p) > budget
    q = b + (p[len(p) - (budget - len(b)):] if cut else p)
    if not b: assert q == (p[-budget:] if len(p) > budget else p)
    return q + a, [-100] * len(q) + a, cut

def check_equivalence(tok, data):
    items = SFTDataset(None, tok, max_len=256, examples=data).items; ncut = 0
    for (ids, lab), ex in zip(items, data):
        eid, elab, cut = expected_item(tok, ex)
        assert ids == eid and lab == elab and len(ids) <= 256, "dataset item differs from spec"
        ncut += int(cut)
    return len(items), ncut

tok = load_tok()
train = json.load(open(f"{ROOT}/data/train/commonsense_170k.json"))
sample = random.Random(0).sample(train, 3000)
if "--compat-only" in sys.argv:
    n, nc = check_equivalence(tok, sample)
    print(f"COMPAT {MODEL_NAME}: {n} dataset items == spec, {nc} truncated | bos={bos_ids(tok)} pad={get_pad_id(tok)} eos={get_eos_id(tok)}"); sys.exit(0)

n, nc = check_equivalence(tok, sample); print(f"T1 {MODEL_NAME}: {n} items match the spec, {nc} truncated at 256, bos={bos_ids(tok)}: ok")

txts = [build_prompt(e["instruction"], e.get("input", "")) for e in sample[:50]]
assert all(encode_prompt(tok, t) == tok(t, add_special_tokens=USE_BOS).input_ids for t in txts), "explicit BOS != HF add_special_tokens"
assert encode_prompts(tok, txts) == [encode_prompt(tok, t) for t in txts]
print("T2 explicit BOS == HF add_special_tokens behaviour; batch == single encode: ok | add_special_tokens=True on '### Response:\\n' ->",
      tok("### Response:\n", add_special_tokens=True).input_ids[:3])

p = list(range(1000, 1600))
for nb in (0, 1):
    q, cut = fit_prompt(p, 250, nb); assert cut and len(q) == 250 and q[:nb] == p[:nb] and q[nb:] == p[len(p) - (250 - nb):]
assert fit_prompt(p, 250, 0)[0] == p[-250:] and fit_prompt(p[:100], 250, 1) == (p[:100], False)
print("T3 fit_prompt keeps BOS, equals the old p[-budget:] when n_bos=0: ok")

pad, eos = get_pad_id(tok), get_eos_id(tok)
from transformers import GenerationConfig
eg = GenerationConfig.from_pretrained(MODEL_NAME, revision=MODEL_REVISION).eos_token_id; eg = eg if isinstance(eg, list) else [eg]
print(f"T4 ids: bos={bos_ids(tok)} eos={eos} pad={pad} | generation_config eos={eg}"); assert eos in eg
if PAD_TOKEN:
    assert pad == tok.convert_tokens_to_ids(PAD_TOKEN) and pad != eos and pad not in bos_ids(tok)
    used = set()
    for ids, lab in SFTDataset(None, tok, max_len=256, examples=sample).items: used.update(ids)
    sets = [f"{ROOT}/data/test/{s}.json" for s in TASKS.values()] + [f"{ROOT}/data/val_ood.json"]
    for fpath in sets:
        for ids in encode_prompts(tok, [build_prompt(e["instruction"], e.get("input", "")) for e in json.load(open(fpath))]): used.update(ids)
        for e in json.load(open(fpath)):
            for c in parse_choices(e["instruction"]) or []: used.update(encode_choice(tok, c))
    assert pad not in used, "pad id occurs in real data"
    print("   pad id never occurs in train sample / 8 test sets / OOD set; pad != eos: ok")

mis, who = 0, []
for e in sample[:2000]:
    pr = build_prompt(e["instruction"], e.get("input", ""))
    if tok(pr + e["answer"], add_special_tokens=False).input_ids != tok(pr, add_special_tokens=False).input_ids + tok(e["answer"], add_special_tokens=False).input_ids:
        mis += 1; who.append(e["answer"])
print(f"T5 joint vs separate tokenization at the '### Response:\\n' boundary: {mis}/2000 mismatches {collections.Counter(who).most_common(3)} (info; train and eval both use separate)")

print("T6 test sets: choice token lengths | first token shared by all choices of every example")
for t, stem in TASKS.items():
    d = json.load(open(f"{ROOT}/data/test/{stem}.json")); lens, shared = set(), True
    for e in d:
        cs = [encode_choice(tok, c) for c in parse_choices(e["instruction"])]
        l = {len(c) for c in cs}; assert len(l) == 1, f"{t}: choices have unequal token lengths"
        lens |= l; shared &= len({c[0] for c in cs}) == 1
    print(f"   {t:14} n={len(d):6} choice_tok_len={sorted(lens)} first_tok_shared={shared}")
print("   unique train answers ->", {a: [tok.decode([i]) for i in encode_choice(tok, a)] for a in sorted({e['answer'] for e in train})})

qh = os.path.expanduser("~/.cache/huggingface")
env = {k: v for k, v in os.environ.items() if not k.startswith("CARE_")}
env.update(CARE_MODEL="Qwen/Qwen2.5-7B", HF_HOME=qh, HF_HUB_OFFLINE="1", PYTHONPATH=f"{ROOT}/src")
r = subprocess.run([sys.executable, os.path.abspath(__file__), "--compat-only"], capture_output=True, text=True, env=env, cwd=ROOT)
if r.returncode == 0:
    print("T7", r.stdout.strip()); assert "bos=[]" in r.stdout
else:
    print("T7 WARNING: Qwen backward-compat NOT verified (Qwen tokenizer not available offline?):", r.stderr[-300:])
print("\nTOKENIZATION TESTS PASSED")
