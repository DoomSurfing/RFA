"""Build the OOD evaluation set in LLM-Adapters format (CPU only; needs `datasets` + internet once, or --source local).
  PYTHONPATH=src:src_dev python scripts_dev/25_make_ood.py --source mmlu --subjects far --per_subject 100 --out data/val_ood.json
  PYTHONPATH=src:src_dev python scripts_dev/25_make_ood.py --source truthfulqa --out data/val_ood_truthfulqa.json
Writes <out> and <out minus .json>.manifest.json (dataset, seed, filters, counts, answer-position histogram, token stats, sha256)."""
import argparse, json, os, statistics as st
from ood_convert import (FAR_MMLU, convert_rows, load_source, verify_against_real, answer_position_counts, sha256_json)
from prompts import build_prompt, parse_choices

ap = argparse.ArgumentParser()
ap.add_argument("--source", required=True, choices=["mmlu", "truthfulqa", "local"]); ap.add_argument("--local", default=None)
ap.add_argument("--subjects", nargs="*", default=["far"], help="'far' preset | 'all' | explicit MMLU subject names")
ap.add_argument("--per_subject", type=int, default=100); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max_choices", type=int, default=5, help="training data had <=5 choices")
ap.add_argument("--shuffle_choices", choices=["auto", "yes", "no"], default="auto", help="auto = yes for truthfulqa (its correct answer is listed first)")
ap.add_argument("--max_prompt_tokens", type=int, default=768); ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-7B")
ap.add_argument("--verify_against", default="data/test/ARC-Challenge.json"); ap.add_argument("--skip_verify", action="store_true", help="DO NOT USE: a mismatch means a format shift is leaking into the OOD set")
ap.add_argument("--verify_tol", type=float, default=0.005, help="max fraction of real examples allowed to differ (odd characters)")
ap.add_argument("--out", default="data/val_ood.json")
args = ap.parse_args()

if not args.skip_verify:
    assert os.path.exists(args.verify_against), f"{args.verify_against} missing: cannot verify the template (use --skip_verify only knowingly)"
    n, bad, first = verify_against_real(args.verify_against)
    print(f"[verify] template round-trip on {args.verify_against}: {n - bad}/{n} byte-exact")
    if bad / max(1, n) > args.verify_tol: raise SystemExit(f"TEMPLATE MISMATCH on {bad} examples. First real instruction:\n{first!r}\nEdit the constants in src_dev/ood_convert.py.")

rows, desc = load_source(args.source, args.local)
groups = None if args.source != "mmlu" or args.subjects == ["all"] else (FAR_MMLU if args.subjects == ["far"] else args.subjects)
shuffle = args.shuffle_choices == "yes" or (args.shuffle_choices == "auto" and args.source == "truthfulqa")
len_fn = None
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    len_fn = lambda e: len(tok(build_prompt(e["instruction"], e["input"]), add_special_tokens=False).input_ids)
except Exception as ex:
    print(f"[warn] tokenizer unavailable ({type(ex).__name__}); NO token-length filter applied")
exs, rep = convert_rows(rows, groups, args.per_subject, args.seed, args.max_choices, shuffle, len_fn, args.max_prompt_tokens if len_fn else None)

# the same preflight checks the real test files pass
for e in exs:
    ch = parse_choices(e["instruction"]); assert ch is not None and e["answer"] in ch, e["instruction"][:120]
lens = [len_fn(e) for e in exs] if len_fn else []
man = dict(source=desc, args=vars(args), groups=groups, shuffled=shuffle, n=len(exs), per_group=rep["per_group"], dropped_choices=rep["dropped_choices"],
           dropped_len=rep["dropped_len"], dropped_len_by_group=rep["dropped_len_by_group"], answer_positions=answer_position_counts(exs),
           token_len=dict(avg=st.mean(lens), p95=sorted(lens)[int(.95 * len(lens))], max=max(lens)) if lens else None, sha256=sha256_json(exs))
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
json.dump(exs, open(args.out, "w"), indent=1); json.dump(man, open(args.out[:-5] + ".manifest.json", "w"), indent=1)
print(f"wrote {len(exs)} examples -> {args.out}\nanswer positions: {man['answer_positions']}\nper group: {rep['per_group']}")
print(f"dropped: choices {rep['dropped_choices']}, too long {rep['dropped_len']}")
if man["token_len"]:
    print(f"OOD prompt tokens: avg {man['token_len']['avg']:.1f} p95 {man['token_len']['p95']} max {man['token_len']['max']}")
    if os.path.exists("results/preflight.json"):
        P = json.load(open("results/preflight.json")); ids = [(P[t]["n"], P[t]["avg"]) for t in P if t != "train"]
        print(f"ID test prompt tokens (pooled mean): {sum(n * a for n, a in ids) / sum(n for n, _ in ids):.1f}  <- length is a confound; 24_uq_report adds a prompt-length baseline")
