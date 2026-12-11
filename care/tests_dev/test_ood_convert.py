import json, os, random, subprocess, sys, tempfile
from ood_convert import *
from prompts import parse_choices
tmp = tempfile.mkdtemp()

REAL = ('Please choose the correct answer to the question: An astronomer observes that a planet rotates faster after a meteorite impact. Which is the most likely effect of this increase in rotation?\n\nAnswer1: Planetary density will decrease. Answer2: Planetary years will become longer. Answer3: Planetary days will become shorter. Answer4: Planetary gravity will become stronger.\n\nAnswer format: answer1/answer2/answer3/answer4')
q_, ch_ = parse_instruction(REAL); assert build_instruction(q_, ch_) == REAL and len(ch_) == 4 and ch_[2] == "Planetary days will become shorter."
assert "\nAnswer2:" not in build_instruction("q?", ["a", "b"]) and "a Answer2: b" in build_instruction("q?", ["a", "b"])
print("T0 REGRESSION: a real ARC-Challenge instruction round-trips byte-exactly (choices on ONE line, space separated): ok")

# T1 build/parse round trip, incl. multi-line question and whitespace-messy choices
q = "Line one of a long legal question.\nSecond line, with 'quotes' and a colon: ok?"
ex = to_example(q, ["  alpha\nbeta ", "gamma", "delta", "epsilon"], 2)
assert ex["answer"] == "answer3" and ex["output"] == "the correct answer is answer3" and ex["input"] == ""
assert parse_choices(ex["instruction"]) == ["answer1", "answer2", "answer3", "answer4"]
q2, ch2 = parse_instruction(ex["instruction"]); assert q2 == q and ch2 == ["alpha beta", "gamma", "delta", "epsilon"]
assert build_instruction(q2, ch2) == ex["instruction"]
assert ex["instruction"].startswith("Please choose the correct answer to the question: ") and ex["instruction"].endswith("Answer format: answer1/answer2/answer3/answer4")
print("T1 build/parse round trip (multi-line question, messy choices), schema and Answer-format line: ok")

# T2 verify_against_real catches template drift, accepts an exact file
real = [to_example(f"question {i}?", [f"c{j}" for j in range(4)], i % 4) for i in range(30)]
p = os.path.join(tmp, "arc.json"); json.dump(real, open(p, "w")); assert verify_against_real(p)[:2] == (30, 0)
bad = [dict(e, instruction=e["instruction"].replace("Answer1: ", "Answer 1: ")) for e in real]; p2 = os.path.join(tmp, "bad.json"); json.dump(bad, open(p2, "w"))
n, f, first = verify_against_real(p2); assert (n, f) == (30, 30) and first
print("T2 template verification: exact file passes, drifted file rejected: ok")

# T3 convert_rows: balance, determinism, filters, shuffle, position leak
rows = [dict(question=f"q{i}", choices=[f"a{i}", f"b{i}", f"c{i}", f"d{i}"], answer_idx=0, group=g, uid=f"{g}:{i}") for g in ("x", "y", "z") for i in range(50)]
a, ra = convert_rows(rows, ["x", "y"], per_group=20, seed=1); b, _ = convert_rows(rows, ["x", "y"], per_group=20, seed=1)
assert a == b and len(a) == 40 and ra["per_group"] == {"x": 20, "y": 20} and all(e["group"] in "xy" for e in a)
assert convert_rows(rows, ["x"], 20, seed=2)[0] != convert_rows(rows, ["x"], 20, seed=1)[0]
assert set(answer_position_counts(a)) == {"answer1"}                                   # unshuffled: correct is always first (TruthfulQA-like)
s, _ = convert_rows(rows, ["x", "y", "z"], 50, seed=1, shuffle=True); pc = answer_position_counts(s)
assert len(pc) == 4 and all(0.15 < v / len(s) < 0.35 for v in pc.values()), pc          # shuffle removes the position leak
for e in s:                                                                              # label still points at the right text
    q_, ch = parse_instruction(e["instruction"]); assert ch[int(e["answer"][6:]) - 1].startswith("a")
many = [dict(rows[0], choices=[f"c{i}" for i in range(9)], uid="m")] + [dict(rows[1], choices=["same", "same", "b", "c"], uid="d")] + rows[2:5]
out, rp = convert_rows(many, None, 10, max_choices=5); assert rp["dropped_choices"] == 2 and len(out) == 3
out, rp = convert_rows(rows, None, 50, len_fn=lambda e: 900 if "q7?" in e["instruction"] or e["instruction"].find("q7\n") > 0 else 10, max_tokens=100)
assert rp["dropped_len"] == 3 and len(out) == 150 - 3
print("T3 convert_rows: seeded determinism, subject balance, choice/length filters, shuffle fixes position leak and keeps labels correct: ok")

# T4 CLI end to end with --source local (no network, no tokenizer download)
src = os.path.join(tmp, "src.json"); json.dump([dict(question=f"What is {i}+{i}?", choices=[str(2 * i), str(2 * i + 1), "no", "x"], answer_idx=0, group="math" if i % 2 else "logic") for i in range(40)], open(src, "w"))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # absolute: the preflight runs tests from the project root, not tests_dev/
out = os.path.join(tmp, "val_ood.json"); env = dict(os.environ, PYTHONPATH=os.pathsep.join([f"{ROOT}/src", f"{ROOT}/src_dev"]), HF_HUB_OFFLINE="1")
r = subprocess.run([sys.executable, f"{ROOT}/scripts_dev/25_make_ood.py", "--source", "local", "--local", src, "--per_subject", "10", "--shuffle_choices", "yes",
                    "--verify_against", p, "--out", out, "--tokenizer", "/nonexistent"], capture_output=True, text=True, env=env)
assert r.returncode == 0, r.stderr[-800:]
d = json.load(open(out)); m = json.load(open(out[:-5] + ".manifest.json"))
assert len(d) == 20 and m["n"] == 20 and m["sha256"] == sha256_json(d) and m["shuffled"] is True and set(m["per_group"]) == {"math", "logic"}
assert all(parse_choices(e["instruction"]) and e["answer"] in parse_choices(e["instruction"]) for e in d)
r2 = subprocess.run([sys.executable, f"{ROOT}/scripts_dev/25_make_ood.py", "--source", "local", "--local", src, "--verify_against", p2, "--out", out], capture_output=True, text=True, env=env)
assert r2.returncode != 0 and "TEMPLATE MISMATCH" in (r2.stdout + r2.stderr)
print("T4 CLI: writes val_ood.json + manifest (sha256 matches), preflight checks pass, template mismatch aborts: ok")
print("\nALL OOD-CONVERTER TESTS PASSED")
