"""Convert multiple-choice datasets into the LLM-Adapters commonsense format used for training/eval, so the OOD shift is in CONTENT, not format.
Target schema (same as data/test/*.json): {instruction, input:"", output:"the correct answer is answerK", answer:"answerK"}.
Instruction template = the ARC/OBQA one:
  Please choose the correct answer to the question: {question}\n\nAnswer1: {c1} Answer2: {c2} ...\n\nAnswer format: answer1/answer2/...
The template is NOT trusted from memory: verify_against_real() parses a real file (data/test/ARC-Challenge.json) with the SAME constants,
rebuilds every instruction and requires byte-exact equality. If it fails, edit the constants below."""
import hashlib, json, random, re

PREFIX = "Please choose the correct answer to the question: "
Q_SEP = "\n\n"
CHOICE_LINE = "Answer{i}: "
CHOICE_SEP = " "      # REAL ARC files put all choices on ONE line separated by a single space (verified against a pasted real instruction)
FMT_SEP = "\n\n"
FMT_PREFIX = "Answer format: "

FAR_MMLU = ["abstract_algebra", "college_mathematics", "formal_logic", "professional_law", "jurisprudence", "international_law",
            "econometrics", "college_computer_science", "machine_learning", "professional_accounting"]   # formal/technical, far from commonsense & grade-school science

def clean_choice(c): return re.sub(r"\s+", " ", str(c)).strip()

def build_instruction(question, choices):
    k = len(choices)
    body = CHOICE_SEP.join(CHOICE_LINE.format(i=i + 1) + clean_choice(c) for i, c in enumerate(choices))
    return PREFIX + str(question).strip() + Q_SEP + body + FMT_SEP + FMT_PREFIX + "/".join(f"answer{i + 1}" for i in range(k))

def parse_instruction(instr):
    """Inverse of build_instruction -> (question, [choices]); raises ValueError if the skeleton differs."""
    pat = re.compile("^" + re.escape(PREFIX) + r"(?P<q>.*?)" + re.escape(Q_SEP) + re.escape(CHOICE_LINE.format(i=1)) + r"(?P<rest>.*?)"
                     + re.escape(FMT_SEP) + re.escape(FMT_PREFIX) + r"(?P<fmt>[^\n]*)$", re.S)
    m = pat.match(instr)
    if not m: raise ValueError("instruction does not match template skeleton")
    parts = re.split(re.escape(CHOICE_SEP) + r"Answer\d+: ", m.group("rest"))
    return m.group("q"), [parts[0]] + parts[1:]

def to_example(question, choices, answer_idx):
    k = len(choices); assert 0 <= answer_idx < k and k >= 2
    return dict(instruction=build_instruction(question, choices), input="", output=f"the correct answer is answer{answer_idx + 1}", answer=f"answer{answer_idx + 1}")

def verify_against_real(path, max_n=None):
    """Round-trip every example of a real LLM-Adapters file through parse -> build. Returns (n_checked, n_fail, first_failure)."""
    data = json.load(open(path)); data = data[:max_n] if max_n else data; fail, first = 0, None
    for ex in data:
        try:
            q, ch = parse_instruction(ex["instruction"]); ok = build_instruction(q, ch) == ex["instruction"]
        except ValueError: ok = False
        if not ok:
            fail += 1; first = first or ex["instruction"]
    return len(data), fail, first

def convert_rows(rows, groups=None, per_group=100, seed=0, max_choices=5, shuffle=False, len_fn=None, max_tokens=None):
    """rows: dicts with question, choices, answer_idx, group, uid. Subject-balanced seeded sample. Returns (examples, report)."""
    rng = random.Random(seed); by = {}
    for r in rows:
        if groups is None or r["group"] in groups: by.setdefault(r["group"], []).append(r)
    ex_out, rep = [], dict(dropped_choices=0, dropped_len=0, per_group={}, dropped_len_by_group={})
    for g in sorted(by):
        rs = by[g][:]; rng.shuffle(rs); kept = 0
        for r in rs:
            if kept >= per_group: break
            ch = [clean_choice(c) for c in r["choices"]]; a = int(r["answer_idx"])
            if len(ch) > max_choices or len(ch) < 2 or len(set(ch)) < len(ch) or any(not c for c in ch): rep["dropped_choices"] += 1; continue
            if shuffle:
                perm = list(range(len(ch))); rng.shuffle(perm); ch = [ch[i] for i in perm]; a = perm.index(a)
            e = to_example(r["question"], ch, a)
            if len_fn is not None and max_tokens is not None and len_fn(e) > max_tokens:
                rep["dropped_len"] += 1; rep["dropped_len_by_group"][g] = rep["dropped_len_by_group"].get(g, 0) + 1; continue
            e["source"] = r["uid"]; e["group"] = g; ex_out.append(e); kept += 1
        rep["per_group"][g] = kept
    rng.shuffle(ex_out)
    return ex_out, rep

def answer_position_counts(examples):
    c = {}
    for e in examples: c[e["answer"]] = c.get(e["answer"], 0) + 1
    return dict(sorted(c.items()))

def sha256_json(obj): return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()

def load_source(name, local=None):
    """Returns rows [dict(question, choices, answer_idx, group, uid)] and a dataset description."""
    if name == "local":
        d = json.load(open(local)) if local.endswith(".json") else [json.loads(l) for l in open(local) if l.strip()]
        return [dict(question=x["question"], choices=x["choices"], answer_idx=x["answer_idx"], group=x.get("group", "local"), uid=f"local:{i}")
                for i, x in enumerate(d)], dict(name="local", path=local)
    from datasets import load_dataset
    if name == "mmlu":
        ds = load_dataset("cais/mmlu", "all", split="test")
        return [dict(question=x["question"], choices=x["choices"], answer_idx=int(x["answer"]), group=x["subject"], uid=f"mmlu:{x['subject']}:{i}")
                for i, x in enumerate(ds)], dict(name="cais/mmlu", config="all", split="test", n_rows=len(ds))
    if name == "truthfulqa":
        try: ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation")
        except Exception: ds = load_dataset("truthful_qa", "multiple_choice", split="validation")
        return [dict(question=x["question"], choices=x["mc1_targets"]["choices"], answer_idx=list(x["mc1_targets"]["labels"]).index(1),
                     group="truthfulqa", uid=f"truthfulqa:{i}") for i, x in enumerate(ds)], dict(name="truthful_qa", config="multiple_choice", split="validation", n_rows=len(ds))
    raise ValueError(name)
