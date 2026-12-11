import csv, glob, json, os, re, statistics as st, time
from common import RUN_PREFIX

OUT = "results/overnight_summary"
os.makedirs(OUT, exist_ok=True)
ts = time.strftime("%Y%m%d_%H%M%S")
TASKS = ["boolq", "piqa", "social_iqa", "hellaswag", "winogrande", "arc_easy", "arc_challenge", "openbookqa"]

data = {}
for f in glob.glob(f"results/{RUN_PREFIX}_s*/*.json"):
    b = os.path.basename(f)
    if b.endswith(".preds.json"):
        continue
    m = re.search(r"results/" + re.escape(RUN_PREFIX) + r"_s(\d+)/", f)
    if not m:
        continue
    try:
        d = json.load(open(f))
    except Exception:
        continue
    if isinstance(d, dict) and "tasks" in d:
        data[(int(m.group(1)), b[:-5])] = d

def ms(v):
    return st.mean(v), (st.stdev(v) if len(v) > 1 else float("nan"))

rows = [["seed", "tag", "scoring", "task", "acc", "mean_k"]]
for (seed, tag), d in sorted(data.items()):
    for sc in ("ll", "gen"):
        for t in TASKS:
            r = d["tasks"].get(t)
            if r and f"acc_{sc}" in r:
                rows.append([seed, tag, sc, t, round(r[f"acc_{sc}"], 3), round(r["mean_k"], 4) if (sc == "ll" and "mean_k" in r) else ""])
        if f"avg_{sc}" in d:
            rows.append([seed, tag, sc, "AVERAGE", round(d[f"avg_{sc}"], 3), ""])

for name in (f"per_seed_{ts}.csv", "per_seed_latest.csv"):
    with open(os.path.join(OUT, name), "w", newline="") as fh:
        csv.writer(fh).writerows(rows)

seeds = sorted({s for s, _ in data})
lines = [f"generated {ts} | seeds with any result: {seeds}"]
for sc in ("ll", "gen"):
    tag = "fixed4"
    have = [s for s in seeds if (s, tag) in data and f"avg_{sc}" in data[(s, tag)]]
    if not have:
        continue
    lines.append(f"\n== {tag} / {sc.upper()} scoring / seeds {have} (mean +- sample std) ==")
    for t in TASKS + ["AVERAGE"]:
        v = [data[(s, tag)]["tasks"][t][f"acc_{sc}"] if t != "AVERAGE" else data[(s, tag)][f"avg_{sc}"] for s in have]
        m, sd = ms(v)
        lines.append(f"{t:14} {m:6.2f} +- {sd:4.2f}   {[round(x, 2) for x in v]}")

lines.append("\n== fixed-k frontier, LL average ==")
tags = sorted({t for _, t in data if re.fullmatch(r"fixed\d+", t)}, key=lambda t: int(t[5:]))
for tag in tags:
    by = {s: round(data[(s, tag)]["avg_ll"], 2) for s in seeds if (s, tag) in data and "avg_ll" in data[(s, tag)]}
    if by:
        m, sd = ms(list(by.values()))
        lines.append(f"{tag:8} n={len(by)}  {m:6.2f} +- {sd:4.2f}   by seed {by}")

txt = "\n".join(lines)
for name in (f"summary_{ts}.txt", "summary_latest.txt"):
    open(os.path.join(OUT, name), "w").write(txt + "\n")
print(txt)
