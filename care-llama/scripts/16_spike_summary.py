import collections, glob, json, os, re
NL = int(os.environ.get("CARE_NUM_LAYERS", "28"))   # 28 = Qwen2.5-7B, 32 = LLaMA-3.1-8B

files = sorted(f for f in glob.glob("results/**/*spikes*.jsonl", recursive=True) + glob.glob("logs/train/*spikes*.jsonl")
               if not f.endswith(".original"))
print("files:", *files, sep="\n  ")
seen, recs = set(), []
for f in files:
    for line in open(f):
        if not line.strip(): continue
        r = json.loads(line)
        key = (r["step"], round(r["gn_preclip"], 3), tuple(r["batch_idx"]))
        if key not in seen:
            seen.add(key); recs.append(r)
print("unique spike records:", len(recs))

pat = re.compile(r"layers\.(\d+)\.mlp\.(\w+)\.(A|B|router)$")
def band(l): return "L0-4" if l <= 4 else (f"L5-{NL - 6}" if l <= NL - 6 else f"L{NL - 5}-{NL - 1}")

def summarize(rs, label):
    kind, lband, proj = collections.Counter(), collections.Counter(), collections.Counter()
    router_top6 = 0
    for r in rs:
        parsed = [(pat.search(n), s) for n, s in r["top"]]
        parsed = [(m, s) for m, s in parsed if m]
        if not parsed: continue
        m = parsed[0][0]
        kind[m.group(3)] += 1; lband[band(int(m.group(1)))] += 1; proj[m.group(2)] += 1
        router_top6 += any(mm.group(3) == "router" for mm, _ in parsed)
    print(f"\n[{label}] n={len(rs)}")
    print("  top-1 parameter kind :", dict(kind))
    print("  top-1 layer band     :", dict(lband))
    print("  top-1 projection     :", dict(proj))
    print(f"  a router is in the top-6 for {100 * router_top6 / max(1, len(rs)):.0f}% of records")

summarize(recs, "all spikes (pre-clip gn > 5)")
summarize([r for r in recs if r["gn_preclip"] > 50], "large spikes (gn > 50)")
cnt = collections.Counter(i for r in recs for i in r["batch_idx"])
rep = [(i, c) for i, c in cnt.most_common(10) if c >= 3]
print("\ntraining-example indices appearing in >= 3 distinct spike batches:", rep if rep else "none")