import json, os, shutil, sys
apply = "--apply" in sys.argv
RUN = "moe_fixed4_s42"
FILES = [f"logs/train/{RUN}.jsonl", f"logs/train/{RUN}.spikes.jsonl"]
ARCH = "results/failed_v2_warmup100"

def segments(rows):
    segs, cur, prev = [], [], None
    for r in rows:
        if prev is not None and r["step"] <= prev:      # step went backwards => a new run started
            segs.append(cur); cur = []
        cur.append(r); prev = r["step"]
    if cur: segs.append(cur)
    return segs

for path in FILES:
    if not os.path.exists(path): print("missing:", path); continue
    rows = [json.loads(l) for l in open(path) if l.strip()]
    segs = segments(rows)
    print(f"\n{path}: {len(rows)} rows, {len(segs)} segment(s)")
    for i, s in enumerate(segs): print(f"  seg{i}: steps {s[0]['step']}..{s[-1]['step']}  n={len(s)}")
    if apply and len(segs) > 1:
        os.makedirs(ARCH, exist_ok=True)
        shutil.copy(path, os.path.join(ARCH, os.path.basename(path) + ".original"))
        for i, s in enumerate(segs[:-1]):
            with open(os.path.join(ARCH, os.path.basename(path).replace(".jsonl", f".seg{i}.jsonl")), "w") as f:
                for r in s: f.write(json.dumps(r) + "\n")
        with open(path, "w") as f:
            for r in segs[-1]: f.write(json.dumps(r) + "\n")
        print("  applied: earlier segments archived, live file now holds the last segment only")
