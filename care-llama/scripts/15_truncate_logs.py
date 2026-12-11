import json, os, shutil
RUN, KEEP, ARCH = "moe_fixed4_s42", 3000, "results/failed_v3_warmup3pct_step3540"
os.makedirs(ARCH, exist_ok=True)
for f in (f"logs/train/{RUN}.jsonl", f"logs/train/{RUN}.spikes.jsonl"):
    if not os.path.exists(f): continue
    shutil.copy(f, os.path.join(ARCH, os.path.basename(f)))
    rows = [json.loads(l) for l in open(f) if l.strip()]
    keep = [r for r in rows if r["step"] <= KEEP]
    with open(f, "w") as o:
        for r in keep: o.write(json.dumps(r) + "\n")
    print(f, len(rows), "->", len(keep))
