"""usage: python scripts_llama/70_monitor.py <run> [qwen_val_jsonl]   (stdlib only; read-only)"""
import json, math, os, re, statistics as st, sys
run = sys.argv[1]; ref = sys.argv[2] if len(sys.argv) > 2 else None
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []
R, V, S, K = (jl(f"logs/train/{run}{s}.jsonl") for s in ("", ".val", ".spikes", ".skips"))
if not R: print("no training log yet"); sys.exit(0)
loss = [r["loss"] for r in R]; roll = [st.mean(loss[i - 20:i]) for i in range(20, len(loss) + 1)] or [st.mean(loss)]
cur, best, l = roll[-1], min(roll), R[-1]; flags = []
print(f"{run}: step {l['step']} (epoch {l['epoch']:.2f}) | loss(200-step) {cur:.4f} best {best:.4f} | gn {l['grad_norm']:.2f} (max last 200: {max(r['grad_norm'] for r in R[-20:]):.1f}) "
      f"| lr {l['lr']:.2e} | skipped {l['skipped']} | reserved {l['peak_reserved_gib']:.1f} GiB | ETA {l['eta_h']:.2f} h")
if any(not math.isfinite(x) for x in loss): flags.append("NON-FINITE loss in log")
if cur > 1.6 * best and cur > 0.15: flags.append(f"WATCHDOG-LIKE: 200-step loss {cur:.3f} > 1.6 x best {best:.3f}")
if l["skipped"] > 20: flags.append(f"{l['skipped']} skipped (non-finite) steps (Qwen seed 42: 6)")
rv = {r["step"]: r for r in jl(ref)} if ref else {}; vmin = float("inf")
print("held-out validation (last 12):")
for r in V[-12:]:
    q = rv.get(r["step"]); print(f"  step {r['step']:6d} val_loss {r['val_loss']:.4f} exact {r['val_exact']:.2f}" + (f" | Qwen s42 {q['val_loss']:.4f} {q['val_exact']:.2f}" if q else ""))
for r in V:
    if r["val_loss"] > 1.5 * vmin and r["val_loss"] > 0.2: flags.append(f"VAL DEGRADATION at step {r['step']}: {r['val_loss']:.3f} vs best {vmin:.3f}")
    vmin = min(vmin, r["val_loss"])
if S:
    pat = re.compile(r"layers\.(\d+)\.mlp\.(\w+)\.(A|B|router)$"); c = {}
    for s in S:
        m = pat.search(s["top"][0][0]) if s.get("top") else None
        if m: c[(m.group(3), int(m.group(1)))] = c.get((m.group(3), int(m.group(1))), 0) + 1
    print(f"grad-norm spikes (>5): {len(S)} | worst {max(s['gn_preclip'] for s in S):.0f} | top-1 (kind, layer): {sorted(c.items(), key=lambda x: -x[1])[:4]}")
    if len(S) > 200: flags.append(f"{len(S)} spike records (>5) so far")
if 2500 <= l["step"] <= 8000: print("NOTE: Qwen's unguarded v3 recipe degraded at ~3,540 and ~6,430; read the validation rows around these steps")
print("FLAGS: " + ("; ".join(flags) if flags else "none"))
