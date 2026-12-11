"""Fail-safe Weights & Biases wrapper: if W&B is off, missing, not logged in, or the network is down, every call is a silent no-op
and the evaluation job continues. Enable per script with --wandb (the master script passes it by default; WANDB=0 turns it off)."""
import os

class WB:
    def __init__(self, run=None): self.run = run; self.enabled = run is not None
    def log(self, d, step=None):
        if self.enabled:
            try: self.run.log({k: v for k, v in d.items() if v is not None}, step=step)
            except Exception as e: print(f"[wandb] log skipped ({type(e).__name__})")
    def summary(self, d):
        if self.enabled:
            try:
                for k, v in d.items(): self.run.summary[k] = v
            except Exception as e: print(f"[wandb] summary skipped ({type(e).__name__})")
    def finish(self):
        if self.enabled:
            try: self.run.finish()
            except Exception: pass

def add_args(ap):
    ap.add_argument("--wandb", action="store_true", help="log to Weights & Biases (fail-safe)")
    ap.add_argument("--wandb_project", default=os.environ.get("WANDB_PROJECT", "hcare-moe-lora"))
    ap.add_argument("--wandb_group", default=os.environ.get("PHASE2_WB_GROUP", os.environ.get("CARE_TAG", "qwen25") + "-phase2"))
    ap.add_argument("--wandb_prefix", default="", help="prefix for the run name (the smoke test uses 'smoke/')")

def init(args, name, job_type, config=None):
    if not getattr(args, "wandb", False): return WB(None)
    try:
        import wandb
        run = wandb.init(project=args.wandb_project, group=args.wandb_group, name=args.wandb_prefix + name, job_type=job_type,
                         config=config or {}, settings=wandb.Settings(init_timeout=90, silent=True))
        return WB(run)
    except Exception as e:
        print(f"[WARNING] W&B disabled ({type(e).__name__}: {str(e)[:120]}). The job continues without it.")
        return WB(None)

def khist_stats(hists):
    """hists: iterable of k-histograms (counts per k=0..N). Returns (mean_k, frac_k0) pooled."""
    tot = None
    for h in hists:
        tot = list(h) if tot is None else [a + b for a, b in zip(tot, h)]
    if not tot or sum(tot) == 0: return None, None
    n = sum(tot); return sum(i * c for i, c in enumerate(tot)) / n, tot[0] / n
