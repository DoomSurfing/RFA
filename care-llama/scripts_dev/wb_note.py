"""Push one master-script event to W&B (alert + counter). Fail-safe: always exits 0. usage: python scripts_dev/wb_note.py "EVAL_FAIL moe_fixed4_s43 care_B3 rc=1" """
import os, sys
_TAG = os.environ.get("CARE_TAG", "qwen25"); _MID = os.environ.get("PHASE2_WB_ID", _TAG + "-phase2-master")
msg = " ".join(sys.argv[1:]) or "event"
try:
    import wandb
    run = wandb.init(project=os.environ.get("WANDB_PROJECT", "hcare-moe-lora"), group=os.environ.get("PHASE2_WB_GROUP", _TAG + "-phase2"), name=_MID,
                     id=_MID, resume="allow", job_type="master", settings=wandb.Settings(init_timeout=60, silent=True))
    bad = any(k in msg for k in ("FAIL", "ABORT", "NOKNOB", "STOP"))
    run.summary["last_event"] = msg; run.log({"event_is_problem": int(bad)})
    if bad or msg.startswith(("TIER_DONE", "PHASE2_DONE", "FLIP_DONE")):
        wandb.alert(title=("Phase2 PROBLEM: " if bad else "Phase2: ") + msg[:60], text=msg, level=wandb.AlertLevel.WARN if bad else wandb.AlertLevel.INFO)
    run.finish()
except Exception:
    pass
