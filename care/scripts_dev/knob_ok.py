"""exit 0 iff the calibrated knob for (run, gate, budget) is usable. Light (json only), called by run_phase2_evals.sh before every eval.
usage: python scripts_dev/knob_ok.py RUN GATE BUDGET [knobs.json]"""
import json, sys
run, gate, B = sys.argv[1], sys.argv[2], float(sys.argv[3]); path = sys.argv[4] if len(sys.argv) > 4 else "results/calibrated_knobs.json"
try:
    e = json.load(open(path))["runs"][run][gate][f"{B:g}"]
    sys.exit(0 if e.get("status") in ("ok", "step_limited") else 1)
except Exception:
    sys.exit(1)
