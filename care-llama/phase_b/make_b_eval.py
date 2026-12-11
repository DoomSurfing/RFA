"""Creates phase_b/b_eval.py = scripts_dev/20_eval_gates.py with ONE line swapped (gate construction). Original is untouched."""
src = open("scripts_dev/20_eval_gates.py").read()
old = "gate = gate_from_knobs(args.knobs, args.run, args.gate_name, args.budget, seed=0)"
new = "from b_gates import build_b_gate; gate = build_b_gate(args.gate_name, args.run, args.budget)"
assert src.count(old) == 1, f"expected exactly one gate line, found {src.count(old)}; paste the gate= line of 20_eval_gates.py"
open("phase_b/b_eval.py", "w").write(src.replace(old, new))
print("wrote phase_b/b_eval.py (1 line changed)")
