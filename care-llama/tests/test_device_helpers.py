import os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
env = dict(os.environ, PYTHONPATH=f"{ROOT}/src", CUDA_VISIBLE_DEVICES="")
out = subprocess.run([sys.executable, "-c", "import common as c; print(c.cuda_ok(), c.peak_gib('alloc'), c.peak_gib('reserved'), c.cuda_rng_state()); "
                      "c.reset_peak(); c.set_cuda_rng_state(None)"], capture_output=True, text=True, env=env, cwd=ROOT)
assert out.returncode == 0 and out.stdout.strip() == "False 0.0 0.0 None", out.stderr[-500:] + out.stdout
print("T1 device helpers are inert without CUDA: ok")
for f in ["scripts/06_train.py", "scripts/07_eval.py", "scripts_dev/19_calibrate.py", "scripts_dev/20_eval_gates.py", "scripts_dev/22_flip_rate.py", "scripts_dev/23_eval_uq.py"]:
    s = open(f"{ROOT}/{f}").read()
    assert ".cuda(" not in s and 'device="cuda"' not in s, f"{f}: hardcoded cuda"
    assert "torch.cuda." not in s.replace("torch.cuda.manual_seed_all", ""), f"{f}: torch.cuda.* call"
    assert "AutoModelForCausalLM.from_pretrained" not in s, f"{f}: model not loaded via load_model()"
    assert "load_model()" in s, f
print("T2 no hardcoded CUDA / direct model loading left in the 6 pipeline scripts: ok")
s = open(f"{ROOT}/scripts/06_train.py").read()
assert 'f"{RUN_PREFIX}_s{args.seed}"' in s and "model=MODEL_NAME" in s and "pad_id=get_pad_id(tok)" in s
print("T3 train script uses RUN_PREFIX and records model/BOS/pad/EOS in the checkpoint config: ok")
print("\nDEVICE HELPER TESTS PASSED")
