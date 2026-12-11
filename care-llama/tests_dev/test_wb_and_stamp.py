import argparse, os, sys, tempfile, types
import wb_log, code_stamp

# ---- fake wandb module: records calls; proves wiring without a network ----
calls = []
class FakeRun:
    def __init__(s): s.summary = {}
    def log(s, d, step=None): calls.append(("log", dict(d), step))
    def finish(s): calls.append(("finish",))
fake = types.ModuleType("wandb")
fake.init = lambda **kw: (calls.append(("init", kw)), FakeRun())[1]
fake.Settings = lambda **kw: kw
sys.modules["wandb"] = fake
ap = argparse.ArgumentParser(); wb_log.add_args(ap)
a = ap.parse_args(["--wandb", "--wandb_prefix", "smoke/"]); assert a.wandb_project == os.environ.get("WANDB_PROJECT", "hcare-moe-lora") and a.wandb_group == os.environ.get("PHASE2_WB_GROUP", os.environ.get("CARE_TAG", "qwen25") + "-phase2")
wb = wb_log.init(a, "moe_fixed4_s42/rfa_k8_B3", "eval", dict(x=1)); assert wb.enabled
ini = calls[0][1]; assert ini["project"] == os.environ.get("WANDB_PROJECT", "hcare-moe-lora") and ini["name"] == "smoke/moe_fixed4_s42/rfa_k8_B3" and ini["job_type"] == "eval" and ini["group"] == os.environ.get("PHASE2_WB_GROUP", os.environ.get("CARE_TAG", "qwen25") + "-phase2")
wb.log({"a": 1, "b": None, "c": 2.5}, step=3); assert calls[-1] == ("log", {"a": 1, "c": 2.5}, 3)             # None values dropped
wb.summary({"avg_ll": 87.0}); assert wb.run.summary["avg_ll"] == 87.0; wb.finish(); assert calls[-1] == ("finish",)
# disabled by default
n = len(calls); w0 = wb_log.init(ap.parse_args([]), "x", "eval"); w0.log({"a": 1}); w0.summary({"a": 1}); w0.finish(); assert not w0.enabled and len(calls) == n
# failures never propagate
fake.init = lambda **kw: (_ for _ in ()).throw(RuntimeError("network down"))
w1 = wb_log.init(a, "x", "eval"); assert not w1.enabled; w1.log({"a": 1}); w1.summary({"a": 1}); w1.finish()
class Boom(FakeRun):
    def log(s, d, step=None): raise ConnectionError("lost")
bw = wb_log.WB(Boom()); bw.log({"a": 1}); bw.finish()
assert wb_log.khist_stats([[0, 2, 2], [1, 1, 1]]) == ((0 * 1 + 1 * 3 + 2 * 3) / 7, 1 / 7) and wb_log.khist_stats([]) == (None, None)
print("T1 wb_log: init args/names, None dropped, off by default, init/log failures are silent no-ops, k-hist stats: ok")

# ---- code stamp ----
d = tempfile.mkdtemp(); os.makedirs(f"{d}/src_dev"); os.makedirs(f"{d}/scripts_dev")
open(f"{d}/src_dev/a.py", "w").write("x=1"); open(f"{d}/scripts_dev/19_calibrate.py", "w").write("y=1"); open(f"{d}/scripts_dev/run_phase2_evals.sh", "w").write("echo")
open(f"{d}/scripts_dev/26_phase2_preflight.py", "w").write("# not part of the hash")
h = code_stamp.code_hash(d); assert h == code_stamp.code_hash(d)
ok, msg = code_stamp.check(d); assert not ok and "smoke" in msg
code_stamp.stamp(d); assert code_stamp.check(d)[0]
open(f"{d}/scripts_dev/26_phase2_preflight.py", "w").write("# changed"); assert code_stamp.check(d)[0]       # preflight itself is excluded
open(f"{d}/src_dev/a.py", "w").write("x=2"); ok, msg = code_stamp.check(d); assert not ok and "changed" in msg
code_stamp.stamp(d); assert code_stamp.check(d)[0]
print("T2 code stamp: absent -> blocked, stamped -> ok, any edit to src_dev/dev scripts -> blocked until re-smoked: ok")
print("\nALL WB/STAMP TESTS PASSED")
