import os, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(f"{ROOT}/scripts/16_spike_summary.py").read()
line = re.search(r"def band\(l\):.*", src).group(0)
def mk(NL):
    ns = {"NL": NL}; exec(line, ns); return ns["band"]
old = lambda l: "L0-4" if l <= 4 else ("L5-22" if l <= 22 else "L23-27")
b28 = mk(28); assert all(b28(l) == old(l) for l in range(28)), "28-layer bands changed vs the original"
n = [mk(32)(l) for l in range(32)]
assert n[:5] == ["L0-4"] * 5 and n[5:27] == ["L5-26"] * 22 and n[27:] == ["L27-31"] * 5, n
print("T1 16_spike_summary: bands identical to the original for 28 layers; 32 layers -> L0-4 / L5-26 / L27-31: ok")
s = open(f"{ROOT}/scripts/12_diag_sink.py").read()
assert "26, 27" not in s and "len(model.model.layers)" in s and ".cuda(" not in s and "AutoModelForCausalLM" not in s
print("T2 12_diag_sink: layer list derived from the model, no hardcoded 26/27, no .cuda(): ok")
print("\nDIAG PORT TESTS PASSED")
