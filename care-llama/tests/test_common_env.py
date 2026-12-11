import os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/src")

def run(env_over, code):
    env = {k: v for k, v in os.environ.items() if not k.startswith("CARE_") and k != "RUN_PREFIX"}
    env.update(env_over); env["PYTHONPATH"] = f"{ROOT}/src"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-800:]
    return r.stdout.strip()

SHOW = "import common as c; print(c.MODEL_NAME, c.MODEL_REVISION, c.MODEL_TAG, c.RUN_PREFIX, c.DEVICE, c.TINY, c.USE_BOS, repr(c.PAD_TOKEN))"
out = run({}, SHOW); assert out == "Qwen/Qwen2.5-7B None qwen25 moe_fixed4 cuda False True ''", out
print("T1 no CARE_* variables -> exactly the Qwen defaults: ok")
out = run(dict(CARE_MODEL="meta-llama/Llama-3.1-8B", CARE_MODEL_REVISION="abc", CARE_TAG="llama31", RUN_PREFIX="llama31_moe_fixed4",
               CARE_DEVICE="cpu", CARE_TINY="1", CARE_USE_BOS="0", CARE_PAD_TOKEN="<|finetune_right_pad_id|>"), SHOW)
assert out == "meta-llama/Llama-3.1-8B abc llama31 llama31_moe_fixed4 cpu True False '<|finetune_right_pad_id|>'", out
assert run({}, "import common as c; print(c.arch_of('meta-llama/Llama-3.1-8B'), c.arch_of('Qwen/Qwen2.5-7B'))") == "llama qwen2"
assert "model_name" in run({}, "import common as c; print(c.ASSUMPTIONS)")
print("T2 overrides honoured; arch_of; ASSUMPTIONS records model/BOS/pad: ok")

import torch
from tiny import tiny_model
from moe_lora import MoEState, FixedTopKGate, inject_moe_lora, MoELoRALinear
N, r, d, I, L = 4, 2, 64, 128, 2
for arch in ("qwen2", "llama"):
    m = tiny_model(arch, vocab=300, hidden=d, inter=I, layers=L, heads=4, kv_heads=2)
    assert hasattr(m, "lm_head") and len(m.model.layers) == L
    assert inject_moe_lora(m, MoEState(FixedTopKGate(2)), N=N, r=r, alpha=4, dropout=0.0) == 3 * L
    T = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert T == L * (3 * N * r * (d + I) + N * (2 * d + I)), (arch, T)          # same formula as 238,026,752 for the real model
    assert all(isinstance(getattr(m.model.layers[i].mlp, t), MoELoRALinear) for i in range(L) for t in ("gate_proj", "up_proj", "down_proj"))
    lg = m(input_ids=torch.randint(0, 300, (2, 9))).logits; assert lg.shape == (2, 9, 300) and torch.isfinite(lg).all()
    print(f"T3 tiny {arch}: injection points {3 * L}, trainable {T} == formula, forward finite: ok")
rt = getattr(tiny_model("llama").model.rotary_emb, "rope_type", None); assert rt == "llama3", f"llama3 rope scaling NOT active: {rt}"
print("T4 tiny llama uses rope_type=llama3 (config key style:", "rope_parameters" if hasattr(tiny_model("llama").config, "rope_parameters") else "rope_scaling", "): ok")

if os.environ.get("CARE_MODEL", "").startswith("meta-llama"):
    out = run(dict(CARE_MODEL=os.environ["CARE_MODEL"], CARE_MODEL_REVISION=os.environ.get("CARE_MODEL_REVISION", ""), CARE_TINY="1", CARE_DEVICE="cpu",
                   HF_HOME=os.environ["HF_HOME"], HF_HUB_OFFLINE="1"),
              "import common as c; m = c.load_model(); print(type(m).__name__, m.config.vocab_size, next(m.parameters()).dtype, next(m.parameters()).device)")
    assert out == "LlamaForCausalLM 128256 torch.bfloat16 cpu", out
    print("T5 load_model() under CARE_TINY=1: LlamaForCausalLM, real vocab 128256, bf16, cpu: ok")
print("\nCOMMON/TINY TESTS PASSED")
