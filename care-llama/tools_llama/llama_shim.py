"""usage: python tools_llama/llama_shim.py <test.py>
Runs a Qwen2-shaped CPU test UNCHANGED against tiny LLaMA models (llama3 rope scaling, GQA) by rewriting its import line."""
import os, sys, types
from transformers import LlamaForCausalLM
from tiny import _llama_cfg

class CountingLlama(LlamaForCausalLM):
    n = 0
    def __init__(self, *a, **k):
        type(self).n += 1; super().__init__(*a, **k)

def cfg(**kw):
    kw["max_position_embeddings"] = 131072       # llama3 rope scaling requires original (8192) < max_position_embeddings
    return _llama_cfg(**kw)

mod = types.ModuleType("llama_shim_models"); mod.Qwen2Config = cfg; mod.Qwen2ForCausalLM = CountingLlama
sys.modules["llama_shim_models"] = mod
test = os.path.abspath(sys.argv[1]); src = open(test).read()
OLD = "from transformers import Qwen2Config, Qwen2ForCausalLM"
assert src.count(OLD) >= 1, f"{test}: no Qwen2 import line to rewrite"
src = src.replace(OLD, "from llama_shim_models import Qwen2Config, Qwen2ForCausalLM")
sys.argv = [test]
exec(compile(src, test, "exec"), {"__name__": "__main__", "__file__": test})
print(f"[shim] LlamaForCausalLM instances built: {CountingLlama.n}")
assert CountingLlama.n > 0, "shim never used"
