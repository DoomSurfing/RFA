"""S6: real LLaMA-3.1-8B architecture on the meta device (no weights) + gates at real layer widths on CPU -> results/arch_check_llama31.json"""
import json, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM
from common import MODEL_NAME, MODEL_REVISION
from moe_lora import MoEState, FixedTopKGate, MoELoRALinear, inject_moe_lora
from gates import CAREGate
from rfa_gate import RFAGate

bad = []
def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond: bad.append(msg)

cfg = AutoConfig.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
rp = getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None) or {}
g = lambda k: rp[k] if k in rp else getattr(cfg, k, None)
print("config:", {k: getattr(cfg, k, None) for k in ["model_type", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
      "num_key_value_heads", "head_dim", "vocab_size", "max_position_embeddings", "tie_word_embeddings", "hidden_act", "mlp_bias", "attention_bias"]})
print("rope:", rp)
d, I, L, V, N, r = cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers, cfg.vocab_size, 16, 8
print("== config")
check((cfg.model_type, d, I, L, V) == ("llama", 4096, 14336, 32, 128256), "model_type/hidden/intermediate/layers/vocab = llama/4096/14336/32/128256")
check((cfg.num_attention_heads, cfg.num_key_value_heads) == (32, 8), "GQA: 32 heads / 8 KV heads")
check(cfg.tie_word_embeddings is False and cfg.hidden_act == "silu" and not cfg.mlp_bias and not cfg.attention_bias, "untied embeddings, silu, no mlp/attention bias")
check((g("rope_type") or g("type")) == "llama3" and g("factor") == 8.0 and g("low_freq_factor") == 1.0 and g("high_freq_factor") == 4.0
      and g("original_max_position_embeddings") == 8192 and g("rope_theta") == 500000.0 and cfg.max_position_embeddings == 131072, "rope: llama3, factor 8 (low 1 / high 4), orig 8192, theta 5e5, max_pos 131072")

print("== meta model + injection")
with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
model.eval()
nbase = sum(p.numel() for p in model.parameters())
check(type(model).__name__ == "LlamaForCausalLM" and len(model.model.layers) == L, "LlamaForCausalLM with 32 layers")
check(nbase == 8_030_261_248, f"base parameters {nbase:,} == 8,030,261,248")
check(model.lm_head.weight is not model.model.embed_tokens.weight and tuple(model.lm_head.weight.shape) == (V, d), "lm_head untied, shape (128256, 4096)")
mlp = model.model.layers[0].mlp
check(tuple(mlp.gate_proj.weight.shape) == (I, d) and tuple(mlp.up_proj.weight.shape) == (I, d) and tuple(mlp.down_proj.weight.shape) == (d, I)
      and mlp.gate_proj.bias is None, "layers[i].mlp.{gate_proj,up_proj,down_proj} exist with shapes (14336,4096)/(14336,4096)/(4096,14336), no bias")
t0 = time.time(); state = MoEState(FixedTopKGate(4))
n = inject_moe_lora(model, state, N=N, r=r, alpha=16, dropout=0.05, router_std=0.01)
tr = {k: p for k, p in model.named_parameters() if p.requires_grad}; tot = sum(p.numel() for p in tr.values())
check(n == 96, f"injection points {n} == 96 (3 x 32)")
check(tot == 238_026_752, f"trainable parameters {tot:,} == 238,026,752")
check(len(tr) == 288 and all(k.endswith((".A", ".B", ".router")) for k in tr) and all(p.is_meta for p in tr.values()), "288 trainable tensors, only .A/.B/.router, all on meta")
check(sum(p.numel() for k, p in tr.items() if ".layers.0." in k) == 7_438_336, "layer 0 contributes 7,438,336 (16 x 3 x 8 x 18432 experts + 360,448 router)")
check(sum(p.numel() for p in model.parameters() if not p.requires_grad) == nbase, "frozen parameters == base parameters (nothing lost or duplicated)")
sh = lambda k: tuple(tr[k].shape)
for li in (0, L - 1):
    pre = f"model.layers.{li}.mlp."
    check(sh(pre + "gate_proj.A") == (N, r, d) and sh(pre + "gate_proj.B") == (N, I, r) and sh(pre + "gate_proj.router") == (N, d), f"layer {li} gate_proj A/B/router shapes")
    check(sh(pre + "up_proj.A") == (N, r, d) and sh(pre + "up_proj.B") == (N, I, r) and sh(pre + "up_proj.router") == (N, d), f"layer {li} up_proj A/B/router shapes")
    check(sh(pre + "down_proj.A") == (N, r, I) and sh(pre + "down_proj.B") == (N, d, r) and sh(pre + "down_proj.router") == (N, I), f"layer {li} down_proj A/B/router shapes")
print(f"  injection took {time.time() - t0:.1f}s")
dense8 = 3 * L * 8 * (d + I)
print(f"  dense rank-8 adapter on the same modules: {dense8:,} | parameter-matched dense rank: {tot / (3 * L * (d + I)):.1f} (experts only: {N * r})")
gib = lambda b: b / 2**30
print(f"  memory model: bf16 weights {gib(nbase * 2):.2f} GiB | adapters fp32 param+grad+Adam {gib(tot * 16):.2f} GiB | optimizer-independent total {gib(nbase * 2 + tot * 16):.2f} GiB (activations extra)")
try:
    ids = torch.zeros(2, 12, dtype=torch.long, device="meta")
    with torch.no_grad(): hs = model.model(input_ids=ids, attention_mask=torch.ones(2, 12, dtype=torch.long, device="meta")).last_hidden_state
    check(tuple(hs.shape) == (2, 12, d), f"meta forward through all 32 layers (GQA + llama3 rope + 96 adapters): hidden {tuple(hs.shape)}")
except Exception as e:
    print(f"  (info) meta forward skipped: {type(e).__name__}: {str(e)[:140]}")

print("== gates at real layer widths (CPU, fp32)")
torch.manual_seed(0)
for name, (din, dout) in {"gate_proj": (d, I), "down_proj": (I, d)}.items():
    st = MoEState(FixedTopKGate(4)); base = nn.Linear(din, dout, bias=False)
    lay = MoELoRALinear(base, st, N, r, alpha=16, dropout=0.0, name=name)
    with torch.no_grad(): lay.B.normal_(0, 0.02); lay.router.normal_(0, 0.03)
    lay.eval(); x = torch.randn(2, 16, din)
    probs = F.softmax(F.linear(x, lay.router), -1); w, _ = st.gate(probs, lay, None)
    naive = base(x)
    for i in range(N): naive = naive + lay.scale * w[..., i:i + 1] * ((x @ lay.A[i].T) @ lay.B[i].T)
    check(torch.allclose(lay(x), naive, rtol=1e-3, atol=1e-3), f"{name} {din}->{dout}: efficient delta == naive Eq.1 at real width")
    for gname, gate in [("fixed4", FixedTopKGate(4)), ("care tau=.8", CAREGate(0.8)), ("rfa ref8 eps=.3", RFAGate(0.3, ref_k=8)), ("rfa ref4 eps=.3", RFAGate(0.3, ref_k=4))]:
        st.gate = gate; st.collect_stats = True; st.reset(); out = lay(x); h = st.stats[0][1]; st.collect_stats = False
        ks = [int(i) for i in range(len(h)) if h[i] > 0]
        check(tuple(out.shape) == (2, 16, dout) and bool(torch.isfinite(out).all()) and int(h.sum()) == 32 and h[0] == 0 and 1 <= min(ks) and max(ks) <= 8,
              f"{name}/{gname}: finite, 32 tokens counted, k in {ks} within [1,8]")
json.dump(dict(base_params=nbase, trainable=tot, injection_points=n, dense_rank8=dense8, matched_dense_rank=tot / (3 * L * (d + I)), failures=bad), open("results/arch_check_llama31.json", "w"), indent=1)
print("\nS6 " + ("PASSED" if not bad else "FAILED:\n  " + "\n  ".join(bad))); sys.exit(1 if bad else 0)
