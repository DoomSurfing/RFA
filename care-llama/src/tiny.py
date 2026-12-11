"""Tiny random models of the real architecture families, for CPU tests and the CPU dry-run."""
LLAMA3_ROPE = dict(rope_type="llama3", factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0, original_max_position_embeddings=8192)

def _llama_cfg(**kw):
    from transformers import LlamaConfig
    cfg = LlamaConfig(**kw)
    rp = getattr(cfg, "rope_parameters", None)
    if isinstance(rp, dict):                      # transformers >= 5: theta + scaling live in rope_parameters
        cfg.rope_parameters = {**rp, **LLAMA3_ROPE, "rope_theta": 500000.0}
    else:                                         # transformers 4.x
        cfg.rope_theta = 500000.0; cfg.rope_scaling = dict(LLAMA3_ROPE)
    return cfg

def tiny_model(arch="qwen2", vocab=200, hidden=64, inter=128, layers=2, heads=4, kv_heads=2, seed=1):
    import torch
    torch.manual_seed(seed)
    kw = dict(vocab_size=vocab, hidden_size=hidden, intermediate_size=inter, num_hidden_layers=layers,
              num_attention_heads=heads, num_key_value_heads=kv_heads)
    if arch == "qwen2":
        from transformers import Qwen2Config, Qwen2ForCausalLM
        return Qwen2ForCausalLM(Qwen2Config(max_position_embeddings=2048, **kw))
    if arch == "llama":
        from transformers import LlamaForCausalLM
        return LlamaForCausalLM(_llama_cfg(max_position_embeddings=131072, **kw))
    raise ValueError(arch)
