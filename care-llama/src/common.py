import os

# ---- model / run identity: env-driven; with no CARE_* variables set this is exactly the Qwen setup ----
MODEL_NAME = os.environ.get("CARE_MODEL", "Qwen/Qwen2.5-7B")
MODEL_REVISION = os.environ.get("CARE_MODEL_REVISION") or None     # pin the HF commit (LLaMA runs)
MODEL_TAG = os.environ.get("CARE_TAG", "qwen25")
RUN_PREFIX = os.environ.get("RUN_PREFIX", "moe_fixed4")
DEVICE = os.environ.get("CARE_DEVICE", "cuda")
TINY = os.environ.get("CARE_TINY", "0") == "1"                      # CPU dry-run: tiny random model + real tokenizer
# ---- tokenization policy (labeled assumptions; Qwen has no BOS token, so USE_BOS is a no-op there) ----
USE_BOS = os.environ.get("CARE_USE_BOS", "1") == "1"
PAD_TOKEN = os.environ.get("CARE_PAD_TOKEN", "")                    # "" = tokenizer's own pad (Qwen); LLaMA: <|finetune_right_pad_id|>

# ---- Values given by the paper (Appendix B) ----
PAPER = dict(N=16, k_min=1, k_max=8, gamma=2, delta=0.55, B=4, w=0.5,
             r=8, lr=2e-4, batch_size=16, dropout=0.05, epochs=3, train_k=4)

# ---- ASSUMPTIONS: not specified by the paper / context doc. Change here only. ----
ASSUMPTIONS = dict(
    lora_alpha=16,              # 2 x rank, common default
    aux_coef=0.01,              # Switch-style load-balancing coefficient (mechanism is paper-mandated, value is not)
    weight_decay=0.0,           # neutral, not the AdamW default
    grad_clip=1.0,              # team-verified against the reference setup (also the HF Trainer default)
    warmup_frac=0.03,           # linear warmup = 3% of total steps (VI-MoLE Table 6, same authors); CARE does not state warmup
    warmup_steps=0,             # DEPRECATED, unused by 06_train.py (04_lora_sanity.py still reads it)
    adam_beta2=0.95,            # ASSUMPTION: Adam betas unspecified in CARE and VI-MoLE; PyTorch default 0.999 was unstable here
    spike_skip_mult=0.0,        # 0 = off (only non-finite steps are skipped). >0 skips steps with grad-norm > mult x rolling median
    max_len_train=256,          # LLM-Adapters cutoff; over-length prompts LEFT-truncated (answer always kept)
    train_on_inputs=False,      # loss on answer + EOS only
    router_per_module=True,     # one router (N x d) per injection point
    router_init_std=0.01,
    shared_dropout_mask_across_experts=True,
    aux_averaged_over_layers=True,
    router_logits_in_activation_dtype=True,   # softmax done in fp32
    bf16_frozen_base_fp32_adapter=True,       # base weights bf16, adapter params fp32 (cast to bf16 in forward)
    drop_last=True,             # 170420-2000 examples -> full batches of 16 only
    val_holdout=2000,           # held out of training for calibration / tuning (same for every method+seed)
    val_split_seed=1234,        # fixed: split does NOT change with the training seed
    ll_score="mean_logprob_over_choice_tokens",
    use_bos=USE_BOS,            # explicit BOS via tokpolicy (no-op for Qwen: its tokenizer has no BOS)
    pad_token=PAD_TOKEN or "<tokenizer default>",
    model_name=MODEL_NAME,
    model_revision=MODEL_REVISION,
    seed=42,                    # default only; real runs pass --seed
)

SEEDS = [42, 43, 44, 45, 46]    # default seed list; override per method with SEEDS="..." env var in the queue script

def print_config():
    print("PAPER (fixed):", PAPER)
    print("ASSUMPTIONS (labeled, not from paper):", ASSUMPTIONS)

def arch_of(name):
    return "llama" if "llama" in name.lower() else "qwen2"

def load_tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)

def load_model():
    """Real bf16 model on DEVICE; with CARE_TINY=1 a tiny random bf16 model with the real vocab size (CPU dry-run)."""
    import torch
    if TINY:
        from tiny import tiny_model
        return tiny_model(arch_of(MODEL_NAME), vocab=len(load_tok())).to(torch.bfloat16).to(DEVICE)
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, dtype=torch.bfloat16,
                                                attn_implementation="sdpa").to(DEVICE)


# ---- device helpers: all CUDA-specific calls go through these so CPU dry-runs work and Qwen behaviour is unchanged ----
def cuda_ok():
    import torch
    return DEVICE.startswith("cuda") and torch.cuda.is_available()

def reset_peak():
    import torch
    if cuda_ok(): torch.cuda.reset_peak_memory_stats()

def peak_gib(kind="alloc"):
    import torch
    if not cuda_ok(): return 0.0
    return (torch.cuda.max_memory_allocated() if kind == "alloc" else torch.cuda.max_memory_reserved()) / 2**30

def cuda_rng_state():
    import torch
    return torch.cuda.get_rng_state() if cuda_ok() else None

def set_cuda_rng_state(s):
    import torch
    if cuda_ok() and s is not None: torch.cuda.set_rng_state(s)
