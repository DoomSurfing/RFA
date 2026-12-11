# LLaMA-3.1-8B worktree environment. source from /workspace/projects/care-llama
export CARE_MODEL=meta-llama/Llama-3.1-8B
export CARE_TAG=llama31
export RUN_PREFIX=llama31_moe_fixed4
export LOCK_PREFIX=/tmp/care_llama31
export PHASE2_WB_GROUP=llama31-phase2
export PHASE2_WB_ID=llama31-phase2-master
export WANDB_MODE=offline                 # dry-run: no W&B writes until the go-gate
export HF_HOME=/workspace/hf_home_llama31 # separate, persistent HF cache
export HF_HUB_DISABLE_TELEMETRY=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=src:src_dev
export PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=""            # CPU-only until the go-gate
export CARE_MODEL_REVISION=d04e592bb4f6aa9cfee91e2e20afa771667e1d4b   # pinned HF commit (= line 2 of llama31_hf_revision.txt)
export CARE_PAD_TOKEN="<|finetune_right_pad_id|>"
export CARE_USE_BOS=1
export CARE_DEVICE=cpu                                                  # remove at the go-gate
export HF_HUB_OFFLINE=1   # tokenizer/config are cached; unset ONLY to download weights (also avoids the HF_TOKEN failure class)
export CARE_NUM_LAYERS=32   # LLaMA-3.1-8B (only read by scripts/16_spike_summary.py; default 28 = Qwen)
