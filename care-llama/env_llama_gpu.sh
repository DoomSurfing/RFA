# GPU mode for the llama31 worktree: CPU-only flags removed, container CUDA env restored, W&B online.
source "$(dirname "${BASH_SOURCE[0]}")/env_llama.sh"
unset CARE_DEVICE
if [ -f /workspace/qwen_freeze/orig_cuda_env.txt ] && grep -q '^CUDA_VISIBLE_DEVICES=' /workspace/qwen_freeze/orig_cuda_env.txt; then
  export "$(grep '^CUDA_VISIBLE_DEVICES=' /workspace/qwen_freeze/orig_cuda_env.txt | head -1)"
else
  unset CUDA_VISIBLE_DEVICES
fi
export WANDB_MODE=online
