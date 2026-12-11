import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.utils.data import DataLoader
from common import MODEL_NAME
from data import SFTDataset, DynamicPadCollate, split_holdout
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
tr, _ = split_holdout("data/train/commonsense_170k.json", 2000, 1234)
ds = SFTDataset(None, tok, max_len=256, examples=tr, limit=64, seed=0)
b = next(iter(DataLoader(ds, batch_size=16, collate_fn=DynamicPadCollate(tok.pad_token_id)))); b = {k: v.cuda() for k, v in b.items()}
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
stats = {}
def hook(name):
    def f(mod, inp):
        x = inp[0].float(); m = b["attention_mask"].bool()
        x = x[m]; stats[name] = (x.abs().max().item(), x.pow(2).mean().sqrt().item())
    return f
for li in (0, 1, 2, 7, 14, 21, 26, 27):
    for p in ("gate_proj", "down_proj"):
        getattr(model.model.layers[li].mlp, p).register_forward_pre_hook(hook(f"L{li}.{p}"))
with torch.no_grad(): model.model(input_ids=b["input_ids"], attention_mask=b["attention_mask"])
print("module           max|x|      rms(x)")
for k, (mx, rms) in stats.items(): print(f"{k:16} {mx:10.1f} {rms:9.3f}")