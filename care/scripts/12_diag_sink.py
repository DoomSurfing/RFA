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
res = {}
def hook(name):
    def f(mod, inp):
        x = inp[0].float().abs().amax(-1)                      # [B,T] max over channels
        m = b["attention_mask"].bool()
        xm = x.masked_fill(~m, 0)
        top = xm.argmax(-1)                                    # position of max per sequence
        res[name] = (xm.max().item(), (top == 0).float().mean().item(), torch.median(xm[m]).item(),
                     (xm.max(-1).values / torch.median(xm[m])).median().item())
    return f
for li in (0, 1, 2, 3, 4, 8, 14, 26, 27):
    for p in ("gate_proj", "down_proj"):
        getattr(model.model.layers[li].mlp, p).register_forward_pre_hook(hook(f"L{li}.{p}"))
with torch.no_grad(): model.model(input_ids=b["input_ids"], attention_mask=b["attention_mask"])
print("module        max|x|   frac_seqs_max_at_pos0   median_token_max   median(seq_max/median)")
for k, (mx, f0, med, ratio) in res.items(): print(f"{k:13} {mx:8.1f}   {f0:6.2f}                {med:9.2f}          {ratio:8.1f}")
print("first token of batch[0]:", repr(tok.decode(b['input_ids'][0, :3])))
