import torch
from torch.utils.data import DataLoader
from common import MODEL_NAME, load_tok, load_model, DEVICE
from tokpolicy import get_pad_id
from data import SFTDataset, DynamicPadCollate, split_holdout
tok = load_tok()
tr, _ = split_holdout("data/train/commonsense_170k.json", 2000, 1234)
ds = SFTDataset(None, tok, max_len=256, examples=tr, limit=64, seed=0)
b = next(iter(DataLoader(ds, batch_size=16, collate_fn=DynamicPadCollate(get_pad_id(tok))))); b = {k: v.to(DEVICE) for k, v in b.items()}
model = load_model().eval()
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
NL = len(model.model.layers)
for li in sorted({l for l in (0, 1, 2, 3, 4, 8, 14, NL - 2, NL - 1) if 0 <= l < NL}):
    for p in ("gate_proj", "down_proj"):
        getattr(model.model.layers[li].mlp, p).register_forward_pre_hook(hook(f"L{li}.{p}"))
with torch.no_grad(): model.model(input_ids=b["input_ids"], attention_mask=b["attention_mask"])
print("module        max|x|   frac_seqs_max_at_pos0   median_token_max   median(seq_max/median)")
for k, (mx, f0, med, ratio) in res.items(): print(f"{k:13} {mx:8.1f}   {f0:6.2f}                {med:9.2f}          {ratio:8.1f}")
print("first token of batch[0]:", repr(tok.decode(b['input_ids'][0, :3])))
