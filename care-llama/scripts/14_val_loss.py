import argparse, json, os, torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from common import MODEL_NAME, PAPER, ASSUMPTIONS
from data import SFTDataset, DynamicPadCollate, split_holdout
from moe_lora import MoEState, FixedTopKGate, inject_moe_lora, load_moe_checkpoint

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="moe_fixed4_s42")
ap.add_argument("--ckpts", nargs="+", required=True, help="names under ckpt/<run>/ without .pt")
ap.add_argument("--bs", type=int, default=32)
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(MODEL_NAME)
_, val = split_holdout("data/train/commonsense_170k.json", ASSUMPTIONS["val_holdout"], ASSUMPTIONS["val_split_seed"])
ds = SFTDataset(None, tok, max_len=ASSUMPTIONS["max_len_train"], train_on_inputs=False, examples=val)
items = sorted(ds.items, key=lambda x: len(x[0]))
coll = DynamicPadCollate(tok.pad_token_id)
print(f"holdout examples {len(items)} | left-truncated {ds.n_trunc}")

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
model.config.use_cache = False
state = MoEState(FixedTopKGate(PAPER["train_k"]))
inject_moe_lora(model, state, N=PAPER["N"], r=PAPER["r"], alpha=ASSUMPTIONS["lora_alpha"], dropout=PAPER["dropout"])
model.eval(); state.collect_aux = False

res = {}
for name in args.ckpts:
    extra = load_moe_checkpoint(model, f"ckpt/{args.run}/{name}.pt")
    loss_sum = ntok = tok_ok = ex_ok = 0
    with torch.no_grad():
        for i in range(0, len(items), args.bs):
            b = {k: v.cuda() for k, v in coll(items[i:i + args.bs]).items()}
            state.reset(); state.token_mask = b["attention_mask"].bool()
            h = model.model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], use_cache=False).last_hidden_state
            lab = b["labels"][:, 1:]; sel = lab != -100
            logits = model.lm_head(h[:, :-1][sel]).float(); tgt = lab[sel]
            loss_sum += F.cross_entropy(logits, tgt, reduction="sum").item()
            ok = logits.argmax(-1) == tgt
            ntok += tgt.numel(); tok_ok += ok.sum().item()
            wrong = torch.zeros(lab.shape[0], device=lab.device).index_add_(0, sel.nonzero()[:, 0], (~ok).float())
            ex_ok += (wrong == 0).sum().item()
    res[name] = dict(step=extra.get("step"), val_loss=loss_sum / ntok, val_token_acc=100 * tok_ok / ntok,
                     val_exact_match=100 * ex_ok / len(items))
    print(f"{name:12} step {res[name]['step']} | val_loss {res[name]['val_loss']:.4f} | "
          f"token_acc {res[name]['val_token_acc']:.2f} | exact_match(answer+EOS) {res[name]['val_exact_match']:.2f}", flush=True)
os.makedirs(f"results/{args.run}", exist_ok=True)
json.dump(res, open(f"results/{args.run}/val_check.json", "w"), indent=1)
