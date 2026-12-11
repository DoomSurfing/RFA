import math, torch, torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM
from moe_lora import MoEState, MoELoRALinear, FixedTopKGate, inject_moe_lora
from rfa_gate import RFAGate, attach_base_norm_hooks
from flip_analysis import flip_sweep, wilson, matched_kbar_comparison, format_table

torch.manual_seed(1); V, N, EOS = 200, 8, 3
m = Qwen2ForCausalLM(Qwen2Config(vocab_size=V, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)).eval()
S = MoEState(FixedTopKGate(4)); inject_moe_lora(m, S, N=N, r=2, alpha=4, dropout=0.0); attach_base_norm_hooks(m)
for mod in m.modules():
    if isinstance(mod, MoELoRALinear): mod.B.data.normal_(0, 0.2); mod.router.data.normal_(0, 1.0)

def mk(B, L, n_pad):
    ids = torch.randint(5, V, (B, L)); att = torch.ones(B, L, dtype=torch.long); lab = torch.full((B, L), -100)
    for r in range(B):
        end = L - (n_pad if r % 2 else 0); att[r, end:] = 0
        lab[r, end - 3:end - 1] = ids[r, end - 3:end - 1]; lab[r, end - 1] = EOS; ids[r, end - 1] = EOS      # 2 answer tokens + EOS
    return ids, att, lab
batches = [mk(6, 14, 4), mk(6, 10, 2), mk(4, 12, 3)]
ref = FixedTopKGate(4)
arms = [("rfa_k4", f"{e:g}", RFAGate(e, ref_k=4)) for e in (0.0, 0.1, 0.5, 2.0)] + [("rfa_k8", "0", RFAGate(0.0, ref_k=8)),
        ("fixed4", "", FixedTopKGate(4)), ("fixed1", "", FixedTopKGate(1)), ("fixed2", "", FixedTopKGate(2))]
rows = flip_sweep(m, S, batches, ref, arms, N, eos_id=EOS)
R = {(r["arm"], r["param"]): r for r in rows}
n_ex = sum(b[0].shape[0] for b in batches); n_tok = 2 * n_ex

# T1 sanity: shapes, counts (EOS excluded, padding excluded), determinism
assert all(r["n_ex"] == n_ex and r["n_tok"] == n_tok for r in rows), [(r["n_ex"], r["n_tok"]) for r in rows[:2]]
rr = R[("ref_repeat", "")]; assert rr["seq_flip"] == 0 and rr["tok_flip"] == 0 and rr["kl"] < 1e-9 and abs(rr["kbar"] - 4) < 1e-9
print("T1 counts exclude EOS/padding; reference re-run is bit-identical (noise floor 0): ok")

# T2 exactness: RFA eps=0 with ref=4 IS fixed top-4 ; fixed4 arm IS the reference
for key in (("rfa_k4", "0"), ("fixed4", "")):
    r = R[key]; assert r["seq_flip"] == 0 and r["tok_flip"] == 0 and r["kl"] < 1e-8 and abs(r["kbar"] - 4) < 1e-9 and r["harm"] == r["help"] == 0, (key, r)
print("T2 rfa_k4(eps=0) and fixed4 reproduce the reference exactly (0 flips, KL~0): ok")

# T3 behaviour: k_bar falls with eps, perturbations appear, k=1 flips
kb = [R[("rfa_k4", p)]["kbar"] for p in ("0", "0.1", "0.5", "2")]; assert all(a >= b - 1e-9 for a, b in zip(kb, kb[1:])) and kb[-1] < 3
assert R[("rfa_k4", "2")]["kl"] > R[("rfa_k4", "0")]["kl"] and R[("fixed1", "")]["kbar"] == 1.0 and R[("fixed1", "")]["kl"] > 0
assert R[("rfa_k8", "0")]["kbar"] == 8.0
print("T3 k_bar monotone in eps (%s), KL grows with eps, fixed1 k_bar=1, rfa_k8(eps=0) k_bar=8: ok" % ", ".join(f"{x:.2f}" for x in kb))

# T4 independent re-computation of the metrics for one arm (explicit loops, no index_add tricks)
def explicit(gate):
    tf = th = ef = hm = hp = okr = okn = 0; kl = 0.0
    for ids, att, lab in batches:
        def lg(g):
            S.gate = g; S.reset(); S.token_mask = att.bool()
            with torch.no_grad(): h = m.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
            S.reset(); return m.lm_head(h[:, :-1]).float()
        a, b = lg(ref), lg(gate)
        for r in range(ids.shape[0]):
            pos = [t for t in range(ids.shape[1] - 1) if lab[r, t + 1] != -100 and lab[r, t + 1] != EOS]
            fl = [int(a[r, t].argmax() != b[r, t].argmax()) for t in pos]
            tf += len(pos); th += sum(fl); ef += int(any(fl))
            ra = all(a[r, t].argmax() == lab[r, t + 1] for t in pos); na = all(b[r, t].argmax() == lab[r, t + 1] for t in pos)
            hm += int(ra and not na); hp += int(na and not ra); okr += ra; okn += na
            for t in pos: kl += float((F.softmax(a[r, t], -1) * (F.log_softmax(a[r, t], -1) - F.log_softmax(b[r, t], -1))).sum())
    return 100 * th / tf, 100 * ef / n_ex, 100 * hm / n_ex, 100 * hp / n_ex, kl / tf
g = RFAGate(0.5, ref_k=4); S.gate = g
e = explicit(g); r = R[("rfa_k4", "0.5")]
assert abs(e[0] - r["tok_flip"]) < 1e-6 and abs(e[1] - r["seq_flip"]) < 1e-6 and abs(e[2] - r["harm"]) < 1e-6 and abs(e[3] - r["help"]) < 1e-6 and abs(e[4] - r["kl"]) < 1e-5
e1 = explicit(FixedTopKGate(1)); r1 = R[("fixed1", "")]
assert abs(e1[1] - r1["seq_flip"]) < 1e-6 and abs(e1[0] - r1["tok_flip"]) < 1e-6
print("T4 metrics equal an independent explicit-loop recomputation (rfa eps=0.5 and fixed1): ok")

# T5 helpers
lo, hi = wilson(0, 100); assert lo == 0 and 3 < hi < 4.5
lo, hi = wilson(50, 100); assert 39 < lo < 41 and 59 < hi < 61
assert abs(R[("fixed1", "")]["net_acc"] - (R[("fixed1", "")]["help"] - R[("fixed1", "")]["harm"])) < 1e-9
fake = [dict(arm="rfa_k4", kbar=k, seq_flip=s) for k, s in ((4.0, 0.0), (3.0, 10.0), (2.0, 30.0))] + [dict(arm="fixed3", kbar=3.0, seq_flip=20.0), dict(arm="fixed1", kbar=1.0, seq_flip=90.0)]
cmp_ = {n: (f, r) for n, _, f, r in matched_kbar_comparison(fake, "rfa_k4")}
assert cmp_["fixed3"] == (20.0, 10.0) and cmp_["fixed1"][1] is None
assert "rfa_k4" in format_table(rows)
print("T5 Wilson CI, net=help-harm, matched-k_bar interpolation, table formatting: ok")
print("\nALL FLIP TESTS PASSED")
