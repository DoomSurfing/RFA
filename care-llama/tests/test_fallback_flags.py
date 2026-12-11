import importlib.util, os, subprocess, sys, tempfile
import torch, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{ROOT}/src")
from tiny import tiny_model
import moe_lora as new

src = subprocess.run(["git", "-C", ROOT, "show", "0963513:src/moe_lora.py"], capture_output=True, text=True, check=True).stdout
path = os.path.join(tempfile.mkdtemp(), "moe_lora_qwen_original.py"); open(path, "w").write(src)
spec = importlib.util.spec_from_file_location("moe_lora_qwen_original", path); old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)

def build(mod, arch):
    m = tiny_model(arch); st = mod.MoEState(mod.FixedTopKGate(2))
    torch.manual_seed(7); mod.inject_moe_lora(m, st, N=4, r=2, alpha=4, dropout=0.0)
    g = torch.Generator().manual_seed(11)
    for x in m.modules():
        if isinstance(x, mod.MoELoRALinear):
            x.B.data.copy_(torch.randn(x.B.shape, generator=g) * 0.1); x.router.data.copy_(torch.randn(x.router.shape, generator=g))
    st.collect_aux = True; m.train(); return m, st

ids = torch.randint(0, 200, (2, 10), generator=torch.Generator().manual_seed(5))
for arch in ("qwen2", "llama"):
    (mo, so), (mn, sn) = build(old, arch), build(new, arch)
    lo, ln = mo(input_ids=ids, labels=ids), mn(input_ids=ids, labels=ids)
    assert torch.equal(lo.logits, ln.logits) and torch.equal(lo.loss, ln.loss) and torch.equal(so.aux_loss(), sn.aux_loss()), arch
    (lo.loss + 0.01 * so.aux_loss()).backward(); (ln.loss + 0.01 * sn.aux_loss()).backward()
    for (a, pa), (b, pb) in zip(mo.named_parameters(), mn.named_parameters()):
        assert a == b and (pa.grad is None) == (pb.grad is None) and (pa.grad is None or torch.equal(pa.grad, pb.grad)), a
    assert sn.z_terms == [] and sn.z_loss() == 0.0
    print(f"T1 {arch}: patched layer with flags OFF is bit-identical to the original Qwen-tree moe_lora (logits, loss, aux, every gradient): ok")

st = new.MoEState(new.FixedTopKGate(2)); base = torch.nn.Linear(32, 64, bias=False)
L = new.MoELoRALinear(base, st, 6, 4, alpha=8, dropout=0.0, name="t")
with torch.no_grad(): L.B.normal_(0, 0.1); L.router.normal_(0, 1.0)
x = torch.randn(3, 5, 32); mask = torch.ones(3, 5, dtype=torch.bool); mask[1, 3:] = False; st.token_mask = mask
L.train(); st.reset(); L(x); assert st.z_terms == [] and st.z_loss() == 0.0
st.collect_z = True; st.reset(); L(x); z = st.z_loss()
ref = torch.logsumexp(F.linear(x, L.router)[mask], -1).pow(2).mean(); assert torch.allclose(z, ref, atol=1e-6), (z, ref)
x2 = x.clone(); x2[1, 3:] = 100.0; st.reset(); L(x2); assert torch.allclose(st.z_loss(), z, atol=1e-6), "padding tokens leaked into z-loss"
L.eval(); st.reset(); L(x); assert st.z_terms == [], "z-loss must be inert in eval"
L.train(); st.reset(); L.zero_grad(); L(x); st.z_loss().backward(); g = L.router.grad; assert g is not None and g.abs().sum() > 0
with torch.no_grad(): L.router -= 1e-3 * g
st.reset(); L(x); assert st.z_loss() < z, "a gradient step on z-loss must reduce it"
print("T2 z-loss: equals explicit logsumexp^2 over real tokens, padding excluded, inert in eval, reaches the router, descent reduces it: ok")

s = open(f"{ROOT}/scripts/06_train.py").read()
assert s.count("args.lr") >= 4 and '"--lr"' in s and '"--z_coef"' in s and "state.collect_z = args.z_coef > 0" in s and "z_coef=args.z_coef" in s
q = open(f"{ROOT}/scripts/run_train_queue.sh").read(); assert "${TRAIN_EXTRA:-}" in q and "EXTRA=[" in q and "--skip_mult 0.0 --no_watchdog" in q
print("T3 train script has --lr/--z_coef wired into schedule, optimizer, loss and checkpoint config; queue logs TRAIN_EXTRA: ok")
print("\nFALLBACK FLAG TESTS PASSED")
