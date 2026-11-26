"""GPU check: soft-KL + candidate-set clip (B, C, D) vs OPSD's explicit per-entry clipped KL.

Gradients summed over the rollouts (each sequence normalized by its length) and compared by cosine / norm ratio with
two references: `ref` = OPSD's loss in fp32 (ideal), `ref_bf16` = OPSD's loss as its trainer computes it (bf16 logits).
Measured parameters (--params): `lora` = all LoRA A/B matrices of --adapter (what training updates; requires
--adapter), `ov` = full o_proj + v_proj weights (cheap proxy used in report §6.6).
Usage: CUDA_VISIBLE_DEVICES=3 .venv/bin/python tests/gpu_set_clip_check.py 32 --groups 4 --rollouts R.pt \
           [--adapter ckpt --params lora]
"""
import pathlib, sys
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src" / "mtp_opsd_rl"))
from opsd_trainer import capture_final_hidden  # noqa: E402
from soft_kl import soft_kl_loss  # noqa: E402

import argparse
ap = argparse.ArgumentParser(); ap.add_argument("n_seq", type=int, nargs="?", default=16)
ap.add_argument("--groups", type=int, default=1, help="split the rollouts into this many disjoint groups")
ap.add_argument("--adapter", default=None, help="LoRA checkpoint for the student; teacher = base (adapter disabled)")
ap.add_argument("--rollouts", default="outputs/kl_proxy/rollouts_Qwen3-1.7B_B64_L4096_natural.pt",
                help="rollouts saved by scripts/gen_once.py (any dataset: --env)")
ap.add_argument("--params", choices=["ov", "lora"], default="ov")
A = ap.parse_args()
assert A.params == "ov" or A.adapter, "--params lora needs --adapter"
TAU, CLIP, N_SEQ = 1.1, 0.05, A.n_seq
d = torch.load(A.rollouts)
tok = AutoTokenizer.from_pretrained(d["model"]); THINK = tok.convert_tokens_to_ids("<think>")
m = AutoModelForCausalLM.from_pretrained(d["model"], dtype=torch.bfloat16, attn_implementation="flash_attention_2").cuda().eval()
if A.adapter:
    from peft import PeftModel
    m = PeftModel.from_pretrained(m, A.adapter, is_trainable=True).eval()
for n, p in m.named_parameters():
    p.requires_grad_(("lora_" in n) if A.params == "lora" else (("o_proj" in n or "v_proj" in n) and "weight" in n and "lora_" not in n))
params = [p for p in m.parameters() if p.requires_grad]
base = m.get_base_model() if A.adapter else m
W = base.lm_head.weight.detach()


def hid(ids, grad, teacher=False):
    import contextlib
    ctx = m.disable_adapter() if (teacher and A.adapter) else contextlib.nullcontext()
    with capture_final_hidden(base) as st, torch.set_grad_enabled(grad), ctx:
        m(input_ids=ids[None].cuda(), logits_to_keep=1)
    return st[-1][0]


def flat(gs):
    return torch.cat([g.float().flatten() for g in gs])


KEYS = ["ref", "ref_bf16", "B", "noextra", "C", "D", "N"]
acc = [{k: 0 for k in KEYS} for _ in range(A.groups)]
for i in range(N_SEQ):
    c = d["completions"][i][d["completions"][i] != tok.pad_token_id][:1024]
    sp = d["batch"]["student_prompts"][i][: d["batch"]["student_prompt_lengths_per_example"][i]]
    tp = d["batch"]["teacher_prompts"][i][: d["batch"]["teacher_prompt_lengths_per_example"][i]]
    ht = hid(torch.cat([tp, c]), False, teacher=True)[len(tp) - 1: -1]
    hs = hid(torch.cat([sp, c]), True)[len(sp) - 1: -1]
    labels = c.cuda()
    lp = F.log_softmax((hs.float() @ W.float().T) / TAU, -1)
    lq = F.log_softmax((ht.float() @ W.float().T) / TAU, -1)
    ref = F.kl_div(lp, lq, reduction="none", log_target=True).clamp(max=CLIP).sum() / len(c)
    g = {"ref": flat(torch.autograd.grad(ref, params, retain_graph=True))}
    del lp, lq, ref
    # OPSD as its trainer computes it: bf16 logits, temperature and log-softmax on bf16 (generalized_jsd_loss)
    lp16 = F.log_softmax((hs @ W.T) / TAU, -1)
    lq16 = F.log_softmax((ht @ W.T) / TAU, -1)
    ref16 = F.kl_div(lp16, lq16, reduction="none", log_target=True).clamp(max=CLIP).sum() / len(c)
    g["ref_bf16"] = flat(torch.autograd.grad(ref16, params, retain_graph=True))
    del lp16, lq16, ref16
    st = {}
    g["B"] = flat(torch.autograd.grad(soft_kl_loss(W, hs, ht, labels, fp32=True, tau=TAU, set_clip_k=20, set_clip=CLIP,
                                                   set_clip_extra_ids=[THINK], stats=st), params, retain_graph=True))
    g["C"] = flat(torch.autograd.grad(soft_kl_loss(W, hs, ht, labels, fp32=True, tau=TAU, set_clip_k=20, set_clip=CLIP,
                                                   set_clip_extra_ids=[THINK], set_clip_teacher_k=5), params, retain_graph=True))
    g["D"] = flat(torch.autograd.grad(soft_kl_loss(W, hs, ht, labels, fp32=True, tau=TAU, set_clip_k=0, set_clip=CLIP,
                                                   set_clip_teacher_k=5), params, retain_graph=True))
    g["N"] = flat(torch.autograd.grad(soft_kl_loss(W, hs, ht, labels, fp32=True, tau=TAU, set_clip_k=0, set_clip=CLIP,
                                                   set_clip_teacher_eps=0.01, set_clip_cap=256), params, retain_graph=True))
    g["noextra"] = flat(torch.autograd.grad(soft_kl_loss(W, hs, ht, labels, fp32=True, tau=TAU, set_clip_k=20,
                                                         set_clip=CLIP), params))
    print(f"seq {i}: cos(B, ref)={F.cosine_similarity(g['B'], g['ref'], 0):.4f}  rel={((g['B']-g['ref']).norm()/g['ref'].norm()):.4f}"
          f"  cos(C, ref)={F.cosine_similarity(g['C'], g['ref'], 0):.4f}  cos(no <think>, ref)={F.cosine_similarity(g['noextra'], g['ref'], 0):.4f}  stats={ {k: round(v, 3) for k, v in st.items()} }", flush=True)
    grp = acc[i * A.groups // N_SEQ]
    for k in KEYS:
        grp[k] = grp[k] + g[k]
    del g
def report(a, label):
    for r in ("ref", "ref_bf16"):
        out = {k: (F.cosine_similarity(a[k], a[r], 0).item(), (a[k].norm() / a[r].norm()).item()) for k in KEYS if k != r}
        print(f"{label} vs {r}: " + "  ".join(f"{k} cos={c:.4f} norm={n:.2f}" for k, (c, n) in out.items()), flush=True)


print()
for gi, a in enumerate(acc):
    report(a, f"group {gi} ({N_SEQ // A.groups} seqs)")
report({k: sum(a[k] for a in acc) for k in KEYS}, f"all {N_SEQ} seqs")
