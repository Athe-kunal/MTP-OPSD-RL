"""GPU check: soft_kl_loss(set_clip_k=20, set_clip_extra_ids=[<think>]) vs OPSD's explicit per-entry clipped KL.
Real Qwen3-1.7B, real rollouts (completions cut to 1024), fp32 loss math, gradients on o_proj + v_proj weights.
Usage: CUDA_VISIBLE_DEVICES=3 .venv/bin/python tests/gpu_set_clip_check.py
"""
import pathlib, sys
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src" / "mtp_opsd_rl"))
from opsd_trainer import capture_final_hidden  # noqa: E402
from soft_kl import soft_kl_loss  # noqa: E402

TAU, CLIP, N_SEQ = 1.1, 0.05, int(sys.argv[1]) if len(sys.argv) > 1 else 16
d = torch.load("outputs/kl_proxy/rollouts_Qwen3-1.7B_B64_L4096_natural.pt")
tok = AutoTokenizer.from_pretrained(d["model"]); THINK = tok.convert_tokens_to_ids("<think>")
m = AutoModelForCausalLM.from_pretrained(d["model"], dtype=torch.bfloat16, attn_implementation="flash_attention_2").cuda().eval()
for n, p in m.named_parameters():
    p.requires_grad_(("o_proj" in n or "v_proj" in n) and "weight" in n)
params = [p for p in m.parameters() if p.requires_grad]
W = m.lm_head.weight.detach()


def hid(ids, grad):
    with capture_final_hidden(m) as st, torch.set_grad_enabled(grad):
        m(input_ids=ids[None].cuda(), logits_to_keep=1)
    return st[-1][0]


def flat(gs):
    return torch.cat([g.float().flatten() for g in gs])


acc = {"ref": 0, "B": 0, "noextra": 0, "C": 0}
for i in range(N_SEQ):
    c = d["completions"][i][d["completions"][i] != tok.pad_token_id][:1024]
    sp = d["batch"]["student_prompts"][i][: d["batch"]["student_prompt_lengths_per_example"][i]]
    tp = d["batch"]["teacher_prompts"][i][: d["batch"]["teacher_prompt_lengths_per_example"][i]]
    ht = hid(torch.cat([tp, c]), False)[len(tp) - 1: -1]
    hs = hid(torch.cat([sp, c]), True)[len(sp) - 1: -1]
    labels = c.cuda()
    lp = F.log_softmax((hs.float() @ W.float().T) / TAU, -1)
    lq = F.log_softmax((ht.float() @ W.float().T) / TAU, -1)
    ref = F.kl_div(lp, lq, reduction="none", log_target=True).clamp(max=CLIP).sum() / len(c)
    g = {"ref": flat(torch.autograd.grad(ref, params, retain_graph=True))}
    del lp, lq, ref
    st = {}
    g["B"] = flat(torch.autograd.grad(soft_kl_loss(W, hs, ht, labels, fp32=True, tau=TAU, set_clip_k=20, set_clip=CLIP,
                                                   set_clip_extra_ids=[THINK], stats=st), params, retain_graph=True))
    g["C"] = flat(torch.autograd.grad(soft_kl_loss(W, hs, ht, labels, fp32=True, tau=TAU, set_clip_k=20, set_clip=CLIP,
                                                   set_clip_extra_ids=[THINK], set_clip_teacher_k=5), params, retain_graph=True))
    g["noextra"] = flat(torch.autograd.grad(soft_kl_loss(W, hs, ht, labels, fp32=True, tau=TAU, set_clip_k=20,
                                                         set_clip=CLIP), params))
    print(f"seq {i}: cos(B, ref)={F.cosine_similarity(g['B'], g['ref'], 0):.4f}  rel={((g['B']-g['ref']).norm()/g['ref'].norm()):.4f}"
          f"  cos(C, ref)={F.cosine_similarity(g['C'], g['ref'], 0):.4f}  cos(no <think>, ref)={F.cosine_similarity(g['noextra'], g['ref'], 0):.4f}  stats={ {k: round(v, 3) for k, v in st.items()} }", flush=True)
    for k in acc:
        acc[k] = acc[k] + g[k]
print(f"\nsummed over {N_SEQ} seqs: cos(B, ref)={F.cosine_similarity(acc['B'], acc['ref'], 0):.4f}  "
      f"norm ratio={acc['B'].norm()/acc['ref'].norm():.3f}  |  without <think>: cos={F.cosine_similarity(acc['noextra'], acc['ref'], 0):.4f}"
      f" norm ratio={acc['noextra'].norm()/acc['ref'].norm():.3f}  |  C (+teacher top-5): cos={F.cosine_similarity(acc['C'], acc['ref'], 0):.4f}"
      f" norm ratio={acc['C'].norm()/acc['ref'].norm():.3f}")
