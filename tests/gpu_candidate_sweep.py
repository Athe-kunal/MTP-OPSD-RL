"""Candidate-set sweep for the exact per-entry clip (report §7.3): teacher nucleus (1-eps) vs fixed teacher top-5 (D).

For each completion token, OPSD's clipped gradient w.r.t. the tempered student logits is
    g = (p - q) + (q_C - Q_C p),          C = {v : q_v log(q_v / p_v) > clip}
and the candidate-set version replaces C by C ∩ K. Its error q_{C\\K} - Q_{C\\K} p has L1 norm <= 2 Q_{C\\K}
<= 2 (1 - q(K)). With K = teacher nucleus covering 1 - eps, the per-token error is therefore <= 2 eps.

Measured per rule (all rules also contain the sampled token, as in soft_kl.set_clip_correction):
  per token  : |K|, teacher mass q(K), share of clipped teacher mass captured, L1 error vs the bound 2(1 - q(K)),
               aggregate relative L2 error sqrt(sum |err|^2 / sum |g|^2), how often the nucleus hits the cap
  parameters : cosine and norm ratio of the summed gradient on all LoRA A/B parameters vs OPSD's (fp32 reference),
               loss normalized per micro-batch of 4 rollouts by its valid tokens (as in training)
Setup (agreed): base model, fresh LoRA as in training (r64, alpha 128, dropout 0.05, 7 modules, seed 0; B = 0 so only
B gets gradient), eval mode (dropout off), teacher = same model with the adapter disabled, fp32 loss math,
unpacked per-sequence forward. Rollouts from scripts/gen_once.py (step 0, training sampler).

Usage: CUDA_VISIBLE_DEVICES=2 .venv/bin/python tests/gpu_candidate_sweep.py --rollouts R.pt --out outputs/candidate_sweep/<env>
"""
import argparse
import json
import pathlib
import sys

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src" / "mtp_opsd_rl"))
from opsd_trainer import capture_final_hidden  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rollouts", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n_seq", type=int, default=128)
ap.add_argument("--groups", type=int, default=4)
ap.add_argument("--micro_batch", type=int, default=4)
ap.add_argument("--maxc", type=int, default=1024)
ap.add_argument("--cap", type=int, default=256)
ap.add_argument("--eps", type=float, nargs="+", default=[0.1, 0.05, 0.01])
ap.add_argument("--topk", type=int, default=5)
A = ap.parse_args()
TAU, CLIP = 1.1, 0.05
RULES = [f"nucleus{e}" for e in A.eps] + [f"top{A.topk}"]

d = torch.load(A.rollouts)
tok = AutoTokenizer.from_pretrained(d["model"])
torch.manual_seed(0)
base = AutoModelForCausalLM.from_pretrained(d["model"], dtype=torch.bfloat16, attn_implementation="flash_attention_2").cuda()
m = get_peft_model(base, LoraConfig(r=64, lora_alpha=128, lora_dropout=0.05, task_type="CAUSAL_LM",
                                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
m.eval()
params = [p for n, p in m.named_parameters() if p.requires_grad]
W = base.lm_head.weight.detach()
Wf = W.float()
print(f"LoRA params: {sum(p.numel() for p in params)/1e6:.1f}M", flush=True)


def hid(ids, grad, teacher):
    import contextlib
    ctx = m.disable_adapter() if teacher else contextlib.nullcontext()
    with capture_final_hidden(base) as st, torch.set_grad_enabled(grad), ctx:
        m(input_ids=ids[None].cuda(), logits_to_keep=1)
    return st[-1][0]


rows = []
for i in range(min(A.n_seq, d["completions"].shape[0])):
    c = d["completions"][i][d["completions"][i] != tok.pad_token_id][: A.maxc]
    if len(c):
        rows.append((i, c))
mb_tokens = {}
for j, (i, c) in enumerate(rows):
    mb_tokens[j // A.micro_batch] = mb_tokens.get(j // A.micro_batch, 0) + len(c)

KEYS = ["ref"] + RULES
acc = [{k: None for k in KEYS} for _ in range(A.groups)]
stats = {r: {k: [] for k in ["size", "mass", "captured", "l1_err", "bound", "err_sq", "ref_sq", "cap_hit"]} for r in RULES}
binds_all = []
for j, (i, c) in enumerate(rows):
    sp = d["batch"]["student_prompts"][i][: d["batch"]["student_prompt_lengths_per_example"][i]]
    tp = d["batch"]["teacher_prompts"][i][: d["batch"]["teacher_prompt_lengths_per_example"][i]]
    ht = hid(torch.cat([tp, c]), False, True)[len(tp) - 1: -1].float()
    hs = hid(torch.cat([sp, c]), True, False)[len(sp) - 1: -1]
    x = c.cuda()
    norm = mb_tokens[j // A.micro_batch]
    with torch.no_grad():
        lp = F.log_softmax((hs.detach().float() @ Wf.T) / TAU, -1)
        lq = F.log_softmax((ht @ Wf.T) / TAU, -1)
        p, q = lp.exp(), lq.exp()
        C = q * (lq - lp) > CLIP
        QC = (q * C).sum(-1)
        g = {"ref": (1 - QC)[:, None] * p - q * ~C}
        binds_all.append(C.any(-1).cpu())
        top_q, top_i = q.topk(A.cap, -1)
        cum = top_q.cumsum(-1)
        xs = torch.zeros_like(C).scatter_(-1, x[:, None], True)
        for r in RULES:
            K = xs.clone()
            if r.startswith("nucleus"):
                eps = float(r[len("nucleus"):])
                n_need = (cum < 1 - eps).sum(-1) + 1                        # smallest prefix reaching 1 - eps
                hit = n_need > A.cap
                n_take = n_need.clamp(max=A.cap)
                K |= torch.zeros_like(C).scatter_(-1, top_i, torch.arange(A.cap, device=C.device)[None] < n_take[:, None])
                stats[r]["cap_hit"].append(hit.float().cpu())
            else:
                K |= torch.zeros_like(C).scatter_(-1, top_i[:, : A.topk], True)
                stats[r]["cap_hit"].append(torch.zeros(len(c)))
            CK = C & K
            qCK = q * CK
            g[r] = (p - q) + qCK - qCK.sum(-1, keepdim=True) * p
            err = g[r] - g["ref"]
            s = stats[r]
            s["size"].append(K.sum(-1).float().cpu())
            s["mass"].append((q * K).sum(-1).cpu())
            s["captured"].append(torch.where(QC > 0, qCK.sum(-1) / QC.clamp_min(1e-30), torch.ones_like(QC)).cpu())
            s["l1_err"].append(err.abs().sum(-1).cpu())
            s["bound"].append((2 * (1 - (q * K).sum(-1))).cpu())
            s["err_sq"].append(err.pow(2).sum(-1).cpu())
            s["ref_sq"].append(g["ref"].pow(2).sum(-1).cpu())
        gh = {k: ((v @ Wf) / TAU / norm).to(hs.dtype) for k, v in g.items()}
        del lp, lq, p, q, C, g, top_q, top_i, cum
    grp = acc[j * A.groups // len(rows)]
    for t, k in enumerate(KEYS):
        grads = torch.autograd.grad(hs, params, grad_outputs=gh[k], retain_graph=t < len(KEYS) - 1)
        v = torch.cat([gg.float().flatten() for gg in grads])
        grp[k] = v if grp[k] is None else grp[k] + v
    del hs, ht, gh
    if j % 16 == 0:
        print(f"seq {j}/{len(rows)}", flush=True)

binds = torch.cat(binds_all)
res = {"rollouts": A.rollouts, "n_seq": len(rows), "n_tokens": int(binds.numel()), "clip_binds_frac": binds.float().mean().item(),
       "setup": vars(A), "rules": {}}
for r in RULES:
    S = {k: torch.cat(v) for k, v in stats[r].items()}
    b = binds
    res["rules"][r] = {
        "set_size_mean": S["size"].mean().item(), "set_size_p50": S["size"].median().item(),
        "set_size_p99": S["size"].quantile(0.99).item(), "cap_hit_frac": S["cap_hit"].mean().item(),
        "teacher_mass_mean": S["mass"].mean().item(),
        "clipped_mass_captured_when_binds": S["captured"][b].mean().item() if b.any() else 1.0,
        "tokens_fully_captured_when_binds": (S["captured"][b] > 1 - 1e-6).float().mean().item() if b.any() else 1.0,
        "l1_err_mean": S["l1_err"].mean().item(), "l1_err_max": S["l1_err"].max().item(),
        "bound_violations": int((S["l1_err"] > S["bound"] + 1e-4).sum()),
        "rel_l2_err_when_binds": (S["err_sq"][b].sum() / S["ref_sq"][b].sum()).sqrt().item() if b.any() else 0.0,
        "rel_l2_err_all": (S["err_sq"].sum() / S["ref_sq"].sum()).sqrt().item(),
        "param_cos": F.cosine_similarity(sum(g[r] for g in acc), sum(g["ref"] for g in acc), 0).item(),
        "param_norm_ratio": (sum(g[r] for g in acc).norm() / sum(g["ref"] for g in acc).norm()).item(),
        "param_cos_groups": [F.cosine_similarity(g[r], g["ref"], 0).item() for g in acc],
    }
out = pathlib.Path(A.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.with_suffix(".json").write_text(json.dumps(res, indent=1))
lines = [f"rollouts {A.rollouts}: {len(rows)} seqs, {res['n_tokens']} tokens, clip binds on {100*res['clip_binds_frac']:.1f}% of tokens", "",
         "| rule | set size mean / p50 / p99 | cap hit | teacher mass in K | clipped mass captured (binding tokens) | "
         "binding tokens fully captured | L1 err mean / max | bound violations | rel L2 err binding / all | LoRA cos (all / groups) | norm ratio |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
for r, v in res["rules"].items():
    lines.append(f"| {r} | {v['set_size_mean']:.1f} / {v['set_size_p50']:.0f} / {v['set_size_p99']:.0f} | {100*v['cap_hit_frac']:.2f}% | "
                 f"{v['teacher_mass_mean']:.4f} | {v['clipped_mass_captured_when_binds']:.4f} | {100*v['tokens_fully_captured_when_binds']:.1f}% | "
                 f"{v['l1_err_mean']:.2e} / {v['l1_err_max']:.2e} | {v['bound_violations']} | {v['rel_l2_err_when_binds']:.3f} / {v['rel_l2_err_all']:.3f} | "
                 f"{v['param_cos']:.4f} / {' '.join(f'{x:.3f}' for x in v['param_cos_groups'])} | {v['param_norm_ratio']:.3f} |")
out.with_suffix(".md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
