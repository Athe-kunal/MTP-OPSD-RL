"""Offline screening: which KL-free soft-KL variant best imitates OPSD's per-vocab-entry clipped KL gradient?

Reference (analysis only, never used in training): OPSD loss  sum_v clamp(q_v (log q_v - log p_v), max=c) per token,
whose gradient w.r.t. the (tempered) student logits is  g_clip = Q_A p - q_A  (A = entries NOT clipped).

Candidates (all trainable with the CE trick, no vocabulary tensor kept for backward, no KL computed):
  soft            p - q                                   (plain soft-KL = unclipped forward KL)
  mix(lam)        p - q_lam,  q_lam ∝ p^(1-lam) q^lam     (teacher hidden h_s + lam (h_t - h_s))
  adapt(k)        mix with per-token lam_t = min(1, k / d_t),  d_t = |log p(x) - log q(x)|  (from the CE pair)
  w(k)            (p - q) / (1 + d_t / k)                 (smooth per-token weight)
  thr0.3, dirdown earlier 0/1 token rules (reference)

Metrics
  per-token cosine(g_candidate, g_clip) in logit space (weighted by |g_clip|, and over tokens where the clip binds)
  parameter-space cosine of the summed gradient over all sequences (o_proj + v_proj weights of every layer),
  i.e. the direction an optimizer step would actually take; plus norm ratio.
  clip statistics: how often it binds, |C|, Q_C, whether C holds the teacher's top token / the sampled token.

Student = base model at step 0 (or --adapter); completions truncated to --maxc tokens as in training.
Usage: CUDA_VISIBLE_DEVICES=3 .venv/bin/python src/mtp_opsd_rl/scripts/clip_proxy_screen.py
"""
import argparse
import json
import pathlib
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from opsd_trainer import capture_final_hidden  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--rollouts", default="outputs/kl_proxy/rollouts_Qwen3-1.7B_B64_L4096_natural.pt")
p.add_argument("--adapter", default=None)
p.add_argument("--maxc", type=int, default=1024)
p.add_argument("--clip", type=float, default=0.05)
p.add_argument("--temperature", type=float, default=1.1)
p.add_argument("--n_seqs", type=int, default=64)
p.add_argument("--out", default="outputs/kl_proxy/clip_proxy_screen.json")
p.add_argument("--mask_first", action="store_true", help="drop the first completion token (template artifact) from all gradients")
a = p.parse_args()
TAU, C = a.temperature, a.clip
dev = torch.device("cuda")
torch.manual_seed(0)

d = torch.load(a.rollouts)
batch, comps, name = d["batch"], d["completions"], d["model"]
from transformers import AutoTokenizer  # noqa: E402
pad = AutoTokenizer.from_pretrained(name).pad_token_id
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, attn_implementation="flash_attention_2").to(dev)
if a.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
model.eval()
for n_, prm in model.named_parameters():
    prm.requires_grad_(("o_proj" in n_ or "v_proj" in n_) and "weight" in n_)
params = [prm for prm in model.parameters() if prm.requires_grad]
W = model.lm_head.weight.detach().float()
print(f"param-space metric over {sum(x.numel() for x in params)/1e6:.0f}M params", flush=True)

LAMS = [0.9, 0.75, 0.6, 0.5, 0.4, 0.3]
KS_ADAPT = [0.1, 0.2, 0.3, 0.5, 1.0]
KS_W = [0.1, 0.3, 1.0]
IS_CAPS = ["inf", 3]
KS_SET = [1, 5, 20]   # exact clip restricted to candidate set K (student top-k / teacher top-k)   # importance-weight caps for the sampled-token clip correction
METHODS = (["clip", "soft"] + [f"mix{l}" for l in LAMS] + [f"adapt{k}" for k in KS_ADAPT]
           + [f"w{k}" for k in KS_W] + ["thr0.3", "dirdown"] + [f"is{c}" for c in IS_CAPS]
           + [f"setS{k}" for k in KS_SET] + [f"setT{k}" for k in KS_SET] + ["setST20"])


def candidate_grads(lp, lq, x):
    """Per-token gradients w.r.t. tempered student logits, [N, V] each (fp32)."""
    pp, qq = lp.exp(), lq.exp()
    e = qq * (lq - lp)
    clipped = e > C
    QC = (qq * clipped).sum(-1, keepdim=True)
    g = {"clip": (1 - QC) * pp - qq * (~clipped)}
    g["soft"] = pp - qq
    lpx, lqx = lp.gather(-1, x[:, None])[:, 0], lq.gather(-1, x[:, None])[:, 0]
    signed = lpx - lqx
    dt = signed.abs()
    for l in LAMS:
        g[f"mix{l}"] = pp - F.softmax(lp + l * (lq - lp), -1)
    for k in KS_ADAPT:
        lam = (k / dt.clamp_min(1e-6)).clamp(max=1.0)[:, None]
        g[f"adapt{k}"] = pp - F.softmax(lp + lam * (lq - lp), -1)
    for k in KS_W:
        g[f"w{k}"] = g["soft"] / (1 + dt / k)[:, None]
    g["thr0.3"] = g["soft"] * (dt <= 0.3)[:, None]
    g["dirdown"] = g["soft"] * (signed > 0)[:, None]
    # KL-free sampled-token estimate of the clip correction (q_C - Q_C p) = sum_{v in C} q_v (e_v - p):
    # with x ~ p it is  w (e_x - p),  w = q(x)/p(x) * 1[q(x) log(q(x)/p(x)) > c]  -- uses only the CE pair.
    lqx_ = lqx
    in_c = (lqx_.exp() * (lqx_ - lpx)) > C
    ratio = (lqx_ - lpx).exp()
    ex = F.one_hot(x, lp.shape[-1]).to(pp.dtype)
    for cap in IS_CAPS:
        w = (ratio if cap == "inf" else ratio.clamp(max=float(cap))) * in_c
        g[f"is{cap}"] = g["soft"] + w[:, None] * (ex - pp)
    del ex
    # Exact per-entry clip on a small candidate set K: p_v, q_v for v in K need only |K| lm_head rows plus the
    # two logsumexps, which the CE pair already provides (lse = CE(x) + z_x). Correction = q_{C∩K} - Q_{C∩K} p.
    def set_corr(K):
        m = torch.zeros_like(clipped).scatter_(-1, K, True) & clipped
        qm = qq * m
        return g["soft"] + qm - qm.sum(-1, keepdim=True) * pp
    topS = lp.topk(max(KS_SET), -1).indices
    topT = lq.topk(max(KS_SET), -1).indices
    for k in KS_SET:
        g[f"setS{k}"] = set_corr(torch.cat([topS[:, :k], x[:, None]], -1))
        g[f"setT{k}"] = set_corr(torch.cat([topT[:, :k], x[:, None]], -1))
    g["setST20"] = set_corr(torch.cat([topS, topT, x[:, None]], -1))
    covS = (qq * clipped).gather(-1, topS).sum(-1) / QC[:, 0].clamp_min(1e-12)
    covT = (qq * clipped).gather(-1, topT).sum(-1) / QC[:, 0].clamp_min(1e-12)
    top = lq.argmax(-1)
    stats = {"binds": clipped.any(-1), "nC": clipped.sum(-1), "QC": QC[:, 0],
             "top_in_C": clipped.gather(-1, top[:, None])[:, 0], "x_in_C": clipped.gather(-1, x[:, None])[:, 0],
             "loss_clip": e.clamp(max=C).sum(-1), "kl": e.sum(-1), "dt": dt,
             "x_clipped": in_c, "is_w": ratio * in_c, "covS20": covS, "covT20": covT}
    return g, stats


def hidden(ids, grad):
    with capture_final_hidden(model) as st, torch.set_grad_enabled(grad):
        model(input_ids=ids[None].to(dev), logits_to_keep=1)
    return st[-1][0]


acc = {m: [torch.zeros_like(x, dtype=torch.float32) for x in params] for m in METHODS}
tok = {k: [] for k in ["first"] + [f"cos_{m}" for m in METHODS] + [f"gn_{m}" for m in METHODS]}
cs = {k: [] for k in ["binds", "nC", "QC", "top_in_C", "x_in_C", "loss_clip", "kl", "dt", "x_clipped", "is_w", "covS20", "covT20"]}
n_tok = 0
t0 = time.time()
for i in range(min(a.n_seqs, comps.shape[0])):
    c = comps[i][comps[i] != pad][: a.maxc]
    if len(c) == 0:
        continue
    sp = batch["student_prompts"][i][: batch["student_prompt_lengths_per_example"][i]]
    tp = batch["teacher_prompts"][i][: batch["teacher_prompt_lengths_per_example"][i]]
    ht = hidden(torch.cat([tp, c]), False)[len(tp) - 1: -1].float()
    hs = hidden(torch.cat([sp, c]), True)[len(sp) - 1: -1]
    x = c.to(dev)
    with torch.no_grad():
        lp = F.log_softmax((hs.detach().float() @ W.T) / TAU, -1)
        lq = F.log_softmax((ht @ W.T) / TAU, -1)
        g, st = candidate_grads(lp, lq, x)
        gc = g["clip"]
        gcn = gc.norm(dim=-1)
        for m in METHODS:
            tok[f"cos_{m}"].append(F.cosine_similarity(g[m], gc, dim=-1).cpu())
            tok[f"gn_{m}"].append(g[m].norm(dim=-1).cpu())
        f = torch.zeros(len(c), dtype=torch.bool); f[0] = True
        tok["first"].append(f)
        for k in cs:
            cs[k].append(st[k].float().cpu())
        gh = {m: ((g[m] @ W) / TAU).to(hs.dtype) for m in METHODS}
        if a.mask_first:
            for m in METHODS:
                gh[m][0] = 0   # dLoss/dh_s per token (sum over tokens)
        del lp, lq, g, gc
    for j, m in enumerate(METHODS):
        grads = torch.autograd.grad(hs, params, grad_outputs=gh[m], retain_graph=j < len(METHODS) - 1)
        for A_, G_ in zip(acc[m], grads):
            A_ += G_.float()
    n_tok += len(c)
    del hs, ht, gh
    print(f"seq {i}: {len(c)} tok, {time.time()-t0:.0f}s", flush=True)

T = {k: torch.cat(v) for k, v in tok.items()}
S = {k: torch.cat(v) for k, v in cs.items()}
first, binds = T["first"], S["binds"].bool()
gcn = T["gn_clip"]


def flat(m):
    return torch.cat([x.flatten() for x in acc[m]])


ref = flat("clip")
res = {"mask_first": a.mask_first, "n_tokens": n_tok, "clip": C, "tau": TAU, "maxc": a.maxc, "adapter": a.adapter,
       "clip_stats": {
           "frac_tokens_clip_binds": binds.float().mean().item(),
           "frac_tokens_clip_binds_excl_first": binds[~first].float().mean().item(),
           "mean_nC_when_binds": S["nC"][binds].mean().item(),
           "frac_nC_eq_1_when_binds": (S["nC"][binds] == 1).float().mean().item(),
           "mean_QC_when_binds": S["QC"][binds].mean().item(),
           "frac_teacher_top_in_C_when_binds": S["top_in_C"][binds].mean().item(),
           "frac_sampled_x_in_C_when_binds": S["x_in_C"][binds].mean().item(),
           "first_token_binds": binds[first].float().mean().item(),
           "mean_kl": S["kl"].mean().item(), "mean_clipped_loss": S["loss_clip"].mean().item(),
           "frac_tokens_sampled_x_clipped": S["x_clipped"].mean().item(),
           "is_weight_quantiles_when_x_clipped": [S["is_w"][S["x_clipped"].bool()].quantile(q).item() for q in (0.5, 0.9, 0.99)],
           "clipped_mass_in_student_top20_when_binds": S["covS20"][binds].mean().item(),
           "clipped_mass_in_teacher_top20_when_binds": S["covT20"][binds].mean().item(),
           "share_of_clip_grad_norm_on_binding_tokens": (gcn[binds].pow(2).sum() / gcn.pow(2).sum()).item(),
       },
       "methods": {}}
for m in METHODS:
    cos = T[f"cos_{m}"]
    v = flat(m)
    res["methods"][m] = {
        "param_cos": F.cosine_similarity(v, ref, dim=0).item(),
        "param_norm_ratio": (v.norm() / ref.norm()).item(),
        "tok_cos_wmean": ((cos * gcn).sum() / gcn.sum()).item(),
        "tok_cos_wmean_binding": ((cos * gcn)[binds].sum() / gcn[binds].sum()).item(),
        "tok_cos_wmean_excl_first": ((cos * gcn)[~first].sum() / gcn[~first].sum()).item(),
        "tok_cos_median": cos.median().item(),
    }
pathlib.Path(a.out).write_text(json.dumps(res, indent=2))
torch.save({"cos_soft": T["cos_soft"], "binds": binds, "first": first, "dt": S["dt"], "QC": S["QC"], "gn_clip": gcn,
            "gn_soft": T["gn_soft"]}, pathlib.Path(a.out).with_suffix(".tokens.pt"))
print("\n" + json.dumps(res["clip_stats"], indent=1))
print("\n| method | param-space cos | norm ratio | token cos (wtd) | token cos, clip binds | token cos excl. first |")
print("|---|---|---|---|---|---|")
for m, r in res["methods"].items():
    print(f"| {m} | {r['param_cos']:.3f} | {r['param_norm_ratio']:.2f} | {r['tok_cos_wmean']:.3f} | "
          f"{r['tok_cos_wmean_binding']:.3f} | {r['tok_cos_wmean_excl_first']:.3f} |")
