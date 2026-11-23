"""Can a free per-token quantity stand in for the per-token forward KL when deciding what to clip?

For every completion token of real OPSD rollouts (student = model without the solution, teacher = same
model with the solution, thinking template; i.e. the paper's non-thinking recipe at step 0) we compute:
  ground truth : forward KL(q||p) per token (full vocabulary, fp32)
  free proxies : CE_S = -log p(x), CE_T = -log q(x), log-ratio = CE_T - CE_S (= log p(x) - log q(x)), |log-ratio|
  reference    : student / teacher entropy (NOT free: needs the full vocabulary)
and measure how well each proxy ranks tokens by KL (Spearman) and recovers the tokens a per-token clip
would remove (AUROC; precision/recall at the clip set size; share of total KL captured).

Usage (from repo root):
  CUDA_VISIBLE_DEVICES=3 .venv/bin/python src/mtp_opsd_rl/scripts/kl_proxy_study.py \
      --rollouts outputs/kl_proxy/rollouts_Qwen3-1.7B_B64_L4096_natural.pt [--adapter <ckpt>]
"""
import argparse
import json
import pathlib
import sys

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from opsd_trainer import capture_final_hidden  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--rollouts", required=True)
p.add_argument("--adapter", default=None, help="optional LoRA checkpoint for the student (teacher = base)")
p.add_argument("--temperature", type=float, default=1.1)
p.add_argument("--out", default="outputs/kl_proxy/study.json")
a = p.parse_args()
TAU = a.temperature
dev = torch.device("cuda")

d = torch.load(a.rollouts)
batch, comps, name = d["batch"], d["completions"], d["model"]
tok = AutoTokenizer.from_pretrained(name)
pad = tok.pad_token_id
base = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(dev).eval()
student = base
if a.adapter:
    from peft import PeftModel
    student = PeftModel.from_pretrained(base, a.adapter).eval()
W = base.lm_head.weight.detach().float() if not a.adapter else student.get_base_model().lm_head.weight.detach().float()


@torch.no_grad()
def hidden(model, ids):
    causal = model.get_base_model() if hasattr(model, "get_base_model") else model
    with capture_final_hidden(causal) as st:
        model(input_ids=ids[None].to(dev), logits_to_keep=1)
    return st[-1][0]


cols = {k: [] for k in ["kl_fwd", "kl_rev", "ce_s", "ce_t", "h_s", "h_t", "first", "rel_pos"]}
for i in range(comps.shape[0]):
    c = comps[i][comps[i] != pad]
    if len(c) == 0:
        continue
    sp = batch["student_prompts"][i][: batch["student_prompt_lengths_per_example"][i]]
    tp = batch["teacher_prompts"][i][: batch["teacher_prompt_lengths_per_example"][i]]
    hs = hidden(student, torch.cat([sp, c]))[len(sp) - 1 : -1]          # predicts each completion token
    if a.adapter:
        with student.disable_adapter():
            ht = hidden(student, torch.cat([tp, c]))[len(tp) - 1 : -1]
    else:
        ht = hidden(base, torch.cat([tp, c]))[len(tp) - 1 : -1]
    x = c.to(dev)
    for s in range(0, len(c), 1024):                                       # chunked, fp32
        lp = F.log_softmax((hs[s:s + 1024].float() @ W.T) / TAU, -1)
        lq = F.log_softmax((ht[s:s + 1024].float() @ W.T) / TAU, -1)
        pp, qq = lp.exp(), lq.exp()
        xi = x[s:s + 1024, None]
        cols["kl_fwd"].append((qq * (lq - lp)).sum(-1).cpu())
        cols["kl_rev"].append((pp * (lp - lq)).sum(-1).cpu())
        cols["ce_s"].append(-lp.gather(-1, xi)[:, 0].cpu())
        cols["ce_t"].append(-lq.gather(-1, xi)[:, 0].cpu())
        cols["h_s"].append(-(pp * lp).sum(-1).cpu())
        cols["h_t"].append(-(qq * lq).sum(-1).cpu())
        n = lp.shape[0]
        cols["first"].append(torch.tensor([s + j == 0 for j in range(n)]))
        cols["rel_pos"].append(torch.arange(s, s + n).float() / len(c))
    print(f"row {i}: {len(c)} tokens", flush=True)

T = {k: torch.cat(v) for k, v in cols.items()}
T["log_ratio"] = T["ce_t"] - T["ce_s"]          # log p(x) - log q(x): one-sample reverse-KL estimate
T["abs_log_ratio"] = T["log_ratio"].abs()
T["pos_log_ratio"] = T["log_ratio"].clamp(min=0)


def rank(v):
    r = torch.empty_like(v)
    r[v.argsort()] = torch.arange(len(v), dtype=v.dtype)
    return r


def spearman(a_, b_):
    return torch.corrcoef(torch.stack([rank(a_), rank(b_)]))[0, 1].item()


def auroc(score, pos):
    r = rank(score)
    n1, n0 = pos.sum().item(), (~pos).sum().item()
    return ((r[pos].sum() - n1 * (n1 - 1) / 2) / (n1 * n0)).item()


PROXIES = {"CE_S (student surprise)": "ce_s", "CE_T (teacher surprise)": "ce_t", "log p(x) - log q(x)": "log_ratio",
           "|log p(x) - log q(x)|": "abs_log_ratio", "max(log p - log q, 0)": "pos_log_ratio",
           "[ref] student entropy": "h_s", "[ref] teacher entropy": "h_t", "[ref] reverse KL": "kl_rev"}
res = {"n_tokens": len(T["kl_fwd"]), "kl_quantiles": {}, "subsets": {}}
kl = T["kl_fwd"]
res["kl_quantiles"] = {q: kl.quantile(q).item() for q in (0.5, 0.76, 0.9, 0.99)}
res["first_token_kl_mean"] = kl[T["first"]].mean().item()
res["first_token_share_of_kl"] = (kl[T["first"]].sum() / kl.sum()).item()
for subset, m in (("all tokens", torch.ones_like(T["first"])), ("excluding first token", ~T["first"])):
    k = kl[m]
    out = {}
    for label, key in PROXIES.items():
        v = T[key][m]
        row = {"spearman": spearman(v, k)}
        for frac in (0.10, 0.24):
            thr = k.quantile(1 - frac)
            pos = k > thr
            sel = v >= v.quantile(1 - frac)                 # proxy picks the same number of tokens
            row[f"auroc_top{int(frac*100)}"] = auroc(v, pos)
            row[f"precision_top{int(frac*100)}"] = (sel & pos).sum().item() / max(1, sel.sum().item())
            row[f"kl_mass_captured_top{int(frac*100)}"] = (k[sel].sum() / k[pos].sum()).item()
        out[label] = row
    res["subsets"][subset] = out

pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
pathlib.Path(a.out).write_text(json.dumps(res, indent=2))
print(f"\ntokens={res['n_tokens']}  KL quantiles (50/76/90/99%): " + ", ".join(f"{v:.3g}" for v in res["kl_quantiles"].values())
      + f"  | first token: mean KL {res['first_token_kl_mean']:.2f}, {res['first_token_share_of_kl']:.1%} of all KL")
for subset, out in res["subsets"].items():
    print(f"\n### {subset}\n| proxy | Spearman vs KL | AUROC top10% | precision top10% | KL mass top10% | AUROC top24% | precision top24% | KL mass top24% |")
    print("|---|---|---|---|---|---|---|---|")
    for label, r in out.items():
        print(f"| {label} | {r['spearman']:.3f} | {r['auroc_top10']:.3f} | {r['precision_top10']:.2f} | {r['kl_mass_captured_top10']:.2f} | "
              f"{r['auroc_top24']:.3f} | {r['precision_top24']:.2f} | {r['kl_mass_captured_top24']:.2f} |")
