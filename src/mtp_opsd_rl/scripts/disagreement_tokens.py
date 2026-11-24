"""Which tokens carry the largest teacher/student disagreement d = |log p(x) - log q(x)| (no KL computed)?

Usage: CUDA_VISIBLE_DEVICES=3 .venv/bin/python src/mtp_opsd_rl/scripts/disagreement_tokens.py \
         --rollouts outputs/kl_proxy/rollouts_Qwen3-1.7B_B64_L4096_natural.pt [--adapter CKPT] [--top 0.10]
"""
import argparse, json, pathlib, re, sys
from collections import Counter, defaultdict
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from opsd_trainer import capture_final_hidden  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--rollouts", required=True); p.add_argument("--adapter", default=None)
p.add_argument("--top", type=float, default=0.10); p.add_argument("--temperature", type=float, default=1.1)
p.add_argument("--out", default="outputs/kl_proxy/disagreement_tokens.json")
p.add_argument("--save_tokens", default=None, help="also save per-token records (row, pos, tok, d, lp, lq, cat) here (.pt)")
a = p.parse_args()
dev = torch.device("cuda")
d = torch.load(a.rollouts); batch, comps = d["batch"], d["completions"]
tok = AutoTokenizer.from_pretrained(d["model"]); pad = tok.pad_token_id
base = AutoModelForCausalLM.from_pretrained(d["model"], dtype=torch.bfloat16).to(dev).eval()
student = base
if a.adapter:
    from peft import PeftModel
    student = PeftModel.from_pretrained(base, a.adapter).eval()
W = (student.get_base_model() if a.adapter else base).lm_head.weight.detach().float()

@torch.no_grad()
def logp_of(model, prompt, c):
    causal = model.get_base_model() if hasattr(model, "get_base_model") else model
    with capture_final_hidden(causal) as st:
        model(input_ids=torch.cat([prompt, c])[None].to(dev), logits_to_keep=1)
    h = st[-1][0][len(prompt) - 1 : -1].float()
    out = []
    for s in range(0, len(c), 1024):   # CE of the sampled token only (the softmax normalizer, no KL)
        out.append(-F.cross_entropy((h[s:s+1024] @ W.T) / a.temperature, c[s:s+1024].to(dev), reduction="none"))
    return torch.cat(out).cpu()

recs = []
for i in range(comps.shape[0]):
    c = comps[i][comps[i] != pad]
    sp = batch["student_prompts"][i][: batch["student_prompt_lengths_per_example"][i]]
    tp = batch["teacher_prompts"][i][: batch["teacher_prompt_lengths_per_example"][i]]
    lps = logp_of(student, sp, c)
    if a.adapter:
        with student.disable_adapter():
            lqs = logp_of(student, tp, c)
    else:
        lqs = logp_of(base, tp, c)
    for j in range(len(c)):
        recs.append({"row": i, "pos": j, "id": int(c[j]), "lp": float(lps[j]), "lq": float(lqs[j])})

STYLE = {"wait", "but", "so", "hmm", "alternatively", "actually", "however", "let", "okay", "now", "then", "first",
         "next", "also", "maybe", "perhaps", "therefore", "thus", "hence", "well", "again", "check", "verify", "think",
         "we", "i", "the", "this", "that", "here", "to", "is", "a", "of", "and", "it", "us"}
def category(t, pos):
    s = t.strip().lower()
    if pos == 0: return "first completion token"
    if t in ("</think>", "<think>", "<|im_end|>", "<|endoftext|>"): return "special tag"
    if s == "": return "whitespace/newline"
    if re.fullmatch(r"[\d\.,]+", s): return "number"
    if re.fullmatch(r"[\\\$\^\_\{\}\(\)\[\]\+\-\*/=<>|!,:;\.~'\"`#&%]+", s) or s.startswith("\\"): return "math/LaTeX/punct/markdown"
    if re.fullmatch(r"[a-z]", s): return "single-letter variable"
    if s in STYLE: return "discourse/filler word"
    return "other word/subword"

for r in recs:
    r["tok"] = tok.decode([r["id"]]); r["d"] = abs(r["lp"] - r["lq"]); r["cat"] = category(r["tok"], r["pos"])
n = len(recs); k = int(a.top * n)
ranked = sorted(recs, key=lambda r: -r["d"]); top = ranked[:k]
cat_all, cat_top = Counter(r["cat"] for r in recs), Counter(r["cat"] for r in top)
print(f"tokens={n}, top {a.top:.0%} = {k} tokens (d >= {top[-1]['d']:.3f})\n")
print("| category | share of all tokens | share of top-disagreement tokens | enrichment | in top: teacher dislikes it (log p > log q) |")
print("|---|---|---|---|---|")
for c_, m in cat_top.most_common():
    dislike = sum(1 for r in top if r["cat"] == c_ and r["lp"] > r["lq"]) / m
    print(f"| {c_} | {cat_all[c_]/n:.1%} | {m/k:.1%} | {(m/k)/(cat_all[c_]/n):.1f}x | {dislike:.0%} |")
print("\nmost frequent tokens in the top set (count; mean d; % where teacher dislikes the student's token):")
tc = Counter(r["tok"] for r in top)
for t, m in tc.most_common(25):
    rs = [r for r in top if r["tok"] == t]
    print(f"  {t!r:>14}  n={m:<4} d={sum(r['d'] for r in rs)/m:5.2f}  teacher-dislikes={sum(r['lp']>r['lq'] for r in rs)/m:.0%}")
print("\nexamples in context (student wrote [[token]]; p = student prob, q = teacher prob):")
rows = {}
for r in recs: rows.setdefault(r["row"], []).append(r)
shown = 0
for r in ranked:
    if r["pos"] == 0 or r["cat"] in ("whitespace/newline",): continue
    seq = rows[r["row"]]; j = r["pos"]
    left = "".join(x["tok"] for x in seq[max(0, j-25):j]).replace("\n", " ⏎ ")
    right = "".join(x["tok"] for x in seq[j+1:j+12]).replace("\n", " ⏎ ")
    print(f"  d={r['d']:.1f} p={torch.tensor(r['lp']).exp():.3f} q={torch.tensor(r['lq']).exp():.3f} | …{left[-110:]}[[{r['tok']}]]{right[:60]}…")
    shown += 1
    if shown >= 12: break
pathlib.Path(a.out).write_text(json.dumps({"categories_all": cat_all, "categories_top": cat_top, "top_tokens": tc.most_common(50)}, indent=1))
if a.save_tokens:
    torch.save(recs, a.save_tokens)
    print(f"saved per-token records to {a.save_tokens}")
