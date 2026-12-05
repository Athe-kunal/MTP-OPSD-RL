"""Check the padding-free (packed, cu_seqlens) forward against ground truth, and measure how much
the legacy padded forward distorts the student/teacher distributions.

Ground truth for row i = the model run on that row's real tokens alone (batch 1, no padding),
so positions are correct by construction. For every completion slot we compare the predicting
distribution from (a) the legacy padded forward (repo) and (b) the packed forward, against it.
Then a gradient check of soft-KL in packed mode against an exact fp32 packed reference.

Usage (from repo root):
  CUDA_VISIBLE_DEVICES=2 .venv/bin/python tests/gpu_packing_check.py \
      --rollouts outputs/bench_memory_once/rollouts_Qwen3-1.7B_B4_L4096.pt --L 1024
"""
import argparse
import json
import pathlib
import sys
import time
from collections import defaultdict
from types import MethodType, SimpleNamespace

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "mtp_opsd_rl"))
from opsd_trainer import OPSDTrainer, capture_final_hidden  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--rollouts", required=True)
p.add_argument("--L", type=int, default=1024)
p.add_argument("--temperature", type=float, default=1.1)
p.add_argument("--out", default="outputs/gpu_packing_check.json")
args = p.parse_args()
TAU = args.temperature
torch.manual_seed(0)
dev = torch.device("cuda")

data = torch.load(args.rollouts)
batch, completions, model_name = data["batch"], data["completions"][:, : args.L], data["model"]
tok = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name, dtype=torch.bfloat16, attn_implementation="flash_attention_2", use_cache=False).to(dev)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model = get_peft_model(model, LoraConfig(
    r=64, lora_alpha=128, lora_dropout=0.0, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
with torch.no_grad():
    for n, prm in model.named_parameters():
        if "lora_B" in n:
            prm.normal_(0, 1e-3)
model.train()
causal_lm = model.get_base_model()
W32 = causal_lm.lm_head.weight.detach().float()
lora_params = [prm for prm in model.parameters() if prm.requires_grad]

pad = tok.pad_token_id
s_ids = torch.cat([batch["student_prompts"], completions], 1)
t_ids = torch.cat([batch["teacher_prompts"], completions], 1)
labels = s_ids.clone()
for i, n in enumerate(batch["student_prompt_lengths_per_example"].tolist()):
    labels[i, :n] = -100
labels[labels == pad] = -100
inputs = {
    "student_input_ids": s_ids.to(dev), "student_attention_mask": (s_ids != pad).long().to(dev),
    "teacher_input_ids": t_ids.to(dev), "teacher_attention_mask": (t_ids != pad).long().to(dev),
    "labels": labels.to(dev),
    "student_prompt_length": batch["student_prompt_length"], "teacher_prompt_length": batch["teacher_prompt_length"],
}
sp, tp = inputs["student_prompt_length"], inputs["teacher_prompt_length"]
mask = inputs["labels"][:, sp:] != -100
report = {}


def make_stub(packed, soft_kl=True, fp32=True):
    s = SimpleNamespace(
        soft_kl=soft_kl, soft_kl_token_clip=None, soft_kl_log_kl=False, soft_kl_fp32=fp32, packed_attention=packed,
        beta=0.0, temperature=TAU, top_k_loss=None, use_thinking_machines_loss=False, jsd_token_clip=None,
        use_ema_teacher=False, fixed_teacher=True, accelerator=SimpleNamespace(unwrap_model=lambda m: m),
        _metrics={"train": defaultdict(list)}, generalized_jsd_loss=OPSDTrainer.generalized_jsd_loss)
    s._completion_forward = MethodType(OPSDTrainer._completion_forward, s)
    s._compute_hidden_state_loss = MethodType(OPSDTrainer._compute_hidden_state_loss, s)
    return s


def hidden(stub, role):
    ids, am, start = ((inputs["student_input_ids"], inputs["student_attention_mask"], sp) if role == "student"
                      else (inputs["teacher_input_ids"], inputs["teacher_attention_mask"], tp))
    ctx = model.disable_adapter() if role == "teacher" else torch.enable_grad()
    with ctx:
        return stub._completion_forward(model, ids, am, start, "hidden", causal_lm)


@torch.no_grad()
def ground_truth(role):
    """[B, C, d]: each row run alone on its real tokens (no padding)."""
    ids, am, start = ((inputs["student_input_ids"], inputs["student_attention_mask"], sp) if role == "student"
                      else (inputs["teacher_input_ids"], inputs["teacher_attention_mask"], tp))
    B, C = ids.shape[0], ids.shape[1] - start
    out = torch.zeros(B, C, W32.shape[1], device=dev, dtype=torch.bfloat16)
    ctx = model.disable_adapter() if role == "teacher" else torch.enable_grad()
    with ctx:
        for i in range(B):
            real = am[i].bool()
            seq = ids[i][real]
            with capture_final_hidden(causal_lm) as st:
                model(input_ids=seq[None], logits_to_keep=1)
            h = st[-1][0]                                   # [n_real, d]
            rank = real.long().cumsum(0) - 1                # rank of each padded slot among real tokens
            for t in range(start, ids.shape[1]):
                if real[t]:
                    out[i, t - start] = h[rank[t] - 1]
    return out


def dist_err(h_ref, h, name):
    """Mean per-token KL(p_ref || p) and max |log-prob diff| over valid completion slots."""
    with torch.no_grad():
        lr = F.log_softmax((h_ref.float()[mask] @ W32.T) / TAU, -1)
        lh = F.log_softmax((h.float()[mask] @ W32.T) / TAU, -1)
        kl = (lr.exp() * (lr - lh)).sum(-1)
        first = mask.float().argmax(1)                      # first completion slot of each row
        kl_first = []
        for i in range(mask.shape[0]):
            a = F.log_softmax((h_ref[i, first[i]].float() @ W32.T) / TAU, -1)
            b = F.log_softmax((h[i, first[i]].float() @ W32.T) / TAU, -1)
            kl_first.append((a.exp() * (a - b)).sum().item())
    rec = {"mean_token_kl": kl.mean().item(), "max_token_kl": kl.max().item(),
           "first_token_kl_per_row": [round(x, 4) for x in kl_first]}
    report[name] = rec
    print(f"{name:<34} mean KL(truth||x)={rec['mean_token_kl']:.3e}  max={rec['max_token_kl']:.3e}  "
          f"first-token KL per row={rec['first_token_kl_per_row']}")


print(f"B={s_ids.shape[0]} L={args.L} valid={int(mask.sum())}  "
      f"teacher gaps={(batch['teacher_prompt_length'] - batch['teacher_prompt_lengths_per_example']).tolist()}  "
      f"student gaps={(batch['student_prompt_length'] - batch['student_prompt_lengths_per_example']).tolist()}")
with torch.no_grad():
    for role in ("student", "teacher"):
        gt = ground_truth(role)
        dist_err(gt, hidden(make_stub(False), role), f"{role}: legacy padded vs truth")
        dist_err(gt, hidden(make_stub(True), role), f"{role}: packed vs truth")

# How different is the TEACHER SIGNAL (true KL objective) between legacy and packed?
with torch.no_grad():
    def kl_obj(packed):
        st = make_stub(packed)
        with model.disable_adapter():
            ht = hidden(st, "teacher")
        hs = hidden(st, "student")
        ls = F.log_softmax((hs.float()[mask] @ W32.T) / TAU, -1)
        lt = F.log_softmax((ht.float()[mask] @ W32.T) / TAU, -1)
        return (lt.exp() * (lt - ls)).sum(-1)
    kl_leg, kl_pack = kl_obj(False), kl_obj(True)
report["distillation_kl_mean"] = {"legacy": kl_leg.mean().item(), "packed": kl_pack.mean().item()}
print(f"per-token distillation KL mean: legacy={kl_leg.mean():.4f}  packed={kl_pack.mean():.4f}  "
      f"corr={torch.corrcoef(torch.stack([kl_leg, kl_pack]))[0,1]:.3f}")
first_slot = torch.zeros_like(mask)
first_slot[torch.arange(mask.shape[0]), mask.float().argmax(1)] = True
keep = ~first_slot[mask]
kl_l, kl_p = kl_leg[keep], kl_pack[keep]
report["distillation_kl_excl_first"] = {"legacy": kl_l.mean().item(), "packed": kl_p.mean().item(),
    "corr": torch.corrcoef(torch.stack([kl_l, kl_p]))[0, 1].item(),
    "spearman_like_top10pct_overlap": (lambda a, b, k: len(set(a.topk(k).indices.tolist()) & set(b.topk(k).indices.tolist())) / k)(kl_l, kl_p, max(1, len(kl_l) // 10))}
print("excluding first completion token:", {k: round(v, 4) for k, v in report["distillation_kl_excl_first"].items()})
for i in range(mask.shape[0]):
    rm = mask[i] & ~first_slot[i]
    off = mask[:i].sum().item()
    idx = torch.arange(int(mask[i].sum()), device=dev) + off
    idx = idx[1:]
    print(f"  row {i} (teacher gap {int(batch['teacher_prompt_length'] - batch['teacher_prompt_lengths_per_example'][i])}): "
          f"mean KL legacy={kl_leg[idx].mean():.4f} packed={kl_pack[idx].mean():.4f} corr={torch.corrcoef(torch.stack([kl_leg[idx], kl_pack[idx]]))[0,1]:.3f}")


# Gradient check, packed mode: soft-KL fp32 (trainer code) vs exact fp32 reference built from packed hiddens
def grads_of(fn):
    model.zero_grad(set_to_none=True)
    fn().backward()
    g = torch.cat([prm.grad.float().flatten() for prm in lora_params])
    model.zero_grad(set_to_none=True)
    return g


def ref_loss():
    st = make_stub(True)
    hs = hidden(st, "student")
    with torch.no_grad(), model.disable_adapter():
        ht = hidden(st, "teacher")
    ls = F.log_softmax((hs.float()[mask] @ W32.T) / TAU, -1)
    lt = F.log_softmax((ht.float()[mask] @ W32.T) / TAU, -1)
    return (lt.exp() * (lt - ls)).sum(-1).sum() / mask.sum()


g_ref, g_ref2 = grads_of(ref_loss), grads_of(ref_loss)
g_soft = grads_of(lambda: OPSDTrainer.compute_loss(make_stub(True), model, inputs))
for name, g in (("noise floor (ref vs ref)", g_ref2), ("packed soft-KL fp32 vs ref", g_soft)):
    cos = F.cosine_similarity(g_ref, g, 0).item(); rel = ((g - g_ref).norm() / g_ref.norm()).item()
    report[f"grad: {name}"] = {"cosine": cos, "rel": rel}
    print(f"grad {name:<28} cos={cos:.6f} rel={rel:.2e}")

# explicit path runs in packed mode too
loss_exp = OPSDTrainer.compute_loss(make_stub(True, soft_kl=False), model, inputs)
print(f"explicit packed path ran: loss={loss_exp.item():.4f}")

# speed: legacy vs packed soft-KL forward+backward
for packed in (False, True):
    ts = []
    for _ in range(3):
        model.zero_grad(set_to_none=True); torch.cuda.synchronize(); t0 = time.time()
        OPSDTrainer.compute_loss(make_stub(packed), model, inputs).backward(); torch.cuda.synchronize()
        ts.append(time.time() - t0)
    report[f"time_s packed={packed}"] = sorted(ts)[1]
    print(f"soft-KL fwd+bwd packed={packed}: {sorted(ts)[1]:.2f}s")

pathlib.Path(args.out).write_text(json.dumps(report, indent=2))
