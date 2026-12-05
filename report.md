# Soft-KL OPSD — Memory and KL-Clipping Analysis

Applying the **KL gradient-recovery trick** (Teoh 2026, *Multi-Token Prediction Done Right*) to
**OPSD** (Zhao et al. 2026, *Self-Distilled Reasoner*): the forward-KL gradient is obtained from two
hard-label cross-entropies on the post-norm hidden states, so no full-vocabulary logit tensor is
kept for backward.

Last updated: 2026-11-21. Model: Qwen3-1.7B + LoRA r=64 (attention + MLP; `lm_head` frozen), bf16,
flash-attention 2, gradient checkpointing, batch 4 per device, A100 80 GB.

---

## 1. Memory and speed of the loss

One fixed batch of real rollouts (4 × 4096 tokens, generated once with vLLM and `ignore_eos`,
truncated to L), one forward+backward of the trainer's actual `compute_loss`. "Delta" = memory the
loss adds on top of the model weights. Scripts: `src/mtp_opsd_rl/scripts/gen_once.py`,
`bench_loss_memory.py`; results in `outputs/bench_memory_once/`.

| L (completion tokens) | explicit KL (repo) delta GB | soft-KL bf16 delta GB | soft-KL fp32 delta GB | explicit s | soft-KL bf16 s | soft-KL fp32 s |
|---|---|---|---|---|---|---|
| 1024 | 14.27 | **2.34** | 3.55 | 1.27 | 1.26 | 2.04 |
| 2048 | 26.33 | **2.91** | 4.11 | 2.14 | 2.14 | 3.71 |
| 4096 | 50.45 | **5.60** | 5.60 | 4.59 | 4.00 | 7.15 |

- **Saving: 4–6× at 1024, 6–9× at 2048, 9× at 4096.**
- Explicit grows ~12 GB per 1024 completion tokens: it keeps several full-vocabulary (151,936) logit
  tensors alive for backward, and HF computes logits over the *whole* teacher sequence, including the
  long reference-solution prompt. Soft-KL uses `logits_to_keep=1` and chunked, checkpointed CEs
  (one `[1024, V]` chunk alive at a time), so it grows only with ordinary activations.
- fp32 soft-KL (exact gradient) adds a fixed ~1.2 GB (fp32 copy of `lm_head`) and makes the loss
  ~1.6× slower; in training that was ~10% per step (64 vs 58 s/step at 1024). bf16 soft-KL is as fast
  as explicit.
- Cross-check: end-to-end training at 1024 measured 13.6–14.1 GB (explicit) and 2.35 GB (soft-KL) for
  the loss, matching the isolated benchmark.

![Loss memory vs completion length](docs/assets/figures/fig1_loss_memory.png)

## 2. End-to-end: what fits on an 80 GB GPU

In a real OPSD run, vLLM (colocated, 60% of the GPU) + model already hold ≈ 50.5 GB before the loss.

| Completion tokens | explicit KL (repo) | soft-KL |
|---|---|---|
| 1024 | trains (loss adds ~14 GB, ≈ 65 GB total) | trains (loss adds ~2.3 GB) |
| 2048 | **OOM** — process reached 75.5 GB, failed allocating 2.3 GB in the first loss step | **trains**, 61.9 GB |
| 4096 | **OOM** — failed allocating 4.6 GB more | **trains**, 69.5 GB (non-thinking); 64–67 GB per GPU (thinking student, 2-GPU DDP) |

So on this hardware the repo's loss is capped at 1024 completion tokens; soft-KL removes that cap.

**Thinking-student training runs** (packed forward, batch 4 per device, measured per micro-step during real training; `outputs/think_sweep/logs/`):

| Run | Completion cap | loss adds | peak allocated | peak reserved | s/step |
|---|---|---|---|---|---|
| OPSD (explicit, repo clip) | 1024 | **12.1 GB** | 62.6 GB | 63.8 GB | 53 (1 GPU) |
| soft-KL fp32 (+ KL logging) | 1024 | **4.7 GB** | 55.2 GB | 56.0 GB | 61 (1 GPU) |
| soft-KL fp32 (+ KL logging) | 4096 | **6.4 GB** | 56.9 GB | 58.5 GB | 124 (2-GPU DDP) |

Soft-KL at 4096 tokens needs about half the loss memory of OPSD at 1024. OPSD at 4096 is not run (OOM at batch 4, §2 table).
Logs: `outputs/opsd_1.7b/logs/oomcheck_explicit_len{2048,4096}.log`.

---

## 3. KL clipping

### 3.1 What the repo's clip actually does

All released OPSD scripts use `--beta 0` (forward KL $D_{KL}(q\,\|\,p)$, teacher q, student p) and
`--jsd_token_clip` (0.05 / 0.06 for thinking scripts, 1e-6 / 1e-7 for non-thinking).
`F.kl_div(..., reduction="none")` returns `[B, C, V]` and `jsd.clamp(max=c)` caps **each vocabulary
entry** $q_v\log(q_v/p_v)$ independently — not each token's KL. (The docstring says "per-token
divergence values"; the README says "per-token point-wise KL clipping", so the entry-wise behaviour may
be intentional.) Consequences:

- **It is not a KL.** Only positive entries are capped, so the clipped sum can go negative. In our
  repo-recipe training run the clipped loss went from 0.008 to **−0.013** over 100 steps.
- **Gradient.** With $A$ = unclipped entries and $Q_A=\sum_{v\in A}q_v$, the gradient w.r.t. the
  student logits is $\tfrac1\tau(Q_A\,p - q\odot\mathbb 1_A) = Q_A\cdot\tfrac1\tau(p - q_A/Q_A)$: a
  pull toward a *truncated, renormalized* teacher. For a clipped entry $v$ (teacher puts far more mass
  than student) the update is $z_v \mathrel{-}= Q_A p_v$ — pushed **down** via normalization, i.e.
  away from the teacher on the most informative entries (derivation; not separately verified).
- **It shrinks the gradient a lot:** repo-recipe grad norm ≈ 0.04 vs ≈ 0.25 for the true KL on the
  same rollouts.
- At 1e-6 / 1e-7 nearly every positive entry is clipped.
- **The CE trick cannot reproduce it:** two CEs can only produce "softmax(W·h) minus a target of the
  form softmax(W·h′)", and a truncated teacher is not of that form. Reproducing it exactly would need
  an explicit (chunked) computation of the clipped gradient instead of the trick.

### 3.2 Per-token KL is heavy-tailed

On real rollouts (4093 completion tokens): mean 0.15, **median 1.1e-4**, q90 0.21, max 42. Most
tokens have near-zero teacher/student disagreement; a minority carries almost all of the signal.

### 3.3 Per-token clipping with soft-KL

Soft-KL supports a true **per-token** clip (`--soft_kl_token_clip c`): $\mathrm{clamp}(KL_i, \max=c)$
has zero gradient exactly when $KL_i > c$, so clipping is an on/off mask per token.

- **Job 1 — decide the mask:** a `no_grad` pass computes each token's KL value over the **full
  vocabulary**, 1024 tokens at a time (`per_token_forward_kl`): a few `[1024, V]` tensors (~2 GB)
  exist transiently, nothing is kept for backward, the output is N numbers.
- **Job 2 — the gradient:** clipped tokens get label −100 and drop out of both CEs; the rest get the
  exact KL gradient. Clipped tokens stay in the denominator, matching `clamp`.
- **Cost:** two extra no-grad `h @ Wᵀ` matmuls per chunk; zero extra when true-KL logging
  (`--soft_kl_log_kl`) is already on, since it is the same pass. Measured: 59 s/step with clip vs
  ~61 s/step without.
- **Accuracy** (LoRA gradients vs exact clamped per-token KL, fp32): clip at q90 (10% clipped)
  cos 0.99996, rel 0.90% (noise floor 0.63%); clip at q50 (stress) cos 0.99982, rel 1.97% (floor 0.66%).
  In bf16 the clipped regimes degrade (cos 0.92 at q50) — use `--soft_kl_fp32`.
- **Observation:** with c = 0.05, **24% of tokens are clipped and ~94% of the gradient norm disappears**
  (grad norm 0.25 → 0.014 at step 1). The high-KL minority drives almost all of the distillation
  signal — the "style tokens dominate" concern, measured with a true per-token clip.

### 3.4 Clipping vs gradient-norm clipping

`max_grad_norm` rescales the whole summed gradient (fixes step size, not direction); token clipping
removes tokens before the sum (changes direction). With AdamW, a uniform rescaling of the gradient
barely changes the step size anyway, so the two are not substitutes.

---

## 4. Thinking-student experiment: OPSD@1024 vs soft-KL@1024 vs soft-KL@4096

**Setup.** Qwen3-1.7B, OpenThoughts math 30k, thinking-mode student **and** teacher (templates match),
packed forward (padding fix), LoRA r=64, effective batch 32, 100 steps. OPSD = repo loss (explicit forward KL,
per-entry clip 0.05, lr 5e-6); soft-KL = exact forward KL, no clip, fp32 CEs, lr 2e-6. Single training run each.

**Eval.** Step-100 checkpoints, AIME24 + AIME25 + HMMT25 (90 problems) in one vLLM call per model, LoRA served
unmerged, thinking mode, Avg@12, T=1.0, top-p 0.95, 38,912 new tokens (`src/mtp_opsd_rl/eval/eval_combined.py`).
Base model from the earlier per-benchmark eval with the same protocol (base is not trained, so the padding fix
does not affect it). Raw results: `outputs/think_sweep/eval_combined/`.

**Training rollouts.** At 1024 tokens a thinking rollout almost never finishes (closes `</think>`: OPSD 0.7%,
soft-KL 4.0%), so both 1024 runs distill only the opening of the reasoning. At 4096, 56.5% close `</think>` and
44.7% reach a `\boxed{}` answer — the only run trained on complete reasoning.

### Results (Avg@12 %, pass@12 / maj@12)

| Model | AIME24 | AIME25 | HMMT25 | **all 90** | mean tokens | truncated at 38.9k | deliberation markers / 1k tok |
|---|---|---|---|---|---|---|---|
| base | 49.2 (77/73) | 34.2 (63/47) | 23.6 (57/27) | **35.6** (66/49) | 18.5k | — | 16.3 |
| OPSD, 1024 | 43.9 (80/70) | 30.8 (60/40) | 25.0 (53/30) | **33.2** (64/47) | 21.2k | 6.8% | **10.4** |
| soft-KL, 1024 | 43.6 (77/63) | 32.5 (60/37) | 19.2 (40/23) | **31.8** (59/41) | 14.8k | 0.3% | 16.9 |
| soft-KL, 4096 | 39.7 (73/47) | 29.4 (53/37) | 22.2 (47/27) | **30.5** (58/37) | 14.4k | 0.1% | 16.0 |

Paired per-problem comparison over all 90 problems (Avg@12 points, 95% bootstrap CI; `*` excludes 0):

| Comparison | diff | 95% CI | problems better / worse |
|---|---|---|---|
| OPSD@1024 − base | −2.4 | [−5.6, +0.6] | 21 / 25 |
| soft-KL@1024 − base | −3.9 * | [−6.8, −1.0] | 18 / 29 |
| soft-KL@4096 − base | −5.2 * | [−8.2, −2.4] | 11 / 35 |
| soft-KL@1024 − OPSD@1024 | −1.5 | [−4.6, +1.6] | 22 / 28 |
| soft-KL@4096 − OPSD@1024 | −2.8 * | [−5.6, −0.0] | 13 / 30 |
| soft-KL@4096 − soft-KL@1024 | −1.3 | [−3.9, +1.3] | 19 / 30 |

### Reading

- **Thinking-mode self-distillation hurts the thinking model.** All three recipes score below base; the two
  soft-KL runs significantly so. This matches "Rethinking On-Policy Self-Distillation for Thinking Models"
  (arXiv 2607.05184), which reports OPSD lowering accuracy for thinking models (Qwen3-1.7B: −6.4 points).
- **The two losses change behaviour in opposite directions.** True forward KL (soft-KL) **shortens** reasoning
  by ~20% (18.5k → 14.4–14.8k tokens) while keeping the deliberation-marker rate (~16/1k tokens), i.e. fewer
  total verification steps per answer — consistent with the "full solutions compress responses" effect in that
  paper. The repo's per-entry clipped loss **lengthens** reasoning (21.2k, 6.8% hit the 38.9k cap) but cuts
  deliberation markers by 36% (16.3 → 10.4 per 1k tokens).
- **Longer distillation context did not help.** soft-KL@4096 vs @1024: −1.3 [−3.9, +1.3] — no significant
  difference (so no significant degradation from 4× context either), but no gain, despite the 4096 run being
  the only one distilled on complete reasoning traces.
- **Memory claim stands independently of accuracy:** soft-KL@4096 trains with ~half the loss memory of OPSD@1024
  (§2).

**Caveats.** One training run per recipe (CIs cover evaluation sampling only); step 100 only; OPSD and soft-KL
use different learning rates (repo 5e-6 vs 2e-6) and different objectives (clipped vs true KL), so OPSD vs
soft-KL is a recipe comparison, not a loss-implementation comparison (the implementation equivalence is
established by the gradient tests). Base numbers come from a separate eval run (different sampling seed).

### Non-thinking runs (trained, not yet evaluated)

Soft-KL with the paper's non-thinking student (teacher on the thinking template) learns a format artifact: it
starts answers with a stray `</think>` — 0% → 28.6% of rollouts by steps 75–99 at 1024, 0% → 55.4% at 4096;
OPSD 0% (its clip caps the large first-token divergence). Expected cause: the student/teacher template mismatch in
the paper's default recipe; true KL copies it. Check answer extraction for these runs when evaluating them.

---

## 5. Paper-recipe experiment: non-thinking student, thinking-mode eval (in progress)

From 2026-11-22 the project follows the OPSD paper's headline protocol: **train with a non-thinking student,
evaluate in thinking mode**. (Thinking-student training, §4, lowered accuracy for every recipe and was dropped.)

### Setup vs the paper (`run_opsd_1b.sh`)

| Setting | Paper | OPSD baseline (ours) | Soft-KL runs (ours) |
|---|---|---|---|
| Student / teacher template | non-thinking / thinking | same | same |
| Loss | explicit forward KL, per-entry clip 0.05 | same | **soft-KL: exact forward KL, no clip, fp32 CEs** (the variable under test) |
| LR | 5e-6 | 5e-6 | **5e-6 (matched, drop-in comparison)** |
| LoRA, τ, top-p / top-k, fixed teacher, steps | r64/α128, 1.1, 0.95 / 20, yes, 100 | same | same |
| Completion cap | 1024 | 1024 | 1024 and 4096 |
| Effective batch | 32 (4 GPUs × 4 × 2) | 32 (1 GPU × 4 × 8) | 32 (1 GPU × 4 × 8; 4096: 2-GPU DDP × 4 × 4) |
| Eval | thinking, Avg@12, 38,912 tok, AIME24/25 + HMMT25 | same (90 problems, one vLLM call, LoRA unmerged) | same |

Differences from the paper: (1) **packed forward** — the repo's right-padded prompts make RoPE positions jump over
the padding (teacher gaps ~1000 positions) and predict the first completion token of shorter prompts from a PAD
position; `--packed_attention` (flash-attn varlen, default on) fixes both; (2) constant
LR instead of linear decay over ~28k steps (99.6% of peak at step 100 — effectively identical); (3) one GPU with
8× accumulation instead of 4 GPUs with 2× (same effective batch, different rollout sampling).

**Why lr 5e-6 for soft-KL:** a matched learning rate makes OPSD vs soft-KL a clean drop-in comparison (only the
loss differs) and avoids test-set tuning. An earlier soft-KL choice of 2e-6 had been picked on AIME24 (a test
benchmark) and under the buggy padded forward; those 2e-6 non-thinking runs were deleted and their evals stopped.

**Rollout lengths (non-thinking, per sample):** median ~1.07k tokens; >1024: ~50%; >2048: ~18%; hit 4096: ~5%.
So **1024 truncates about half of the training answers; 4096 is effectively uncapped.** (2048 was dropped.)

### Training (100 steps each, all finished)

| Run | true KL first 10 → last 10 | grad norm first 10 → last 10 | stray `</think>` in rollouts, steps 0–24 / 25–49 / 50–74 / 75–99 |
|---|---|---|---|
| OPSD 1024 | — (clipped loss 0.004 → −0.016) | 0.036 → 0.017 | 0% / 0% / 0% / 0% |
| soft-KL 1024, lr 5e-6 | 0.160 → 0.083 | 0.253 → 0.100 | 0% / **82%** / **94%** / 75% |
| soft-KL 4096, lr 5e-6 | 0.133 → 0.067 | 0.392 → 0.112 | 1% / **89%** / **92%** / 79% |

### The template artifact (diagnosed)

At the first completion position the two roles see different templates and make opposite predictions
(base Qwen3-1.7B, 4 training problems — identical for all four):

| | prompt ends with | first-token prediction |
|---|---|---|
| student (non-thinking template) | `assistant\n<think>\n\n</think>\n\n` | `We` = 1.00 |
| teacher (thinking template) | `assistant\n` | **`<think>` = 1.00** |

So every rollout's first token carries a forward KL of roughly −log p_student(`<think>`) ≈ 15–20 nats (a typical
token: ~0.1). The true KL (soft-KL) follows this huge per-sequence gradient and the student learns to open its
answer with a stray `</think>`; a higher LR learns it faster (2e-6: 29–55% late in training; 5e-6: 75–94% from
step 25). **OPSD's per-entry clip caps exactly this entry**, hence 0%. This is a property of the paper's default
recipe (student/teacher template mismatch), not of our implementation, but it confounds OPSD vs soft-KL.

Possible fixes, not yet applied: exclude the first completion token from the loss in both methods (keeps teacher
thinking, which the MIT re-analysis found drives OPSD's gains), or match templates (README's non-thinking
variant). **Decision (2026-11-22): evaluate the exact paper recipe first**, then decide on the fix.

### Evaluation results (step 100, thinking mode, 90 problems, Avg@12)

Evals ran 2026-11-22 17:10 → 2026-11-23 04:11 (GPUs 0, 2, 3). Raw: `outputs/think_sweep/eval_combined/`,
analysis: `analysis_paper_recipe.md`.

| Model | AIME24 | AIME25 | HMMT25 | **all 90** | mean tokens | truncated at 38.9k |
|---|---|---|---|---|---|---|
| base | 49.2 (77/73) | 34.2 (63/47) | 23.6 (57/27) | **35.6** (66/49) | 18.5k | 1.1% |
| **OPSD 1024 (paper recipe)** | **55.3** (80/73) | **41.9** (70/57) | **27.8** (50/30) | **41.7** (67/53) | 21.5k | 2.1% |
| soft-KL 1024, lr 5e-6 | 48.9 (77/67) | 34.4 (57/40) | 24.7 (47/30) | **36.0** (60/46) | 17.6k | 0.4% |
| soft-KL 4096, lr 5e-6 | 47.8 (77/73) | 34.2 (63/43) | 22.8 (50/23) | **34.9** (63/47) | 16.1k | 0.3% |
| *paper, OPSD 1.7B (best checkpoint)* | *57.2* | *43.9* | *29.2* | *43.4* (base 37.1) | | |

(cells: Avg@12, with pass@12 / maj@12)

| Comparison (all 90, paired, 95% bootstrap CI) | diff | 95% CI | problems better / worse |
|---|---|---|---|
| **OPSD 1024 − base** | **+6.0 *** | [+2.6, +9.5] | 34 / 17 |
| soft-KL 1024 − base | +0.4 | [−2.6, +3.3] | 19 / 22 |
| soft-KL 4096 − base | −0.7 | [−3.8, +2.2] | 23 / 19 |
| **soft-KL 1024 − OPSD 1024** | **−5.6 *** | [−9.2, −2.4] | 17 / 30 |
| **soft-KL 4096 − OPSD 1024** | **−6.8 *** | [−10.4, −3.4] | 13 / 36 |
| soft-KL 4096 − soft-KL 1024 | −1.1 | [−3.8, +1.6] | 21 / 24 |

`*` = CI excludes 0 (eval sampling only; one training run per recipe).

**Output shape at inference** (thinking mode):

| Model | mean thinking tokens | thinking < 500 tok | multiple `</think>` | answer after `</think>` | deliberation words / 1k tok |
|---|---|---|---|---|---|
| base | 17.5k | 0% | 0% | 1.0k | 15.6 |
| OPSD 1024 | 20.1k | 0% | 0% | 1.3k | 16.9 |
| soft-KL 1024 | 16.6k | 0% | 0% | 1.0k | 17.1 |
| soft-KL 4096 | 15.1k | 0% | 0% | 1.0k | 15.7 |

### Reading

- **OPSD reproduces.** With the paper's recipe (plus the padding fix) OPSD improves the thinking-mode average by
  **+6.0 points** (35.6 → 41.7, significant), matching the paper's +6.3 (37.1 → 43.4) from a single step-100
  checkpoint rather than the best of several.
- **Soft-KL under the identical recipe gives no gain** (+0.4 / −0.7 vs base, not significant) and is
  **significantly below OPSD** (−5.6 at 1024, −6.8 at 4096). Training on complete answers (4096) does not help.
- **The stray-`</think>` habit does not transfer to thinking-mode inference** (no early closure, no extra
  `</think>`), so the accuracy gap is not an output-format failure at test time. Soft-KL models think somewhat
  less than base (−5% / −14%); OPSD thinks more (+15%).
- **Interpretation (hypothesis, untested).** The two runs differ only in the loss, and the losses differ in two
  ways: (a) OPSD's per-entry clip caps the template-mismatch first-token KL (~15–20 nats per sequence), which
  soft-KL instead spends its updates on — the student learns the artifact by step 25; (b) more generally the
  clip removes the "pull toward high-confidence teacher entries" and keeps the "push down over-predicted
  tokens" part of the gradient. Either could be why the clipped objective helps and the true KL does not. The
  first-token-mask runs (both losses, everything else equal) separate (a) from (b).

### Next

- Mask the first completion token from the loss in both OPSD and soft-KL (1024; soft-KL also 4096) and re-run —
  tests hypothesis (a).
- If soft-KL still lags, test (b) with soft-KL + per-token clip, and/or an explicit-KL run without the clip.

---

## 6. A free proxy for per-token KL (what to clip without computing the KL)

**Question.** Can a quantity the soft-KL loss already computes per token stand in for the per-token forward KL
when deciding which tokens to clip? (Computing the KL itself is chunked and never materializes the vocabulary,
but costs two extra `h @ Wᵀ` matmuls per chunk; a proxy from the two CEs would be free.)

**Setup.** 64 training problems, fresh non-thinking rollouts at natural length (paper recipe; median 965 tokens,
79,832 completion tokens), base Qwen3-1.7B = student and teacher at step 0. Each row run alone (exact positions).
Ground truth: per-token forward KL(q‖p), full vocabulary, fp32, τ = 1.1. Scripts:
`src/mtp_opsd_rl/scripts/gen_once.py --natural`, `src/mtp_opsd_rl/scripts/kl_proxy_study.py`;
results `outputs/kl_proxy/study.json`.

**KL distribution.** Median 3.1e-4, q76 0.031, q90 0.19, q99 2.0. **The 64 first completion tokens (0.08% of
tokens) hold 23.6% of all KL, mean 40.5 nats each** — the student/teacher template mismatch of §5 measured
directly.

**How well each proxy finds the high-KL tokens** (all tokens; excluding the first token gives the same picture):

| Proxy | free? | Spearman vs KL | AUROC top 10% | precision top 10% | KL mass caught, top 10% | KL mass caught, top 24% |
|---|---|---|---|---|---|---|
| **\|log p(x) − log q(x)\| = \|CE_T − CE_S\|** | ✅ | **0.979** | **0.964** | **0.68** | **0.91** | **0.98** |
| CE_T = −log q(x) (teacher surprise) | ✅ | 0.962 | 0.929 | 0.49 | 0.77 | 0.96 |
| CE_S = −log p(x) (student surprise / perplexity) | ✅ | 0.875 | 0.876 | 0.38 | 0.24 | 0.50 |
| log p(x) − log q(x) (signed) | ✅ | 0.611 | 0.801 | 0.65 | 0.89 | 0.91 |
| student entropy | ❌ (full vocab) | 0.900 | 0.882 | 0.41 | 0.26 | 0.50 |
| teacher entropy | ❌ | 0.962 | 0.915 | 0.47 | 0.35 | 0.63 |
| reverse KL | ❌ | 0.991 | 0.992 | 0.87 | 0.98 | 1.00 |

"KL mass caught" = KL of the tokens the proxy selects ÷ KL of the true top-k% tokens (same number selected).

**Findings.**
- **Student perplexity is a weak proxy.** It correlates with KL (0.88) but its top 10% catch only 24% of the KL
  mass: many high-perplexity tokens are places where student *and* teacher are uncertain (low disagreement).
  KL measures disagreement, not uncertainty.
- **The disagreement on the sampled token, |CE_T − CE_S|, is nearly as good as the KL itself** (Spearman 0.98,
  91–98% of the KL mass), and it is free in soft-KL: both per-token CEs are already computed. It also flags the
  template-artifact first token (huge CE_T).
- Caveat: measured at step 0 on 64 problems; should be re-checked on a trained checkpoint.

### 6.1 Which tokens carry the disagreement?

Same 64 rollouts (base model, step 0). For every token, d = |log p(x) − log q(x)| from the two CEs only (no KL).
Top 10% by d = 7,983 of 79,832 tokens (d ≥ 0.29). Script: `src/mtp_opsd_rl/scripts/disagreement_tokens.py`;
counts in `outputs/kl_proxy/disagreement_tokens.json`. Categories are a simple heuristic.

| Token category | share of all tokens | share of top-10% tokens | enrichment | teacher dislikes the student's token (log p > log q) |
|---|---|---|---|---|
| first completion token ("We…") | 0.1% | 0.8% | **10×** | 100% |
| special tags (`<\|im_end\|>`, `</think>`) | 0.1% | 0.5% | **5.8×** | 100% |
| discourse / filler words (So, Let, we, the, is…) | 7.0% | 17.1% | **2.4×** | 72% |
| other words / subwords | 21.3% | 38.6% | 1.8× | 74% |
| math / LaTeX / punctuation / markdown | 33.4% | 25.7% | 0.8× | 80% |
| single-letter variables | 6.6% | 4.2% | 0.6× | 80% |
| numbers | 21.6% | 9.6% | **0.4×** | 78% |
| whitespace / newline | 9.9% | 3.5% | 0.4× | 77% |

**Most frequent top-disagreement tokens** are formatting: ` **` (markdown bold, 386×, mean d 1.49), `:\n\n`
(308×), `---\n\n` (horizontal rule, 142×), `.\n\n`, plus `So`, `Let`, `the`, `is`, and the first token `We`
(154×, mean d 13.1). The **largest single disagreements (d 15–27)** are `<|im_end|>`: the student ends its answer
with p ≈ 1, the teacher gives ending the turn q ≈ 0.

**Reading.**
- In ~75–80% of high-disagreement tokens the teacher dislikes the student's choice (student confident, teacher
  not). The pattern is the **student/teacher template mismatch extending beyond the first token**: the
  non-thinking student writes in polished answer style (markdown bold, `---` separators, "### Final Answer",
  then ends the turn), while the teacher reads it under the thinking template, where the text should be plain
  reasoning prose ending in `</think>`. Most of the disagreement is about **formatting and register, not math**.
- Mathematical content is under-represented (numbers 0.4×, variables 0.6×). The content tokens that do appear
  are often notation choices that differ from the reference solution (the teacher nudging toward the
  solution's variable names) — closer to "copy the reference" than to reasoning.
- **Implication for clipping.** Clipping the top-disagreement tokens (OPSD's clip, or our free proxy clip)
  mainly removes formatting/template noise. This supports the OPSD authors' "style tokens dominate" observation
  and is a plausible reason the clipped objective helps while the true KL does not: the true KL spends its
  updates teaching the student the teacher's register.
- **Implication for the recipe.** Clipping treats the symptom; the cause is the student and teacher being in
  different modes. Matching the templates (README's non-thinking variant), or presenting the student's answer to
  the teacher in the same register, targets the cause directly.
- Caveat: step 0 (base model), 64 problems; the mix may shift during training (re-run the script with
  `--adapter <checkpoint>`).

### 6.2 Training with the KL-free proxy clip (d > 0.3): result

**Run.** Paper recipe (non-thinking student, teacher thinking template, 1024 tokens, lr 5e-6, 100 steps, packed
forward), soft-KL with tokens dropped when d = |log p(x) − log q(x)| > 0.3 (per token; no KL computed anywhere).
Calibrated on 64 rollouts to drop ~12% at step 0, always including the template-artifact first token.
Eval: thinking mode, 90 problems × 12, sharded over 2 GPUs (`eval_combined.py --shards 2`).

**Training.** Dropped share 11.2% (first 10 steps) → 9.6% (last 10), shrinking as student and teacher converge;
mean d 0.182 → 0.153; grad norm 0.067 → 0.022 (OPSD: 0.036 → 0.017). **Stray `</think>` in rollouts: 0% in every
phase** (unclipped soft-KL at the same LR: 0% / 82% / 94% / 75%).

| Model (step 100, thinking eval, Avg@12) | AIME24 | AIME25 | HMMT25 | **all 90** | mean tokens |
|---|---|---|---|---|---|
| base | 49.2 | 34.2 | 23.6 | **35.6** | 18.5k |
| OPSD 1024 (paper recipe) | 55.3 | 41.9 | 27.8 | **41.7** | 21.5k |
| soft-KL 1024 | 48.9 | 34.4 | 24.7 | **36.0** | 17.6k |
| **soft-KL 1024 + proxy clip d > 0.3** | 48.9 | 36.4 | 21.7 | **35.6** | 18.4k |

| Comparison (all 90, paired, 95% CI) | diff | 95% CI | better / worse |
|---|---|---|---|
| proxy clip − base | −0.0 | [−2.8, +2.7] | 19 / 23 |
| proxy clip − soft-KL (unclipped) | −0.4 | [−2.9, +2.1] | 21 / 24 |
| **proxy clip − OPSD** | **−6.0 *** | [−9.6, −2.7] | 14 / 36 |

**Conclusions.**
- **The template artifact is not why soft-KL lags OPSD.** Removing it completely (0% stray `</think>`) changes
  accuracy by −0.4 (n.s.).
- **Dropping the high-disagreement tokens is not what makes OPSD's clip work.** A token-level clip that removes
  ~10% of tokens — the same tokens OPSD's clip acts on most (formatting, discourse, template) — gives no gain.
- **Gradient magnitude is not the explanation** either: the clipped soft-KL run's grad norm ends close to OPSD's.
- What remains is the **structure of OPSD's per-entry clip**: within every token it removes only the vocabulary
  entries where the teacher puts much more mass than the student and keeps the rest, so its gradient
  (Q_A p − q_A) pulls toward a truncated, renormalized teacher rather than the full teacher. That is a different
  objective from forward KL (clipped per token or not), and it is the objective that produces OPSD's +6 here.
  Expressing it needs per-entry teacher/student probabilities, i.e. the full-vocabulary computation the soft-KL
  trick avoids.
- Practical consequence: **the KL gradient-recovery trick reproduces forward KL exactly and cheaply, but forward
  KL — with or without token-level clipping — does not reproduce OPSD's gains in the paper recipe.** The memory
  advantage therefore does not translate into OPSD-level accuracy without a different, KL-free objective.

### 6.3 Direction-aware soft-KL (keep only teacher-disliked tokens): result

**Rule (KL-free).** Per token, r = log p(x) − log q(x) from the two CEs. Keep tokens with r > 0 (the teacher
dislikes the student's token, so the KL gradient pushes it down and moves mass to the teacher's preference);
drop tokens with r ≤ 0 (the "pull-up" part). A token-level analogue of OPSD's asymmetric per-entry clip.
First completion token masked (otherwise r ≫ 0 there and the template artifact returns). Calibration at step 0:
keeps 72% of tokens. Paper recipe (non-thinking student, 1024, lr 5e-6), DDP on 2 GPUs (effective batch 32),
eval as in §6.2 (thinking mode, 90 problems, sharded over GPUs 2–3). Mode `dir_down` in `soft_kl.proxy_keep_mask`.

**Training dynamics — the rule overshoots.**

| | first 10 steps | step 50 | last 10 steps |
|---|---|---|---|
| tokens dropped (teacher likes it ≥ student) | 31% | **81%** | **82%** |
| mean \|log p(x) − log q(x)\| | 0.141 | 0.181 | **0.216** |
| grad norm | 0.398 | 0.122 | 0.087 |
| stray `</think>` in rollouts | 0% | 0% | 0% |

Pushing down only the student's over-predicted tokens, with no pull-up, drives the student *below* the teacher
on its own tokens: by step 50, 81% of tokens are ones the teacher is more confident about than the student and
are dropped, so training continues on ~18% of tokens, and student–teacher disagreement **grows** (0.14 → 0.22)
instead of shrinking. A one-sided rule has no restoring force.

**Evaluation** (step 100, thinking mode, Avg@12, all 90 problems):

| Model | AIME24 | AIME25 | HMMT25 | **all 90** | mean tokens |
|---|---|---|---|---|---|
| base | 49.2 | 34.2 | 23.6 | **35.6** | 18.5k |
| OPSD 1024 (paper recipe) | 55.3 | 41.9 | 27.8 | **41.7** | 21.5k |
| soft-KL 1024 | 48.9 | 34.4 | 24.7 | **36.0** | 17.6k |
| soft-KL 1024 + proxy clip d > 0.3 | 48.9 | 36.4 | 21.7 | **35.6** | 18.4k |
| **soft-KL 1024 + direction-aware** | 46.4 | 35.0 | 25.0 | **35.5** | 17.0k |

| Comparison (paired, 95% CI) | diff | 95% CI | better / worse |
|---|---|---|---|
| direction-aware − base | −0.2 | [−4.1, +3.6] | 26 / 25 |
| **direction-aware − OPSD** | **−6.2 *** | [−10.5, −2.1] | 13 / 31 |
| direction-aware − soft-KL | −0.6 | [−3.0, +1.9] | 17 / 21 |
| direction-aware − proxy clip | −0.2 | [−3.5, +3.0] | 22 / 19 |

**Conclusion.** A token-level, KL-free imitation of OPSD's asymmetry does not reproduce its gain either. All
three soft-KL variants under the paper recipe (plain, proxy clip, direction-aware) land at base level
(35.5–36.0) and ~6 points below OPSD. OPSD's asymmetry acts *within* each token's distribution (it keeps the
"push down over-predicted entries" part on every token while still pulling toward the rest of the teacher);
at the token level the same idea either removes too little (proxy clip) or becomes unstable (direction-aware).

### 6.4 Control: OPSD explicit loss with the per-entry clip turned off

Soft-KL reproduces the gradient of the *unclipped* forward KL, but until now it had only been compared with
OPSD *with* its clip. This run is OPSD's own explicit full-vocabulary loss with `--jsd_token_clip 0` and
everything else identical to `opsd_nothink_len1024` (non-thinking student, 1024 tokens, lr 5e-6, packed, 100
steps; DDP on 2 GPUs, effective batch 32). Run: `opsd_nothink_len1024_noclip`. Train 42 min, ~62 GB/GPU.

| Model (step 100, thinking eval, Avg@12) | AIME24 | AIME25 | HMMT25 | **All 90** | mean tokens |
|---|---|---|---|---|---|
| base | 49.2 | 34.2 | 23.6 | **35.6** | — |
| OPSD (per-entry clip 0.05) | 55.3 | 41.9 | 27.8 | **41.7** | 21.5k |
| soft-KL (= unclipped forward-KL gradient) | 48.9 | 34.4 | 24.7 | **36.0** | 17.6k |
| **OPSD, clip off** | 46.9 | 32.5 | 22.8 | **34.1** | 16.4k |

| Comparison (paired, 95% CI) | diff | 95% CI | better / worse |
|---|---|---|---|
| OPSD clip off − base | −1.6 | [−4.6, +1.4] | 20 / 27 |
| **OPSD clip off − OPSD** | **−7.6 *** | [−11.3, −4.1] | 11 / 37 |
| OPSD clip off − soft-KL | −1.9 | [−4.3, +0.4] | 13 / 27 |

![Avg@12 difference vs base, all paper-recipe runs](docs/assets/figures/fig2_eval_vs_base.png)

**Conclusion.** With the clip off, OPSD's own loss falls to base level (34.1), alongside soft-KL (36.0;
the two are not significantly different). So soft-KL is not broken: it behaves like the objective it
reproduces. **The +6 of OPSD comes entirely from the per-vocabulary-entry clip**, not from on-policy
self-distillation with forward KL as such. Any memory-light method has to reproduce that clip. The exact
route: the clipped gradient is `(p − q) + (q_C − Q_C·p)` (C = clipped entries), which is soft-KL plus a
Q_C-weighted student CE plus a term on only the |C| clipped lm_head rows. Finding C needs one extra no-grad,
chunked full-vocabulary pass (extra compute, no extra memory held for backward).

### 6.5 Screening proxies for the clipped KL (offline, no training)

**Question.** Which cheap loss best imitates OPSD's per-entry clipped KL gradient? Tested offline on the 64 saved
step-0 rollouts (completions cut to 1024 tokens as in training, τ = 1.1, clip c = 0.05). The true clipped gradient
is computed here for analysis only. Metric: cosine between each candidate's summed gradient and the true one,
measured on the o_proj + v_proj weights of all layers (176M parameters), i.e. the direction an optimizer step would
take. The first completion token (template artifact, §5) is masked. Script:
`src/mtp_opsd_rl/scripts/clip_proxy_screen.py`; results `outputs/kl_proxy/clip_proxy_screen{,_maskfirst}.json`.

**What the clip does, measured.**
- It binds on **28% of tokens** (every first token), usually on **1–2 entries** (mean 1.7); those entries hold
  **40% of the teacher's mass** on that token. 95% of the clipped gradient's norm comes from these tokens.
- It removes 96% of the loss (mean KL 0.19 → clipped loss 0.0075) and makes the summed gradient 5.7× smaller.
- On the tokens where it binds, it mostly **reverses** soft-KL's direction (per-token cosine: median −0.65,
  negative on 69% of these tokens, below −0.9 on 34%):
  soft-KL pulls hard toward the teacher's strongly preferred entry, while the clipped gradient zeroes that pull
  and pushes that entry *down* through normalization (`Q_A·p_v`), shifting mass to the teacher's other choices.

![Per-token cosine between soft-KL and the clipped gradient](docs/assets/figures/fig3_token_direction.png)

**Candidates.**
- *KL-free, token level* (grey): geometric-mixture teacher `h_s + λ(h_t − h_s)`, the same with a per-token λ from
  `d = |log p(x) − log q(x)|`, smooth per-token weights `1/(1 + d/κ)`, the two trained rules (d > 0.3 drop,
  direction-aware), and a sampled-token importance-weighted estimate of the clip correction.
- *Exact clip on a small candidate set K*: the clipped gradient is `(p − q) + (q_C − Q_C·p)`. For any token v,
  `p_v` and `q_v` need only lm_head row v plus each model's log-normaliser, and the CE pair already gives the
  normaliser (`logsumexp = CE(x) + z_x`). So the exact per-entry clip restricted to |K| entries costs |K| lm_head
  rows per token and keeps soft-KL's memory profile. K = student top-k (vLLM can return it with the sampled tokens via
  `logprobs=k`, no extra pass) or teacher top-k (needs the teacher's logits, one no-grad chunked pass, no KL).

![Screening: cosine with OPSD's clipped gradient](docs/assets/figures/fig4_proxy_screen.png)

**Result.**
- Every KL-free token-level proxy plateaus at cosine 0.79–0.89 (soft-KL itself: 0.82). The rule that scored best
  here (d > 0.3, 0.88) was already trained and gave no gain, so this range is not good enough. Per token they are
  structurally unable to help: scaling or tempering keeps soft-KL's pull-up direction, which is exactly what the
  clip reverses (per-token cosine on binding tokens stays at −0.4 to −0.47 for all of them).
- **Exact clip on the student's top-20: 0.990; teacher top-5: 0.997** (teacher top-20: 1.000). The clipped
  entries lie in the student's top-20 for 98% of the clipped mass and in the teacher's top-20 for 100%.
- Without masking the first token, student top-20 drops to 0.72: on that token the teacher's `<think>` is
  outside the student's top-20, so the large soft-KL pull is left uncorrected. Teacher top-k is unaffected
  (1.000).

**Next.** Train "soft-KL + exact clip on student top-20" (first token masked) under the paper recipe and compare it
with OPSD (41.7). If it matches, OPSD's gain is reproduced at soft-KL memory with no full-vocabulary pass.

### 6.6 The first completion token, and the exact candidate-set clip in training

**What happens at the first token (paper recipe).** The student prompt (non-thinking template) ends with
`assistant\n<think>\n\n</think>\n\n`, so the student's next token is the answer itself (e.g. "We", p ≈ 1). The
teacher prompt (thinking template) ends with `assistant\n`, so the teacher's next token is `<think>`
(q = 0.9997 on all 64 screening rollouts). Both score the same student-sampled token, so at this one position the
teacher wants to open a thinking block the student's prompt has already closed: |log p(x) − log q(x)| ≈ 31 nats,
≈ 40 nats of KL, 24% of all KL from 64 of 51k tokens. It is a template artifact, not a reasoning signal.

| | first-token gradient size (median, logit space) |
|---|---|
| soft-KL (unclipped) `p − q` | **1.41** (≈ 18× the mean of ordinary tokens, 0.08): "move all mass from 'We' to `<think>`" (where earlier soft-KL runs learned a stray `</think>`) |
| OPSD clip | **0.00026**: the `<think>` entry (≈ 1 × 31 nats ≫ 0.05) is clipped, Q_C = 0.9997, so `Q_A·p − q_A` ≈ 0 |
| student top-20 clip | = soft-KL's 1.41: the student gives `<think>` ≈ 0, so it is not a candidate and its pull stays |
| A: student top-20, first token masked | 0 |
| B: student top-20 + `<think>` always a candidate | OPSD's exact ≈ 0.0003 |

So OPSD learns nothing from the first token; its clip quietly removes the artifact. A and B differ by ~3e-4 on
64 tokens; B needs no position special case.

**Implementation** (`soft_kl.py: set_clip_correction`, flags `--soft_kl_set_clip_k 20 --soft_kl_set_clip 0.05
--soft_kl_set_clip_extra '<think>'`, launcher env `SETCLIP_K / SETCLIP_C / SETCLIP_EXTRA`):
- candidates per token: student top-k (one no-grad chunked `h_s·Wᵀ` pass for the indices), the sampled token, the
  extra ids, optionally the teacher top-k (`set_clip_teacher_k`, one no-grad teacher pass);
- `p_v, q_v` on candidates from the gathered lm_head rows and the log-normalisers `CE(x) + z_x`;
- clipped set `C` = candidates with `q_v log(q_v/p_v) > 0.05`; added term `Σ_C q_v z_v − Q_C·(CE_s(x) + z_x)`,
  whose gradient is `q_C − Q_C·p`. Total gradient: OPSD's `Q_A·p − q_A` whenever all clipped entries are candidates.
- CPU tests (fp64): with the full vocabulary as the candidate set it equals OPSD's clamped loss gradient
  (atol 1e-9); with a small set it equals the restricted formula. 19/19 tests pass.

**Real-model check** (`tests/gpu_set_clip_check.py`): Qwen3-1.7B, 16 rollouts (1024 tokens), fp32, gradients of
o_proj + v_proj weights, each sequence normalized by its own length (as in training), vs OPSD's explicit loss.

| candidate set | cosine with OPSD's gradient (summed) | norm ratio | worst sequence |
|---|---|---|---|
| student top-20 | 0.566 | 2.20 | 0.45 |
| **B: student top-20 + `<think>`** | **0.959** | 1.35 | 0.55 |
| C: B + teacher top-5 | **0.9987** | 1.06 | 0.97 |

B is clearly better than the token-level proxies, but not exact. The remaining error comes from a handful of
tokens where the teacher's *top* choice is far down the student's ranking, e.g. teacher "Wait" (q = 0.65) at
student rank 211, or "y" (q = 0.46) at rank 105. These are exactly the entries the clip acts on, so they carry large
gradients. Adding the teacher's top-5 (C) covers them. (The §6.5 screen reported 0.990 for student top-20 because it
summed tokens without per-sequence normalization, which down-weights short sequences such as the worst one here.)

**Robustness of the check: more data, and a trained student.** The 64 saved rollouts are 64 different training
problems, one student rollout each. Split into 4 disjoint groups of 16, and repeated with B's step-50 checkpoint as the
student (teacher = base; same step-0 rollouts, so slightly off-policy for that checkpoint):

| candidate set | step 0, all 64 | step 0, groups of 16 | step 50, all 64 | step 50, groups of 16 |
|---|---|---|---|---|
| student top-20 | 0.665 | 0.57–0.74 | −0.04 | −0.04–0.12 |
| B: student top-20 + `<think>` | 0.984 | 0.949–0.989 | **0.810** | 0.67–0.90 |
| C: B + teacher top-5 | 0.999 | 0.996–0.999 | **0.999** | 0.996–0.999 |
| D: teacher top-5 only | 0.996 | 0.986–0.996 | **0.996** | 0.993–0.996 |

16 rollouts were enough for C and D (groups agree to ~0.01); B varies more. As the student trains, more clipped
entries fall outside its own top-20 (B degrades to 0.81), while they stay in the teacher's top-5 (C, D unchanged, and
their gradient norm now matches OPSD's: 0.99–1.00×). Prediction: if the clip is what matters, C and D land near OPSD and
B in between.

**Training runs** (paper recipe: non-thinking student, 1024 tokens, lr 5e-6, 100 steps, DDP on GPUs 2-3; trained
back to back, then both evaluated in thinking mode on AIME24/25 + HMMT25, Avg@12):

| run | candidate set | gradient match (real-model check) | status |
|---|---|---|---|
| **B** `softkl_nothink_lr5e-6_len1024_setclip20think` | student top-20 + sampled token + `<think>` | cos 0.959, norm 1.35× | training: 29 s/step, ~60 GB/GPU, clip binds on 27.6% of tokens (screen: 28%), grad norm 0.12 at step 1 (plain soft-KL ≈ 0.36) |
| **C** `softkl_nothink_lr5e-6_len1024_setclip20think_t5` | B + teacher top-5 (`SETCLIP_TEACHER_K=5`) | cos 0.9987, norm 1.06× | queued after B |
| **D** `softkl_nothink_lr5e-6_len1024_setclipT5` | teacher top-5 + sampled token only (`SETCLIP_K=0 SETCLIP_TEACHER_K=5`) | cos 0.9937, norm 1.20× | queued after C |

What the pair tests: C is a near-exact reproduction of OPSD's gradient at soft-KL memory (it adds one no-grad pass
over the teacher's logits for the top-5 indices; no KL computed, nothing vocabulary-sized kept for backward), so it
should land near OPSD's 41.7 if the clip is what matters. B is the cheaper version (no teacher logits at all) and shows
whether a 0.96 gradient match is enough. D is the leanest exact-ish version: the clipped entries sit at the top of
the teacher's ranking (teacher top-1 / 5 / 20 cover 0.93 / 0.997 / 1.000 in the screen), while in the student's
ranking they are spread out (ranks 21-211 seen), so the student list in C is mostly redundant. `<think>` needs no
special case in D: at the first position it is the teacher's top-1. Results to be added when all three evals finish.

**Result for B (student top-20 + `<think>`, no teacher logits)** — thinking eval, step 100, Avg@12:

| Model | AIME24 | AIME25 | HMMT25 | **All 90** | mean tokens |
|---|---|---|---|---|---|
| base | 49.2 | 34.2 | 23.6 | **35.6** | — |
| OPSD (explicit, per-entry clip) | 55.3 | 41.9 | 27.8 | **41.7** | 21.5k |
| OPSD, clip off | 46.9 | 32.5 | 22.8 | **34.1** | 16.4k |
| soft-KL (no clip) | 48.9 | 34.4 | 24.7 | **36.0** | 17.6k |
| **B: soft-KL + exact clip on student top-20 + `<think>`** | 53.9 | 43.3 | 28.6 | **41.9** | 22.2k |

| Comparison (paired, 95% CI) | diff | 95% CI | better / worse |
|---|---|---|---|
| **B − base** | **+6.3 *** | [+2.4, +10.3] | 35 / 15 |
| **B − OPSD** | **+0.3** | [−2.8, +3.3] | 22 / 19 |
| B − soft-KL | +5.9 * | [+2.9, +9.4] | 29 / 10 |
| B − OPSD clip off | +7.9 * | [+4.4, +11.7] | 35 / 9 |

**B reproduces OPSD's gain** (+6.3 vs +6.0 over base; difference to OPSD +0.3, CI [−2.8, +3.3]) with soft-KL's memory
profile and without computing any teacher logits. It also reproduces OPSD's longer thinking (22.2k vs 21.5k tokens;
unclipped losses: 16–18k). Even with a 0.81–0.98 gradient match, applying the clip on the few entries where it
matters most is enough. C and D evals pending. Caveat: single training seed.

**Memory of B, C, D in training** (1024 tokens, batch 4 per device; `MEMPROF` lines logged on every micro-batch of the
real runs, 800 per run; "loss adds" = peak allocated during the loss minus allocated before it; model + colocated vLLM
already hold 50.5 GB in every run):

| Run | loss adds (max) | peak allocated (max) |
|---|---|---|
| OPSD (explicit, clipped) | **12.3 GB** | 62.8 GB |
| OPSD, clip off | 11.1 GB | 61.6 GB |
| soft-KL, plain (run with true-KL logging on, `log_kl=True`) | 4.8 GB | 55.3 GB |
| soft-KL, direction-aware | 3.6 GB | 54.2 GB |
| **B: student top-20 + `<think>`** | **3.7 GB** | 54.2 GB |
| C: B + teacher top-5 | 3.6 GB | 54.2 GB |
| D: teacher top-5 only | 3.7 GB | 54.2 GB |

- The exact candidate-set clip costs essentially no memory: B/C/D match the CE-pair-only soft-KL variant (3.6 GB),
  ~3.3× below OPSD. Top-k indices come from no-grad chunked passes; the gradient touches only 21–26 lm_head rows per token.
- The plain soft-KL run's 4.8 GB is the KL-logging pass (full-vocabulary, no grad), not the method.
- `nvidia-smi` showed ~60 GB per GPU for all of these runs: that is memory *reserved* by the process (vLLM's fixed 60%
  share plus PyTorch's cache), so it hardly changes between methods. Per-step allocated memory is the right comparison.
- Not yet measured: B's loss memory at 2048 / 4096 tokens (where explicit OPSD runs out of memory, §2). Expected to stay
  near soft-KL's (5.6 GB at 4096); to be confirmed with `bench_loss_memory.py`.

**Queued follow-ups (run automatically after the C/D evals, GPUs 2-3 only;
driver `outputs/think_sweep/d4096_chain.sh`):**
1. Gate: continue only if D is not significantly worse than B or OPSD (paired 95% CI upper bound ≥ 0;
   `outputs/think_sweep/decide_D.py`).
2. Loss-memory benchmark at 1024 / 2048 / 4096 tokens: explicit OPSD vs soft-KL vs B vs D
   (`bench_loss_memory.py --methods explicit soft_kl_fp32 soft_kl_fp32_B soft_kl_fp32_D`).
3. Train D at 4096 completion tokens (`softkl_nothink_lr5e-6_len4096_setclipT5`, paper recipe) and evaluate it in
   thinking mode → `analysis_d4096.md`.

**Why 4096 is the comparison OPSD cannot make on this hardware.** We tried OPSD's explicit loss end to end at longer
completions (A100 80 GB, batch 4 per device, colocated vLLM at 60%, §2): at **4096 tokens it ran out of memory** in the
first loss step (`CUDA out of memory. Tried to allocate 4.64 GiB … 3.76 GiB is free`), and at 2048 it also failed
(process at 75.5 GB, 2.3 GB allocation failed). Logs: `outputs/opsd_1.7b/logs/oomcheck_explicit_len{2048,4096}.log`.
The isolated benchmark puts OPSD's loss at 50.5 GB at 4096 vs 5.6 GB for soft-KL (§1). So OPSD is capped at 1024
completion tokens here (where ~50% of non-thinking answers are truncated), while soft-KL + clip can train at 4096 with
the same batch and GPU.

**Results for C and D** (thinking eval, step 100, Avg@12; full table `outputs/think_sweep/eval_combined/analysis_setclipBCD.md`):

| Model | candidate set | AIME24 | AIME25 | HMMT25 | **All 90** | mean tokens |
|---|---|---|---|---|---|---|
| base | — | 49.2 | 34.2 | 23.6 | **35.6** | — |
| OPSD (explicit, per-entry clip) | full vocabulary | 55.3 | 41.9 | 27.8 | **41.7** | 21.5k |
| soft-KL (no clip) | — | 48.9 | 34.4 | 24.7 | **36.0** | 17.6k |
| B | student top-20 + `<think>` | 53.9 | 43.3 | 28.6 | **41.9** | 22.2k |
| C | B + teacher top-5 | 52.5 | 39.7 | 29.7 | **40.6** | 21.6k |
| **D** | **teacher top-5 only** | 55.8 | 40.8 | 29.4 | **42.0** | 21.7k |

| Comparison (paired, 95% CI) | diff | 95% CI | better / worse |
|---|---|---|---|
| D − base | +6.4 * | [+2.8, +10.1] | 37 / 12 |
| C − base | +5.0 * | [+1.4, +8.8] | 34 / 16 |
| **D − OPSD** | **+0.4** | [−1.8, +2.6] | 23 / 21 |
| C − OPSD | −1.0 | [−3.3, +1.3] | 20 / 22 |
| D − B | +0.1 | [−2.7, +2.9] | 20 / 24 |
| C − B | −1.3 | [−3.9, +1.2] | 21 / 22 |
| D − soft-KL (no clip) | +6.0 * | [+3.1, +9.2] | 30 / 11 |

**Reading.** All three candidate-set clips reproduce OPSD's gain; none differs significantly from OPSD or from each other
(the B/C/D spread of 1.4 points is inside eval noise, single seed). D, the simplest and the one whose gradient match stays
at 0.996 through training, has the tightest interval against OPSD ([−1.8, +2.6]) and is used for the 4096 run. The gate
passed (D not worse than B or OPSD), so the memory benchmark and D@4096 training started at 05:08.

**Loss memory at long completions: OPSD vs soft-KL vs B vs D** (same fixed batch of 4 real rollouts and harness as §1:
one forward + backward of the trainer's `compute_loss`, no vLLM; "loss adds" = peak minus allocated before the loss;
`outputs/bench_memory_once/results_setclip.json`, log `outputs/think_sweep/logs/bench_setclip.log`):

| completion tokens | explicit OPSD | soft-KL (fp32) | B: + clip on student top-20 + `<think>` | **D: + clip on teacher top-5** | loss time OPSD / D (s) |
|---|---|---|---|---|---|
| 1024 | 12.1 GB | 3.5 GB | 3.6 GB | **3.6 GB** | 1.1 / 2.0 |
| 2048 | 24.2 GB | 4.1 GB | 4.1 GB | **4.1 GB** | 2.0 / 3.9 |
| 4096 | 48.3 GB | 5.5 GB | 6.7 GB | **5.5 GB** | 4.2 / 7.6 |

- D costs **no measurable memory over plain soft-KL** at any length, and is **8.7× below OPSD at 4096** (5.5 vs 48.3 GB).
  B costs 1.2 GB more at 4096: its candidate rows (21 per token, fp32) scale with the number of tokens.
- The loss itself is ~1.8× slower than OPSD's (fp32 CE passes + the top-k pass), a few seconds per micro-batch against
  ~30 s per optimizer step dominated by generation.
- In real training OPSD at 4096 does not fit (OOM, above); D at 4096 started at 05:12 on GPUs 2-3.

**Result for D at 4096 completion tokens** (`softkl_nothink_lr5e-6_len4096_setclipT5`; trained 2.5 h on GPUs 2-3 at
~62 GB/GPU, a length at which explicit OPSD runs out of memory; thinking eval, step 100, Avg@12):

| Model | AIME24 | AIME25 | HMMT25 | **All 90** | pass@12 | mean tokens |
|---|---|---|---|---|---|---|
| base | 49.2 | 34.2 | 23.6 | **35.6** | 66 | — |
| OPSD @1024 | 55.3 | 41.9 | 27.8 | **41.7** | 67 | 21.5k |
| D @1024 | 55.8 | 40.8 | 29.4 | **42.0** | 67 | 21.7k |
| **D @4096** | 55.3 | 41.7 | 30.6 | **42.5** | 72 | 21.9k |

| Comparison (paired, 95% CI) | diff | 95% CI | better / worse |
|---|---|---|---|
| D@4096 − base | +6.9 * | [+3.2, +10.5] | 38 / 13 |
| D@4096 − OPSD@1024 | +0.8 | [−1.9, +3.5] | 26 / 21 |
| D@4096 − D@1024 | +0.5 | [−2.2, +3.1] | 25 / 21 |

Training on 4× longer completions keeps the gain and is the best point estimate so far, but the improvement over
1024 tokens is within eval noise (single seed). What it does show: with soft-KL + the candidate-set clip, the
long-completion run OPSD cannot fit on this hardware trains stably and matches or exceeds OPSD.

---

## 7. Beyond math: SciKnowEval Chemistry (science) and ToolAlpaca (tool use)

**Setup.** Both come from SDFT (Shenfeld et al. 2026, *Self-Distillation Enables Continual Learning*), the closest
OPSD-style work with non-math data: the teacher is the same model shown a worked demonstration, the student sees the
task only, so OPSD's trainer applies unchanged. Prompts, the teacher template and the graders follow SDFT's original
code (`envs/sdft.py`, checked against verbatim copies in `tests/reference/`); graders read the text after `</think>`.
Protocol as for math (non-thinking student in training, thinking-template teacher, thinking-mode eval, Avg@n with
T=1.0 / top-p 0.95, paired CIs), budget = SDFT's 1 epoch at lr 2e-5 (cosine, 10% warmup), LoRA r64, batch 32.
LiveCodeBench is deferred: it has no reference solutions and would need SDPO's feedback teacher.

**Infrastructure** (README.md): datasets are envs (`src/mtp_opsd_rl/envs/`, nano-opd's `OPDEnvBase` interface),
experiments are OmegaConf configs (`configs/`) launched with `python -m mtp_opsd_rl.launch train|eval <exp>.yaml`.
Parity checks: math training batches are token-identical to the pre-refactor collator; the configs parse to exactly
the trainer arguments of the earlier shell-launched runs (OPSD and D); regrading B's 1,080 stored math generations
through the env path reproduces every correctness flag, majority vote and metric. 35/35 CPU tests pass; 2-step
training + eval smoke runs pass on both new datasets.

**Does the candidate-set clip still match OPSD's gradient on the new data?** `tests/gpu_set_clip_check.py` on 16 fresh
student rollouts per dataset (base model, 1024 tokens), cosine with OPSD's explicit clipped gradient (o_proj + v_proj):

| candidate set | science (all 16 / two halves) | tool use (all 16 / two halves) |
|---|---|---|
| student top-20 only | 0.27 | 0.10 |
| B: student top-20 + `<think>` | 0.91 / 0.87–0.90 | **0.20** / 0.18–0.29 |
| C: B + teacher top-5 | 0.995 / 0.990–0.995 | 0.999 / 0.998–1.000 |
| **D: teacher top-5** | **0.992** / 0.981–0.989 | **0.987** / 0.971–0.999 |

B, which matched OPSD on math, fails on tool use: the teacher's preferred tool-call tokens are often outside the
student's own top-20. D (and C) carry over, so D is the method run on the new datasets. Configs:
`configs/exp/{science,tooluse}_{opsd,softkl_clip_t5}.yaml`.

### 7.1 Science result (SciKnowEval Chemistry L-3): OPSD barely helps, D hurts

Training: 1 epoch (84 steps), lr 2e-5 cosine, DDP on GPUs 2-3 (OPSD 24 min, D 31 min). Eval: 507 questions, Avg@8,
thinking mode, 16k-token cap (`outputs/sdft_science/analysis.md`).

| Model | strict (SDFT grader) | pass@8 / maj@8 | lenient grader* | answer found* | `<answer>` format | truncated | mean tokens |
|---|---|---|---|---|---|---|---|
| base | **40.7** | 73 / 43 | 40.4 | 98.9% | 99.3% | 0.7% | 2.8k |
| OPSD | **41.4** | 73 / 47 | 43.3 | 97.5% | 93.3% | 0.2% | 2.1k |
| D (soft-KL + clip on teacher top-5) | **35.3** | 77 / 46 | 37.5 | 91.7% | 86.2% | 3.9% | 2.4k |

\* lenient = also accept a final `\boxed{X}`, a bolded letter or "Answer: X" after `</think>` (analysis only; the
strict SDFT grader is the official number).

| Comparison (paired, 95% CI) | diff | 95% CI | better / worse |
|---|---|---|---|
| OPSD − base | +0.7 | [−1.4, +2.9] | 165 / 159 |
| D − base | −5.4 * | [−7.7, −3.0] | 154 / 213 |
| D − OPSD | −6.1 * | [−8.1, −4.1] | 131 / 207 |

- **OPSD's math gain does not carry over at this budget:** +0.7 (n.s.) strict, +2.9 lenient. Accuracy on answers that
  are well-formatted rises (41.0 → 44.4) but format adherence drops (99.3% → 93.3%).
- **D is worse than both**, strictly and leniently. Part is format (answers in `\boxed{}` / markdown instead of
  `<answer>`), part is degenerate or truncated answers (8.3% with no parsable answer vs 2.5% for OPSD).
- **Not a gradient mismatch we can see:** D's gradient matches OPSD's at cosine 0.992 on the base model and still 0.987
  (norm 1.06×) at D's final checkpoint (`tests/gpu_set_clip_check.py --adapter …/checkpoint-84`, 16 rollouts, o_proj +
  v_proj). The clip binds on far more tokens than on math (53-74% vs 22-41%), so the run is dominated by the clipped
  entries. Cause not yet identified; candidate checks: gradient match over all LoRA modules and on D's own on-policy
  rollouts, C (cos 0.995), and the math learning rate (5e-6 instead of SDFT's 2e-5).

**Fuller gradient check (supersedes the o_proj/v_proj-only numbers above for science).** Earlier checks (§6.6, §7)
measured full o_proj + v_proj weights only, on base-model (step-0) rollouts, against an fp32 OPSD reference; those
shortcuts were not stated at the time. This check removes them:
- parameters: all LoRA A/B matrices of D's final checkpoint (7 modules × 28 layers), i.e. what training updates;
- data: 32 on-policy rollouts of D's final checkpoint (training sampler T=1.1, top-p 0.95, top-k 20; non-thinking
  student prompt; train prompts 1000-1031; ≤1024 tokens); teacher = base model, thinking template, as in training;
- references: OPSD's clipped loss in fp32, and as its trainer computes it (bf16 logits);
- remaining assumptions: unpacked per-sequence forward (training is packed), per-sequence length normalization
  (training: per micro-batch of 4), one snapshot (no accumulation over the 84 AdamW steps).

| (all 32 / range over 4 groups of 8) | cos vs OPSD fp32 | cos vs OPSD as trained (bf16) | norm vs ref |
|---|---|---|---|
| D (teacher top-5) | 0.990 / 0.994–0.995 | 0.975 / 0.955–0.981 | 0.98–1.04× |
| C (+ student top-20) | 0.996 | 0.979 | 0.99–1.03× |
| OPSD bf16 vs OPSD fp32 | 0.982 / 0.959–0.985 | — | 0.97× |
| B (student top-20 + `<think>`) | 0.05 | 0.05 | 9.3× |

D is as close to OPSD-as-trained as OPSD's fp32 and bf16 versions are to each other, so at any single step D takes
essentially OPSD's update on science too. The 6-point gap therefore builds up over the trajectory (different on-policy
rollouts, AdamW at lr 2e-5 over 84 steps); it is not a per-step approximation error. Tool: `tests/gpu_set_clip_check.py
--params lora --adapter <ckpt> --rollouts <on-policy rollouts>` (rollouts from `scripts/gen_once.py --adapter`).

### 7.2 Science at the math learning rate (5e-6)

Same runs as §7.1 (1 epoch, cosine, 10% warmup, batch 32, LoRA r64), only lr 5e-6 instead of SDFT's 2e-5.
Eval: 507 questions, Avg@8, thinking, 16k cap (`outputs/sdft_science/analysis_lr5e-6.md`).

| Model | lr | Avg@8 | pass@8 / maj@8 | mean tokens | truncated |
|---|---|---|---|---|---|
| base | — | **40.7** | 73 / 43 | 2.8k | 0.7% |
| OPSD | 2e-5 | **41.4** | 73 / 47 | 2.1k | 0.2% |
| D | 2e-5 | **35.3** | 77 / 46 | 2.4k | 3.9% |
| OPSD | 5e-6 | **41.2** | 72 / 44 | 3.5k | 0.3% |
| D | 5e-6 | **39.8** | 69 / 43 | 3.6k | 0.4% |

| Comparison (paired, 95% CI) | diff | 95% CI | better / worse |
|---|---|---|---|
| OPSD@5e-6 − base | +0.5 | [−1.1, +2.0] | 135 / 131 |
| D@5e-6 − base | −0.9 | [−2.6, +0.7] | 130 / 158 |
| **D@5e-6 − OPSD@5e-6** | **−1.4** | [−2.9, +0.1] | 125 / 159 |
| D@5e-6 − D@2e-5 | +4.4 * | [+2.2, +6.7] | 189 / 142 |
| OPSD@5e-6 − OPSD@2e-5 | −0.2 | [−2.1, +1.6] | 153 / 153 |

Gradient check on D@5e-6's final checkpoint (same method and assumptions as §7.1: all LoRA parameters, 32 on-policy
rollouts of that checkpoint, unpacked per-sequence forward, per-sequence normalization, one snapshot):
D vs OPSD fp32 **0.996**, vs OPSD as trained (bf16) **0.982**, norm 1.01-1.03×; for scale, OPSD fp32 vs bf16 0.988.

**Reading.**
- The learning rate was the main amplifier of D's gap: at 5e-6 D recovers +4.4 points and the gap to OPSD shrinks from
  −6.1 * to −1.4 (CI just includes 0). The per-step gradient match is the same at both learning rates (≈0.99 vs fp32),
  so at 2e-5 small per-step differences compounded over the trajectory; at 5e-6 they mostly do not.
- **OPSD itself does not help on science** at either learning rate (+0.7, +0.5; both n.s.), unlike math (+6.0).
- Lengths: at 5e-6 both models reason *longer* than base (3.5-3.6k vs 2.8k tokens), at 2e-5 shorter (2.1-2.4k).
- Single training run per cell; the D-OPSD difference at 5e-6 is borderline.

### 7.3 Choosing the candidate set with a guarantee: teacher nucleus vs fixed top-5

**Motivation: why not simply take the KL on the teacher's nucleus?**

*What the memory saving is.* OPSD's cost (48 GB of loss memory at 4096 tokens, §1) is not computing full-vocabulary
logits but **keeping** `[tokens × V]` tensors (student/teacher log-probs, their difference, the KL entries) alive for
backward. Our method also computes full rows, but only transiently. The teacher softmax that selects the nucleus runs
without grad, 1024 positions at a time, each chunk freed. The two cross-entropies are chunked and recomputed in
backward. Compute is the same order as OPSD's (loss time 7.6 s vs 4.3 s at 4096); memory is 5.5 GB vs 48 GB.

*"KL on the nucleus K" can mean two objectives, and neither is cheaper:*

| objective | gradient w.r.t. student logits | error vs the full KL | cost |
|---|---|---|---|
| (a) renormalized top-K KL (sparse distillation; OPSD's `top_k_loss`): softmax of both models over K only | only on the K logits | **unbounded**: the student's mass outside K is never pushed down | cheap |
| (b) un-renormalized `Σ_{v∈K} q_v log(q_v / p_v)`, p = full student softmax | `Q_K·p − q_K` (mass outside K pushed down via the normalizer) | ≤ 2ε (same argument as the bound below) | needs the student's full log-normalizer **with grad** = the CE trick |
| **ours**: soft-KL + exact per-entry clip on K | exact `p_v − q_v` on every unclipped entry, clipped entries in K corrected | ≤ 2ε vs OPSD's **clipped** gradient; exact when no clipped entry lies outside K | same as (b) |

- **(a) fails exactly where on-policy training needs it.** The student samples tokens it likes and the teacher
  doesn't. Those tokens mostly lie outside the teacher's nucleus, so (a) never lowers them, and its error grows with the
  student's mass outside K, which ε does not control.
- **(b) is a valid 2ε approximation but uses the same machinery as ours.** It treats the teacher as 0 outside K.
  Ours keeps the exact gradient there and restricts only the clip decision to K. Ours also contains plain soft-KL as the
  special case K = ∅.
- **The nucleus is used to decide *where to clip*, not *where to take the KL*.** The unclipped KL gradient always
  covers the full vocabulary through the cross-entropies.

(Not measured: (a) and (b) were not run as gradient checks or in training; their errors above are from the math.)

**Rule.** Exact clipped gradient (w.r.t. tempered student logits): `g = (p − q) + (q_C − Q_C·p)`. With candidates K the
error is `q_{C∖K} − Q_{C∖K}·p`, whose L1 norm is ≤ `2·Q_{C∖K}` ≤ `2·(1 − q(K))`. Taking K = the teacher's nucleus
(smallest top set with mass ≥ 1 − ε) bounds the per-token error by 2ε on any dataset; fixed top-k has no such bound.
Every rule also contains the sampled token (as in the implementation).

**Setup (agreed before running).** Per dataset 128 step-0 rollouts (training prompts 0-127, training sampler
T=1.1 / top-p 0.95 / top-k 20, non-thinking student, ≤1024 tokens); base model + fresh LoRA initialized as in training
(r64, α128, 7 modules, seed 0; B = 0 so only B gets gradient), eval mode (dropout off; training uses 0.05), teacher =
adapter disabled; fp32 OPSD reference; gradients on all LoRA parameters, loss normalized per micro-batch of 4 rollouts;
unpacked per-sequence forward; nucleus capped at 256 tokens. Not covered: trained checkpoints / drift during training.
Tool: `tests/gpu_candidate_sweep.py`; results `outputs/candidate_sweep/<env>.{md,json}`.

| dataset (clip binds on) | rule | set size mean / p99 | binding tokens fully captured | rel. L2 error (logit space) | max per-token L1 error (bound) | LoRA-grad cos (groups) | norm vs OPSD |
|---|---|---|---|---|---|---|---|
| math (28%) | nucleus ε=0.1 | 1.9 / 12 | 69% | 27% | 0.20 (0.2) | 0.990 | 1.56× |
| | nucleus ε=0.05 | 2.4 / 22 | 85% | 11% | 0.10 (0.1) | 0.998 | 1.19× |
| | **nucleus ε=0.01** | **5.8 / 96** | **99.3%** | **0.6%** | **0.020 (0.02)** | **1.000 (1.000)** | **1.004×** |
| | D: top-5 | 5.0 / 6 | 90% | 15% | 0.69 (—) | 0.998 (0.997-0.998) | 1.17× |
| science (48%) | nucleus ε=0.1 | 2.8 / 16 | 46% | 44% | 0.20 | 0.984 | 2.28× |
| | nucleus ε=0.05 | 3.9 / 31 | 66% | 19% | 0.10 | 0.994 | 1.50× |
| | **nucleus ε=0.01** | **8.0 / 176** | **97.0%** | **1.7%** | **0.020** | **1.000 (1.000)** | **1.018×** |
| | D: top-5 | 5.0 / 6 | 78% | 37% | 0.72 | 0.997 (0.994-0.995) | **1.63×** |
| tool use (27%) | nucleus ε=0.1 | 1.5 / 4 | 76% | 37% | 0.20 | 0.287 | 3.27× |
| | nucleus ε=0.05 | 1.6 / 6 | 84% | 16% | 0.10 | 0.587 | 1.63× |
| | **nucleus ε=0.01** | **2.2 / 11** | **98.1%** | **1.4%** | **0.020** | **0.998 (0.999)** | **1.004×** |
| | D: top-5 | 5.0 / 6 | 97% | 14% | 0.63 | **0.946** (0.93-0.99) | 1.08× |

(The nucleus hit the 256 cap on ≤0.8% of tokens; 0 bound violations in ~135k tokens.)

**Reading.**
- **Nucleus ε = 0.01 reproduces OPSD's clipped gradient on all three datasets** (LoRA cosine 0.998-1.000, norm
  1.004-1.018×, 0.6-1.7% logit-space error), with on average 2-8 candidates per token: fewer than top-5 on math and
  tool use, a few more on science, where the teacher is flatter (p99 176).
- **Fixed top-5 is dataset-dependent:** fine in direction on math/science, weaker on tool use (cos 0.946), and it
  overshoots the gradient norm by 1.63× on science, where it misses clipped entries on 22% of binding tokens (single
  tokens with L1 error up to 0.72, against a 0.02 bound for the nucleus). That is a plausible contributor to D's
  science degradation at lr 2e-5 (§7.1-7.2), though not proven.
- ε = 0.1 / 0.05 are not enough (tool use cosine 0.29 / 0.59): the guarantee only becomes useful at small ε.
- Cost note for an implementation: the candidate count is variable (mean ≤ 8, long tail), so the gather must be ragged
  (flattened token-candidate pairs) rather than a padded [tokens, 256, d] block (~8.6 GB fp32 per micro-batch).

### 7.4 Science with the nucleus candidate set (ε = 0.01), lr 5e-6

Method `configs/method/softkl_clip_nucleus.yaml` (`--soft_kl_set_clip_teacher_eps 0.01 --soft_kl_set_clip_cap 256`):
soft-KL + OPSD's per-entry clip applied exactly on the teacher's nucleus + the sampled token. Implementation
(`soft_kl.set_clip_correction`): candidates are ragged (token, id) pairs scored without grad in chunks; only clipped
entries get a gradient path. CPU tests: equals the restricted formula (fp64) and respects the 2ε bound. Training
identical to the other lr 5e-6 science runs (1 epoch, cosine, 10% warmup, batch 32): 25 min, 13.6 s/step,
~9.2 candidates per token, clip binding on ~51% of tokens.

| Model (lr 5e-6) | Avg@8 | pass@8 / maj@8 | mean tokens | truncated |
|---|---|---|---|---|
| base | **40.7** | 73 / 43 | 2.8k | 0.7% |
| OPSD | **41.2** | 72 / 44 | 3.5k | 0.3% |
| D (teacher top-5) | **39.8** | 69 / 43 | 3.6k | 0.4% |
| **N (teacher nucleus 0.01)** | **40.9** | 74 / 42 | 3.5k | 0.5% |

| Comparison (paired, 95% CI) | diff | 95% CI | better / worse |
|---|---|---|---|
| N − base | +0.2 | [−1.5, +1.8] | 138 / 146 |
| **N − OPSD** | **−0.3** | [−1.8, +1.2] | 144 / 146 |
| D − OPSD | −1.4 | [−2.9, +0.1] | 125 / 159 |
| N − D | +1.1 | [−0.4, +2.6] | 164 / 123 |

**Gradient match on the trained N checkpoint** (all LoRA parameters, 32 on-policy rollouts of that checkpoint, training
sampler, unpacked forward, per-sequence normalization, one snapshot): N vs OPSD fp32 **0.9998** (groups 0.999-1.000),
norm **1.00×**; vs OPSD as trained (bf16) 0.993, equal to OPSD fp32 vs bf16 (0.993). D on the same data: 0.994, norm 1.06×.
The nucleus match does not drift with training.

**Loss memory** (fixed batch of 4, §1 harness; `outputs/bench_memory_once/results_nucleus.json`):

| completion tokens | explicit OPSD | soft-KL | D (top-5) | **N (nucleus)** | loss time OPSD / N |
|---|---|---|---|---|---|
| 1024 | 12.1 GB | 3.5 GB | 3.6 GB | **3.6 GB** | 1.1 / 2.0 s |
| 2048 | 24.2 GB | 4.1 GB | 4.1 GB | **4.1 GB** | 2.0 / 3.9 s |
| 4096 | 48.3 GB | 5.5 GB | 5.5 GB | **5.5 GB** | 4.3 / 7.6 s |

**Reading.** N reproduces OPSD on science in every way we can measure: gradient (cos 0.9998, norm 1.00, stable through
training), accuracy (−0.3, CI [−1.8, +1.2], vs D's −1.4), length (3.5k = OPSD's) and truncation, at soft-KL's memory
(8.7× below OPSD at 4096). It does not *help* on science because OPSD itself does not (+0.5 n.s.); N is a faithful,
memory-light OPSD, not a better objective. Single training run per cell.

### 7.5 Math with the nucleus candidate set (ε = 0.01): the principled rule on the original task

`configs/exp/math_softkl_clip_nucleus.yaml`: identical recipe to the §6.6 math runs (non-thinking student, 1024
completion tokens, lr 5e-6 constant, 100 steps, batch 32, LoRA r64), method N = soft-KL + OPSD's per-entry clip applied
exactly on the teacher nucleus (1 − 0.01, cap 256) + the sampled token. Training: 49 min, ~10.3 candidates per token
on average (5 at the start), clip binding on ~39% of tokens. Eval: thinking mode, AIME24 + AIME25 + HMMT25, Avg@12,
T 1.0, top-p 0.95, 38,912 tokens, step 100.

| Model | aime24 | aime25 | hmmt25 | **all 90** | pass@12 / maj@12 | mean tokens | truncated |
|---|---|---|---|---|---|---|---|
| base | 49.2 | 34.2 | 23.6 | **35.6** | 66 / 49 | — | — |
| OPSD | 55.3 | 41.9 | 27.8 | **41.7** | 67 / 53 | 21.5k | 2.1% |
| soft-KL (no clip) | 48.9 | 34.4 | 24.7 | **36.0** | 60 / 46 | 17.6k | 0.4% |
| B (student top-20 + `<think>`) | 53.9 | 43.3 | 28.6 | **41.9** | 63 / 47 | 22.2k | 2.9% |
| C (B + teacher top-5) | 52.5 | 39.7 | 29.7 | **40.6** | 67 / 51 | 21.6k | 3.5% |
| D (teacher top-5) | 55.8 | 40.8 | 29.4 | **42.0** | 67 / 53 | 21.7k | 3.1% |
| **N (teacher nucleus 0.01)** | 53.9 | 41.4 | 27.8 | **41.0** | 69 / 53 | 22.3k | 3.2% |

| Comparison (paired over 90 problems, 95% CI) | diff | 95% CI | better / worse |
|---|---|---|---|
| N − base | **+5.4 \*** | [+2.1, +8.8] | 31 / 12 |
| N − soft-KL | **+5.0 \*** | [+1.8, +8.4] | 31 / 13 |
| **N − OPSD** | **−0.6** | [−3.0, +1.8] | 19 / 24 |
| N − D | −1.0 | [−3.5, +1.5] | 17 / 22 |
| N − B | −0.9 | [−3.6, +1.8] | 21 / 22 |

**Gradient match on the trained N checkpoint** (`outputs/think_sweep/gradcheck_N_math.txt`; all LoRA parameters,
32 on-policy rollouts of that checkpoint from prompt 1000, training sampler, unpacked forward, per-sequence
normalization, one snapshot): N vs OPSD fp32 **0.9999** (groups 0.9996–1.0000), norm **1.00×**; vs OPSD as trained
(bf16) 0.985, equal to OPSD fp32 vs bf16 (0.985). On the same data D 0.996, C 0.999, B 0.937 (norm 1.11×).

**Reading.** On math, N recovers OPSD's gain (+5.4 vs OPSD's +6.0 over base; N − OPSD −0.6, CI [−3.0, +1.8]) with the
same thinking length (22k) and the gradient of OPSD to cos 0.9999. All clipped variants (OPSD, B, C, D, N) sit within
~1.5 points of each other and no pair is distinguishable at this sample size; D's nominal 42.0 vs N's 41.0 is noise
(CI [−3.5, +1.5]) since N's gradient is strictly closer to OPSD's. Combined with §7.3–7.4: N is the only candidate rule
with a per-token error guarantee (≤ 2ε) that matches OPSD's gradient on all three datasets (top-5 overshoots on
science and drifts on tool use) and matches OPSD's accuracy on both datasets trained, at soft-KL's memory. It is a
principled drop-in for OPSD's clipped KL; it is not a better objective than OPSD. Single training run per cell.

### 7.6 Math, nucleus at 4096 completion tokens

`configs/exp/math_softkl_clip_nucleus_len4096.yaml`: §7.5 with `training.max_completion_length=4096` (as D@4096:
2-GPU DDP × 4 × GA 4, packed forward). Training 2 h 29 min (≈ D@4096's 2 h 30 min). Eval as §7.5.

| Model | aime24 | aime25 | hmmt25 | **all 90** | pass@12 / maj@12 | mean tokens | truncated |
|---|---|---|---|---|---|---|---|
| base | 49.2 | 34.2 | 23.6 | **35.6** | 66 / 49 | — | — |
| OPSD @1024 | 55.3 | 41.9 | 27.8 | **41.7** | 67 / 53 | 21.5k | 2.1% |
| D @1024 | 55.8 | 40.8 | 29.4 | **42.0** | 67 / 53 | 21.7k | 3.1% |
| N @1024 | 53.9 | 41.4 | 27.8 | **41.0** | 69 / 53 | 22.3k | 3.2% |
| D @4096 | 55.3 | 41.7 | 30.6 | **42.5** | 72 / 52 | 21.9k | 2.5% |
| **N @4096** | 53.6 | 43.1 | 25.6 | **40.7** | 63 / 46 | 21.3k | 2.9% |

| Comparison (paired, 95% CI) | diff | 95% CI | better / worse |
|---|---|---|---|
| N@4096 − base | **+5.1 \*** | [+1.1, +8.9] | 35 / 12 |
| N@4096 − OPSD@1024 | −0.9 | [−3.7, +1.7] | 21 / 19 |
| N@4096 − N@1024 | −0.3 | [−3.1, +2.4] | 23 / 20 |
| N@4096 − D@4096 | −1.8 | [−4.1, +0.5] | 20 / 22 |

**Gradient match on the trained N@4096 checkpoint** (`outputs/think_sweep/gradcheck_N4096_math.txt`; same protocol as
§7.5: all LoRA parameters, 32 on-policy rollouts **capped at 1024 tokens**, unpacked, per-sequence normalization, one
snapshot): N vs OPSD fp32 **1.0000** (groups 0.9999–1.0000), norm 1.00×; vs OPSD bf16 0.989 (= OPSD fp32 vs bf16);
D 0.997, C 0.9995, B 0.927 (norm 1.13×).

**Reading.** The 4096 cap changes nothing for N: −0.3 vs N@1024 (n.s.), same thinking length (21–22k). All clipped
runs (OPSD, D, N at 1024/4096) remain within ~2 points of each other with overlapping CIs; D@4096's 42.5 vs N@4096's
40.7 (−1.8, CI [−4.1, +0.5]) is not distinguishable, and N's gradient is the closer one to OPSD's. Longer training
context did not help either method on this eval. Single training run per cell.

### 7.6 Math, nucleus at 4096 completion tokens

`configs/exp/math_softkl_clip_nucleus_len4096.yaml`: §7.5 with `training.max_completion_length=4096` (same DDP layout as
D@4096: 2 GPUs × 4 × GA 4, packed). Training 2h29m (~6–8 candidates per token, clip binding on ~24% of tokens early).

| Model | aime24 | aime25 | hmmt25 | **all 90** | pass@12 / maj@12 | mean tokens | truncated |
|---|---|---|---|---|---|---|---|
| base | 49.2 | 34.2 | 23.6 | **35.6** | 66 / 49 | — | — |
| OPSD @1024 | 55.3 | 41.9 | 27.8 | **41.7** | 67 / 53 | 21.5k | 2.1% |
| D @1024 | 55.8 | 40.8 | 29.4 | **42.0** | 67 / 53 | 21.7k | 3.1% |
| N @1024 | 53.9 | 41.4 | 27.8 | **41.0** | 69 / 53 | 22.3k | 3.2% |
| D @4096 | 55.3 | 41.7 | 30.6 | **42.5** | 72 / 52 | 21.9k | 2.5% |
| **N @4096** | 53.6 | 43.1 | 25.6 | **40.7** | 63 / 46 | 21.3k | 2.9% |

| Comparison (paired, 95% CI) | diff | 95% CI | better / worse |
|---|---|---|---|
| N@4096 − base | +5.1 \* | [+1.1, +8.9] | 35 / 12 |
| N@4096 − OPSD@1024 | −0.9 | [−3.7, +1.7] | 21 / 19 |
| N@4096 − N@1024 | −0.3 | [−3.1, +2.4] | 23 / 20 |
| N@4096 − D@4096 | −1.8 | [−4.1, +0.5] | 20 / 22 |

**Gradient match on the trained N@4096 checkpoint** (`outputs/think_sweep/gradcheck_N4096_math.txt`; all LoRA
parameters, 32 on-policy rollouts **capped at 1024 tokens**, unpacked, per-sequence normalization, one snapshot):
N vs OPSD fp32 **1.0000** (groups 0.9999–1.0000), norm 1.00×; vs OPSD bf16 0.989 (= OPSD fp32 vs bf16).
D 0.997, C 0.9995, B 0.927 (norm 1.13×).

**Reading.** Training on 4× longer completions changes nothing for N (−0.3 vs N@1024) — as for D (+0.5) and plain
soft-KL (−1.1, §5). N@4096 stays within noise of OPSD@1024 (−0.9) and of D@4096 (−1.8, CI [−4.1, +0.5]). D's nominal
lead over N at both lengths (+1.0, +1.8) is consistent in sign but not significant, and N's gradient is the closer
match to OPSD's, so we read it as noise; a second training seed would be needed to say more. Single training run per cell.

### 7.7 Gradient match of the candidate rules, in two figures

![Step-0 candidate sweep](docs/assets/figures/fig5_candidate_sweep.png)

Step 0 (data from §7.3, `outputs/candidate_sweep/*.json`): base model, fresh LoRA, 128 rollouts per dataset, all LoRA
parameters, fp32 OPSD reference. Only the ε = 0.01 nucleus is within 0.2% of OPSD's direction and 2% of its size on
all three datasets; teacher top-5 (D) overshoots the size on science (1.63×) and loses direction on tool use (cos 0.946).

![Gradient match on trained checkpoints](docs/assets/figures/fig6_trained_gradcheck.png)

After training (data from §7.4–7.6, `gradcheck_N*.txt`): each trained N checkpoint, 32 rollouts it generated (1024
tokens), all LoRA parameters. N's direction error (≤ 2×10⁻⁴; bars at the floor mean cos ≥ 0.99995) is 30–200× below the
gap between OPSD's own fp32 and bf16 versions (dotted line), so N is closer to fp32 OPSD than the bf16 OPSD we trained.
Not shown: the 4096-token tail of N@4096's rollouts (the check used 1024), and other training steps.
Figures: `uv run --no-project --with matplotlib --with numpy python src/mtp_opsd_rl/scripts/make_report_figures.py`.
