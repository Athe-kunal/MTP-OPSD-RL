---
layout: post
title: "OPSD's gain hides in a one-line clip"
date: 2026-12-05
description: "Where on-policy self-distillation's gain comes from, how to reproduce it cheaply, and why chunking was enough."
---

*We tried to make on-policy self-distillation cheaper. Along the way we found that its whole gain comes from one
`clamp`, worked out what that clamp does, reproduced it cheaply, and then found that the cheap version was not needed.*

Model: Qwen3-1.7B + LoRA r64. Math eval: AIME24 + AIME25 + HMMT25, 90 problems, thinking mode, Avg@12. One training
seed per run. Code, configs and every number below: [the repository](https://github.com/Athe-kunal/MTP-OPSD-RL); [`report.md`](https://github.com/Athe-kunal/MTP-OPSD-RL/blob/main/report.md) is the full lab notebook.

---

## TL;DR

- **OPSD reproduces:** +6.0 points over base (35.6 → 41.7), close to the paper's +6.3.
- **The gain is entirely the clip.** OPSD caps each vocabulary entry of its forward-KL loss at 0.05. Turn that cap off
  and OPSD gains nothing. The exact forward-KL gradient (which we computed cheaply with the MTP paper's
  cross-entropy trick) also gains nothing.
- **The clip is not a regulariser on a few noisy tokens.** On the tokens where it binds it *reverses* the update on the
  token the teacher likes most.
- **You can reproduce it on a handful of entries per token.** Applying the clip exactly on the teacher's 99% nucleus
  matches OPSD's gradient (cosine ≥ 0.9998, even after training) and its accuracy, with a provable 2ε error bound.
- **Plot twist:** the memory problem we set out to solve was an implementation detail. OPSD's *exact* loss, computed in
  chunks, uses about as little memory as our trick (6.4 vs 5.5 GB at 4096 tokens, against 48 GB as released), and is
  faster.

---

## 1. The setup

**OPSD** (on-policy self-distillation) trains a model against itself:

- The **student** sees a math problem and writes an answer.
- The **teacher** is the same model, frozen, shown the problem plus a reference solution. It scores every token the
  student wrote.
- The loss is a forward KL from teacher to student at every position, over the whole vocabulary (~152k tokens).

Following the paper, the student is trained in non-thinking mode and evaluated in thinking mode. Our reproduction of
the paper recipe lands at **41.7** (base 35.6). That is the number every other run in this post is compared against.

As released, the loss holds several `[tokens × 152k]` tensors for backward. That costs 12 GB at 1024 completion tokens
and 48 GB at 4096. With a colocated vLLM on an 80 GB A100, OPSD runs out of memory at 2048 tokens.

## 2. The plan: the KL gradient without the logits

The MTP paper (Teoh 2026) shows that the forward-KL gradient can be recovered from two ordinary cross-entropies with a
straight-through trick on the final hidden states:

```
loss = CE(student hidden) + CE(teacher hidden, routed so its gradient lands on the student)
gradient wrt student logits = p − q            (exactly the forward-KL gradient)
```

Cross-entropy can be chunked, so no `[tokens × V]` tensor is kept for backward. We call this **soft-KL**. It matched
the explicit KL gradient to float precision, and its loss memory dropped 9×.

## 3. The surprise: the exact KL gains nothing

![Every run vs base]({{ '/assets/figures/fig8_all_runs.png' | relative_url }})

Look at the blue rows. Soft-KL, which computes OPSD's KL gradient *exactly*, lands at base level (+0.4). Two
token-level clipping variants we tried also land at base level.

The control that settles it is the top row: **OPSD's own explicit loss with its clip turned off gains nothing either
(−1.6).** Soft-KL was not broken. It was faithfully reproducing an objective that does not help.

So what does the clip do?

## 4. What `jsd.clamp(max=0.05)` actually does

The released code computes `F.kl_div(..., reduction="none")`, which returns one number per (token, vocabulary entry),
`q_v·log(q_v / p_v)`, and then clamps **each entry** at 0.05. It does not clamp each token's KL. An entry can only exceed
0.05 where the teacher gives it real mass *and* much more than the student does. Clamped entries get zero gradient.

Here is what that does at one position:

![Toy example]({{ '/assets/figures/fig7_clip_toy.png' | relative_url }})

- **Forward KL** (blue) does the obvious thing: push the teacher's favourite token A up hard (+0.70), push the
  student's favourite B down.
- **OPSD's clip** (orange) removes A's term, because it is the large one. What remains renormalises over the other
  entries, and **A is now pushed down**. The update on the entry the teacher likes most changes sign.

On real rollouts the same thing happens:

![Per-token direction]({{ '/assets/figures/fig3_token_direction.png' | relative_url }})

- The clip binds on about **28% of tokens**, usually on only 1–2 entries per token.
- On those tokens the clipped gradient points **against** the forward-KL gradient (median cosine −0.65).

Our reading (a hypothesis, not proven): the clip stops the student from being dragged onto the teacher's single most
confident choice. It keeps the "push down what I over-predict" part of the signal and drops the "copy the teacher's
favourite" part.

## 5. What are they disagreeing about?

![Disagreement tokens]({{ '/assets/figures/fig9_disagreement_tokens.png' | relative_url }})

We ranked tokens by how much student and teacher disagree on the sampled token, `|log p(x) − log q(x)|`. The top 10%
are mostly **format**, not math:
- the first completion token, special tags, filler words, markdown bold, `---` separators;
- numbers and variables are under-represented.

The biggest single case is a template mismatch:
- The non-thinking student's prompt already closes the think block, so its first token is the answer.
- The teacher reads under the thinking template and puts probability 0.9997 on `<think>`.
- That one position carries ~40 nats of KL, about a quarter of all KL in a batch.
- Exact forward KL dutifully teaches the student to start with a stray `</think>` (75–94% of rollouts by step 25).
- OPSD's clip quietly zeroes that entry.

But removing the artifact is not the gain. A soft-KL run that drops the high-disagreement tokens removes the artifact
completely (0% stray `</think>`) and still lands at base level. The clip's
effect is on the *structure* of the gradient on every binding token, not on a few bad positions.

## 6. Cheap imitations do not work

Can a cheap, token-level rule stand in for the per-entry clip? We screened a dozen offline, by the cosine between their
gradient and OPSD's:

![Proxy screen]({{ '/assets/figures/fig4_proxy_screen.png' | relative_url }})

- **Token-level rules plateau around 0.8–0.9** (gray): mixtures, smooth weights, token dropping, direction-aware
  masks. Two of them were trained, and both gained nothing.
- They are structurally unable to do better. Scaling a token's gradient keeps forward KL's direction, which is exactly
  what the clip reverses.
- **Applying the clip exactly on a few entries reaches 0.99+** (blue and aqua).

## 7. The fix: the clip on a handful of entries

The clipped gradient decomposes as

```
g = (p − q)  +  (q_C − Q_C · p)          C = clipped entries, Q_C = teacher mass on them
```

- The first term is plain soft-KL.
- The second needs `p_v` and `q_v` only for the entries in C. Each is one dot product with that entry's output-layer
  row, because the cross-entropy already gives the normaliser: `logsumexp = CE + z_x`.

So you only need a **candidate set** K that contains the clipped entries:
- If you miss some entries M, the per-token error is `q_M − Q_M · p`, whose size is at most `2·Q_M`.
- Take K = the **teacher's nucleus**: the smallest top set holding at least 1 − ε of its mass.
- Everything outside K holds at most ε, so the error is at most **2ε per token**, on any dataset.
- With ε = 0.01 that is 2–10 candidates per token on average.

![Candidate sweep]({{ '/assets/figures/fig5_candidate_sweep.png' | relative_url }})

At step 0, the ε = 0.01 nucleus (dark blue) matches OPSD's gradient on math, science and tool use. A fixed top-5
(orange) is fine on math but overshoots the gradient size on science (1.63×) and loses direction on tool use.

![Trained checkpoints]({{ '/assets/figures/fig6_trained_gradcheck.png' | relative_url }})

After training, on each checkpoint's own rollouts, the nucleus stays on OPSD's gradient: cosine 0.9998–1.0000, norm
1.00×. That is 30–200× closer than OPSD's own bf16 implementation is to its fp32 version (dotted line).

And it reproduces the accuracy (green rows in the first figure):
- every candidate-set variant gains +5 to +7 points;
- none is distinguishable from OPSD;
- that includes runs at 4096 completion tokens, where OPSD as released runs out of memory.

## 8. Beyond math

On SciKnowEval Chemistry (one of SDFT's tasks), **OPSD itself does not help** (+0.5, not significant). The nucleus
version tracks it (−0.3 vs OPSD, CI [−1.8, +1.2]).

A faithful copy of OPSD inherits OPSD's behaviour, including where it does nothing. Tool use was checked at the
gradient level only (nucleus cosine 0.998), not trained.

## 9. The plot twist: chunk the exact loss

We had compared against OPSD's loss as released, which keeps full-vocabulary tensors for backward. That was the wrong
baseline. The fair one computes OPSD's exact clipped loss on every vocabulary entry, but a chunk of 1024 positions at a
time, recomputing each chunk in backward:

![Chunked baseline]({{ '/assets/figures/fig10_chunked_baseline.png' | relative_url }})

- **Memory:** 6.4 GB at 4096 tokens, vs 48.3 GB as released and 5.5 GB for our trick. Almost all of the saving comes
  from *not storing* the logits, which chunking gives you for free.
- **Time:** chunked exact is faster than our trick (6.5 vs 7.6 s), because the trick needs extra vocabulary passes:
  two cross-entropies, their recompute and the nucleus selection.
- **No approximation:** the clip is applied on every entry, so there is no candidate set and no 2ε bound.

Frameworks with chunked distillation losses (halo, for instance) already get this.

The gradient trick still has a natural home where a cross-entropy is computed anyway. Examples are SFT plus
distillation, GRPO plus a forward-KL term, and MTP heads, as in the original paper. There the KL gradient costs one
extra cross-entropy. For OPSD on its own, chunk the exact loss.

A side finding: OPSD's released loss runs in bf16, and its gradient is 17–24% off (cosine 0.97–0.99) the fp32 one at
the same rollouts. It still produces the +6, so this precision is evidently enough.

## 10. What we take away

1. **Run the ablation that removes your "implementation detail".** OPSD's +6 comes from a `clamp` whose docstring
   calls it per-token, while the code applies it per vocabulary entry. With it off, the method is base level.
2. **The objective is not forward KL.** It is a truncated, renormalised forward KL. It refuses to pull the student
   toward the teacher's most confident entries and keeps pushing down what the student over-predicts.
3. **When reproducing a clipped objective, the candidate set needs a guarantee.** A teacher nucleus at ε = 0.01 gives
   2ε per token; fixed top-k does not.
4. **Benchmark against the best simple baseline before building something clever.** Chunking was the 20-line answer
   to our memory problem.

**Limitations.**
- One training seed per run, so differences under ~2.5 points are not resolvable on 90 problems.
- 100 steps, one model size, one task where OPSD helps (math).
- Why the reversed update helps is a hypothesis.

---

*Reproduce:* configs in [`configs/exp/`](https://github.com/Athe-kunal/MTP-OPSD-RL/tree/main/configs/exp), launcher `python -m mtp_opsd_rl.launch train <exp>.yaml` (then `eval`), figures
`uv run --no-project --with matplotlib --with numpy python src/mtp_opsd_rl/scripts/make_report_figures.py`. Loss
implementations: [`src/mtp_opsd_rl/soft_kl.py`](https://github.com/Athe-kunal/MTP-OPSD-RL/blob/main/src/mtp_opsd_rl/soft_kl.py) (`soft_kl_loss`, `set_clip_correction`, `chunked_forward_kl`).
