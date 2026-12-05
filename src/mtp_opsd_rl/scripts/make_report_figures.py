"""Figures for report.md and the blog (docs/index.md) -> docs/assets/figures/*.png (docs/ is the GitHub Pages site).

Run (matplotlib is not a project dependency):
  uv run --no-project --with matplotlib --with numpy python src/mtp_opsd_rl/scripts/make_report_figures.py
Inputs: outputs/kl_proxy/clip_proxy_screen_maskfirst.json, outputs/kl_proxy/clip_proxy_tokens.npz;
memory + eval numbers are copied from report.md §1 and outputs/think_sweep/eval_combined/analysis_*.md.
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = pathlib.Path("docs/assets/figures"); OUT.mkdir(parents=True, exist_ok=True)
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#a3a29c"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "font.size": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
})


def save(fig, name, layout=True):
    if layout:
        fig.tight_layout()
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)
    print("wrote", OUT / name)


# 1. Loss memory vs completion length (report §1)
L = [1024, 2048, 4096]
mem = {"explicit KL (OPSD repo)": ([14.27, 26.33, 50.45], ORANGE), "soft-KL fp32": ([3.55, 4.11, 5.60], AQUA),
       "soft-KL bf16": ([2.34, 2.91, 5.60], BLUE)}
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for name, (v, col) in mem.items():
    ax.plot(L, v, color=col, lw=2, marker="o", ms=6)
    dy = {"soft-KL fp32": 1.6, "soft-KL bf16": -2.4}.get(name, 0)
    ax.annotate(f"{name}  {v[-1]:.1f} GB", (L[-1], v[-1] + dy), xytext=(8, 0), textcoords="offset points",
                va="center", color=INK, fontsize=9)
ax.set_xticks(L); ax.set_xlim(800, 6200); ax.set_ylim(0, 56)
ax.set_xlabel("completion tokens per sequence (batch 4)"); ax.set_ylabel("memory added by the loss (GB)")
ax.set_title("Loss memory: soft-KL stays flat, 9× below explicit KL at 4096")
ax.grid(axis="x", visible=False)
save(fig, "fig1_loss_memory.png")

# 2. Eval: Avg@12 over 90 problems, difference vs base with paired 95% bootstrap CI (paper recipe, step 100)
runs = [("OPSD (per-entry clip)", 6.0, 2.6, 9.5, ORANGE),
        ("soft-KL (unclipped forward-KL grad)", 0.4, -2.6, 3.3, BLUE),
        ("soft-KL + proxy clip d>0.3", -0.0, -2.8, 2.7, BLUE),
        ("soft-KL + direction-aware", -0.2, -4.1, 3.6, BLUE),
        ("OPSD, clip turned off", -1.6, -4.6, 1.4, ORANGE)]
fig, ax = plt.subplots(figsize=(7.0, 3.5))
for i, (name, d, lo, hi, col) in enumerate(runs[::-1]):
    ax.plot([lo, hi], [i, i], color=col, lw=2, solid_capstyle="round")
    ax.plot(d, i, "o", color=col, ms=8, mec=SURF, mew=2)
    ax.annotate(f"{d:+.1f}", (hi, i), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
ax.axvline(0, color=INK2, lw=1)
ax.set_yticks(range(len(runs))); ax.set_yticklabels([r[0] for r in runs[::-1]], color=INK)
ax.set_xlabel("Avg@12 minus base (35.6), with 95% paired bootstrap CI")
fig.suptitle("Only OPSD's clipped loss beats base (90 problems, step 100)", x=0.02, ha="left",
             fontsize=11, fontweight="bold", color=INK)
from matplotlib.lines import Line2D  # noqa: E402
ax.legend(handles=[Line2D([], [], color=ORANGE, marker="o", lw=2, label="OPSD explicit loss"),
                   Line2D([], [], color=BLUE, marker="o", lw=2, label="soft-KL (CE trick)")],
          loc="lower right", frameon=False, fontsize=8.5)
ax.grid(axis="y", visible=False); ax.set_xlim(-6, 11.5)
save(fig, "fig2_eval_vs_base.png")

# 3. Per-token direction: cosine(soft-KL grad, OPSD clipped grad) on tokens where the clip binds vs not
t = np.load("outputs/kl_proxy/clip_proxy_tokens.npz")
cos, binds, first = t["cos_soft"], t["binds"] > 0.5, t["first"] > 0.5
sel = ~first
bins = np.linspace(-1, 1, 41)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=False)
for ax, m, title in ((axs[0], sel & ~binds, f"clip does not bind ({(sel & ~binds).mean():.0%} of tokens)"),
                     (axs[1], sel & binds, f"clip binds ({(sel & binds).mean():.0%} of tokens)")):
    ax.hist(cos[m], bins=bins, color=BLUE, edgecolor=SURF, linewidth=1)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_title(title, fontsize=10, fontweight="normal")
    ax.set_xlabel("cosine(soft-KL grad, OPSD clipped grad)")
    ax.grid(axis="x", visible=False)
axs[0].set_ylabel("tokens")
fig.suptitle("Where OPSD's clip binds, its gradient points against soft-KL's", x=0.02, ha="left",
             fontsize=11, fontweight="bold", color=INK)
save(fig, "fig3_token_direction.png")

# 4. Screening: parameter-space cosine with OPSD's clipped gradient
r = json.loads(pathlib.Path("outputs/kl_proxy/clip_proxy_screen_maskfirst.json").read_text())["methods"]
show = [("soft", "soft-KL (no clip)", GRAY), ("mix0.9", "geometric-mixture teacher, λ=0.9", GRAY),
        ("adapt0.3", "adaptive mixture, κ=0.3", GRAY), ("w0.1", "smooth token weight, κ=0.1", GRAY),
        ("thr0.3", "drop tokens d>0.3 (trained: no gain)", GRAY), ("dirdown", "direction-aware (trained: no gain)", GRAY),
        ("is3", "sampled-token IS correction", GRAY),
        ("setS1", "exact clip on student top-1", BLUE), ("setS5", "exact clip on student top-5", BLUE),
        ("setS20", "exact clip on student top-20", BLUE),
        ("setT1", "exact clip on teacher top-1", AQUA), ("setT5", "exact clip on teacher top-5", AQUA)]
fig, ax = plt.subplots(figsize=(7.4, 5.0))
for i, (k, name, col) in enumerate(show[::-1]):
    v = r[k]["param_cos"]
    ax.plot([0.5, v], [i, i], color=col, lw=2, solid_capstyle="round")
    ax.plot(v, i, "o", color=col, ms=8, mec=SURF, mew=2)
    ax.annotate(f"{v:.3f}", (v, i), xytext=(7, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
ax.set_yticks(range(len(show))); ax.set_yticklabels([s[1] for s in show[::-1]], color=INK)
ax.set_xlim(0.5, 1.06); ax.set_xlabel("cosine with OPSD's clipped gradient\n(64 rollouts, o_proj + v_proj weights, first token masked)")
fig.suptitle("Token-level proxies plateau near 0.88; exact clip on a few entries reaches 0.99",
             x=0.02, ha="left", fontsize=11, fontweight="bold", color=INK)
from matplotlib.lines import Line2D  # noqa: E402
ax.legend(handles=[Line2D([], [], color=GRAY, marker="o", lw=2, label="KL-free, token level"),
                   Line2D([], [], color=BLUE, marker="o", lw=2, label="exact, student top-k"),
                   Line2D([], [], color=AQUA, marker="o", lw=2, label="exact, teacher top-k")],
          loc="lower left", bbox_to_anchor=(-0.6, 1.0), ncol=3, frameon=False, fontsize=8)
ax.grid(axis="y", visible=False)
save(fig, "fig4_proxy_screen.png")


# 5. Candidate-set sweep at step 0 (report §7.3): how far each rule's LoRA gradient is from OPSD's
import re  # noqa: E402

DS = [("opsd_math", "math"), ("sdft_science", "science"), ("sdft_tooluse", "tool use")]
RULES = [("nucleus0.1", "nucleus ε=0.1", "#a9c8ef"), ("nucleus0.05", "nucleus ε=0.05", "#5d9be3"),
         ("nucleus0.01", "nucleus ε=0.01", "#174f99"), ("top5", "teacher top-5 (D)", ORANGE)]
sweep = {k: json.loads(pathlib.Path(f"outputs/candidate_sweep/{k}.json").read_text())["rules"] for k, _ in DS}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 3.9))
w = 0.2
for j, (rk, name, col) in enumerate(RULES):
    xs = np.arange(len(DS)) + (j - 1.5) * w
    mis = [max(1 - sweep[k][rk]["param_cos"], 1e-6) for k, _ in DS]
    nr = [sweep[k][rk]["param_norm_ratio"] for k, _ in DS]
    a1.bar(xs, mis, w * 0.9, color=col, label=name)
    a2.bar(xs, nr, w * 0.9, bottom=0, color=col)
    for x, v in zip(xs, nr):
        a2.annotate(f"{v:.2f}", (x, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5, color=INK)
a1.set_yscale("log"); a1.set_ylim(1e-6, 2)
a1.set_ylabel("1 − cosine with OPSD's gradient (log)")
a1.set_title("Direction error (lower is better)")
a2.axhline(1, color=INK2, lw=1, ls="--"); a2.set_ylim(0, 3.6)
a2.set_ylabel("gradient norm / OPSD's"); a2.set_title("Gradient size (1 = OPSD)")
for a in (a1, a2):
    a.set_xticks(range(len(DS))); a.set_xticklabels([n for _, n in DS], color=INK); a.grid(axis="x", visible=False)
a1.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
fig.suptitle("Step 0: only the ε=0.01 nucleus matches OPSD on all three datasets\n"
             "128 rollouts per dataset, all LoRA parameters, fp32 OPSD reference", x=0.02, ha="left", fontsize=10.5,
             fontweight="bold", color=INK)
save(fig, "fig5_candidate_sweep.png")


# 6. Gradient match on the TRAINED N checkpoints (report §7.4-7.6)
def gradcheck_all(path):
    line = next(l for l in pathlib.Path(path).read_text().splitlines() if l.startswith("all") and "vs ref:" in l)
    return {k: (float(c), float(n)) for k, c, n in re.findall(r"(\w+) cos=([\d.]+) norm=([\d.]+)", line)}


CK = [("outputs/sdft_science/gradcheck_N_lr5e-6.txt", "science\nN ckpt"),
      ("outputs/think_sweep/gradcheck_N_math.txt", "math\nN@1024 ckpt"),
      ("outputs/think_sweep/gradcheck_N4096_math.txt", "math\nN@4096 ckpt")]
KS = [("B", "student top-20 + <think> (B)", GRAY), ("D", "teacher top-5 (D)", ORANGE),
      ("C", "B + teacher top-5 (C)", AQUA), ("N", "teacher nucleus ε=0.01 (N)", "#174f99")]
gc = [gradcheck_all(p) for p, _ in CK]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 4.3))
FLOOR = 5e-5                                                    # gradcheck prints 4 decimals: cos 1.0000 -> < 5e-5
for j, (k, name, col) in enumerate(KS):
    xs = np.arange(len(CK)) + (j - 1.5) * w
    a1.bar(xs, [max(1 - g[k][0], FLOOR) for g in gc], w * 0.9, color=col, label=name)
    nr = [g[k][1] for g in gc]
    a2.bar(xs, [min(v, 3.4) for v in nr], w * 0.9, color=col)
    for x, v in zip(xs, nr):
        a2.annotate(f"{v:.0f}×" if v > 3.4 else f"{v:.2f}", (x, min(v, 3.4)), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=7.5, color=INK)
for i, g in enumerate(gc):                                      # fp32 vs bf16 OPSD: the precision noise floor
    a1.plot([i - 2 * w, i + 2 * w], [1 - g["ref_bf16"][0]] * 2, color=INK, lw=1.5, ls=":")
a1.plot([], [], color=INK, lw=1.5, ls=":", label="OPSD bf16 vs fp32 (noise floor)")
a1.set_yscale("log"); a1.set_ylim(FLOOR * 0.7, 3)
a1.set_ylabel("1 − cosine with OPSD's gradient (log)"); a1.set_title("Direction error (bar at floor = cos ≥ 0.99995)")
a2.axhline(1, color=INK2, lw=1, ls="--"); a2.set_ylim(0, 3.8)
a2.set_ylabel("gradient norm / OPSD's (capped at 3.4)"); a2.set_title("Gradient size (1 = OPSD)")
for a in (a1, a2):
    a.set_xticks(range(len(CK))); a.set_xticklabels([n for _, n in CK], color=INK); a.grid(axis="x", visible=False)
fig.legend(*a1.get_legend_handles_labels(), frameon=False, fontsize=8, loc="lower center", ncol=5)
fig.suptitle("After training: N stays on OPSD's gradient, below the bf16 precision noise\n"
             "32 on-policy rollouts per checkpoint (1024 tokens), all LoRA parameters, fp32 OPSD reference", x=0.02, ha="left", fontsize=10.5, fontweight="bold", color=INK)
fig.tight_layout(rect=(0, 0.07, 1, 1))
save(fig, "fig6_trained_gradcheck.png", layout=False)


# 7. What OPSD's per-entry clip does to one token (toy numbers, worked in the blog)
from matplotlib.lines import Line2D  # noqa: E402

TOK = ["A", "B", "C"]
q, p, CLIP = np.array([0.80, 0.15, 0.05]), np.array([0.10, 0.60, 0.30]), 0.05
entry = q * np.log(q / p)
kept = entry <= CLIP                                            # A is clipped (q·log(q/p) = 1.66 > 0.05)
upd_kl = -(p - q)                                               # gradient step on the logits, forward KL
upd_clip = -(kept @ q * p - q * kept)                           # OPSD: -(Q_A·p - q_A)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 3.5))
x = np.arange(3)
a1.bar(x - 0.2, q, 0.38, color=AQUA, label="teacher q"); a1.bar(x + 0.2, p, 0.38, color=INK2, label="student p")
for i in range(3):
    a1.annotate(f"{q[i]:.2f}", (i - 0.2, q[i]), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
    a1.annotate(f"{p[i]:.2f}", (i + 0.2, p[i]), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
a1.annotate("A is clipped:\nq·log(q/p) = 1.66 > 0.05", (0.45, 0.72), ha="left", fontsize=8.5, color=INK)
a1.set_ylim(0, 1.05); a1.set_xticks(x); a1.set_xticklabels([f"token {t}" for t in TOK], color=INK)
a1.set_title("One position: three candidate tokens"); a1.legend(frameon=False, fontsize=8.5, loc="upper right")
a2.bar(x - 0.2, upd_kl, 0.38, color=BLUE, label="forward KL (soft-KL)")
a2.bar(x + 0.2, upd_clip * 10, 0.38, color=ORANGE, label="OPSD clipped (×10)")
for i in range(3):
    for dx, v, s in ((-0.2, upd_kl[i], upd_kl[i]), (0.2, upd_clip[i] * 10, upd_clip[i])):
        a2.annotate(f"{s:+.2f}", (i + dx, v), xytext=(0, 3 if v >= 0 else -11), textcoords="offset points",
                    ha="center", fontsize=8.5, color=INK)
a2.axhline(0, color=INK2, lw=1); a2.set_ylim(-0.6, 0.85)
a2.set_xticks(x); a2.set_xticklabels([f"token {t}" for t in TOK], color=INK)
a2.set_title("Which way each logit moves (−gradient)"); a2.legend(frameon=False, fontsize=8.5, loc="upper right")
for a in (a1, a2):
    a.grid(axis="x", visible=False)
fig.suptitle("The clip flips the update on the entry the teacher likes most", x=0.02, ha="left",
             fontsize=11, fontweight="bold", color=INK)
save(fig, "fig7_clip_toy.png")

# 8. Every math run vs base (paper recipe, thinking eval, 90 problems, Avg@12, paired 95% CI vs base 35.6)
RUNS = [("OPSD, clip off", -1.6, -4.6, 1.4, BLUE), ("soft-KL (forward KL)", 0.4, -2.6, 3.3, BLUE),
        ("soft-KL + token clip d>0.3", -0.0, -2.8, 2.7, BLUE), ("soft-KL, direction-aware", -0.2, -4.1, 3.6, BLUE),
        ("OPSD (per-entry clip)", 6.0, 2.6, 9.5, ORANGE),
        ("B: clip on student top-20 + <think>", 6.3, 2.4, 10.3, AQUA), ("C: B + teacher top-5", 5.0, 1.4, 8.8, AQUA),
        ("D: clip on teacher top-5", 6.4, 2.8, 10.1, AQUA), ("N: clip on teacher nucleus ε=0.01", 5.4, 2.1, 8.8, AQUA),
        ("D at 4096 tokens", 6.9, 3.2, 10.5, AQUA), ("N at 4096 tokens", 5.1, 1.1, 8.9, AQUA)]
fig, ax = plt.subplots(figsize=(7.6, 5.0))
for i, (name, d, lo, hi, col) in enumerate(RUNS[::-1]):
    ax.plot([lo, hi], [i, i], color=col, lw=2, solid_capstyle="round")
    ax.plot(d, i, "o", color=col, ms=8, mec=SURF, mew=2)
    ax.annotate(f"{d:+.1f}", (hi, i), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
ax.axvline(0, color=INK2, lw=1)
ax.set_yticks(range(len(RUNS))); ax.set_yticklabels([r[0] for r in RUNS[::-1]], color=INK)
ax.set_xlabel("Avg@12 − base (35.6), paired 95% CI, 90 problems")
ax.legend(handles=[Line2D([], [], color=BLUE, marker="o", lw=2, label="no per-entry clip"),
                   Line2D([], [], color=ORANGE, marker="o", lw=2, label="OPSD"),
                   Line2D([], [], color=AQUA, marker="o", lw=2, label="soft-KL + exact clip on a candidate set")],
          loc="lower left", bbox_to_anchor=(-0.62, 1.0), ncol=3, frameon=False, fontsize=8)
ax.grid(axis="y", visible=False); ax.set_xlim(-6, 12.5)
fig.suptitle("Every run with the per-entry clip gains ~6 points; every run without it gains nothing",
             x=0.02, ha="left", fontsize=11, fontweight="bold", color=INK)
save(fig, "fig8_all_runs.png")

# 9. What the student and teacher disagree about (top 10% of tokens by |log p(x) - log q(x)|, step 0)
CATS = [("first completion token", 0.1, 0.8), ("special tags (<|im_end|>, </think>)", 0.1, 0.5),
        ("discourse / filler words", 7.0, 17.1), ("other words / subwords", 21.3, 38.6),
        ("math / LaTeX / punctuation", 33.4, 25.7), ("single-letter variables", 6.6, 4.2),
        ("whitespace / newline", 9.9, 3.5), ("numbers", 21.6, 9.6)]
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for i, (name, share, top) in enumerate(CATS[::-1]):
    e = top / share
    ax.plot([1, e], [i, i], color=BLUE, lw=2, solid_capstyle="round")
    ax.plot(e, i, "o", color=BLUE, ms=8, mec=SURF, mew=2)
    ax.annotate(f"{e:.1f}×", (e, i), xytext=(7 if e >= 1 else -7, 0), textcoords="offset points", va="center",
                ha="left" if e >= 1 else "right", color=INK, fontsize=9)
ax.set_xscale("log"); ax.axvline(1, color=INK2, lw=1); ax.set_xlim(0.2, 20)
ax.set_xticks([0.25, 0.5, 1, 2, 5, 10]); ax.set_xticklabels(["0.25×", "0.5×", "1×", "2×", "5×", "10×"])
ax.set_yticks(range(len(CATS))); ax.set_yticklabels([c[0] for c in CATS[::-1]], color=INK)
ax.set_xlabel("over-representation among the 10% most-disagreed tokens (log)")
ax.grid(axis="y", visible=False)
fig.suptitle("Teacher and student mostly disagree about format, not math", x=0.02, ha="left",
             fontsize=11, fontweight="bold", color=INK)
save(fig, "fig9_disagreement_tokens.png")

# 10. The fair baseline: OPSD's exact loss, just chunked (bench_loss_memory.py, results_chunked.json)
res = json.loads(pathlib.Path("outputs/bench_memory_once/results_chunked.json").read_text())
SER = [("explicit", None, "OPSD as released", ORANGE), ("explicit_chunked", None, "OPSD, chunked (exact)", AQUA),
       ("soft_kl_fp32_N", "torch", "soft-KL + nucleus clip (N)", BLUE)]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.7))
for key, impl, name, col in SER:
    rows = [r for r in res if r["method"] == key and (impl is None or r["ce_impl"] == impl)]
    Ls = [r["L"] for r in rows]
    for a, field in ((a1, "delta_gb"), (a2, "time_s")):
        v = [r[field] for r in rows]
        a.plot(Ls, v, color=col, lw=2, marker="o", ms=7, mec=SURF, mew=1.5, label=name)
        dy = {"explicit_chunked": 6, "soft_kl_fp32_N": -6}.get(key, 0) if field == "delta_gb" else 0
        a.annotate(f"{v[-1]:.1f}", (Ls[-1], v[-1]), xytext=(8, dy), textcoords="offset points", va="center",
                   color=INK, fontsize=9)
for a, lab, title in ((a1, "memory added by the loss (GB)", "Memory"), (a2, "loss forward + backward (s)", "Time")):
    a.set_xticks([1024, 2048, 4096]); a.set_xlim(800, 4700); a.set_ylim(0, None)
    a.set_xlabel("completion tokens per sequence (batch 4)"); a.set_ylabel(lab); a.set_title(title)
    a.grid(axis="x", visible=False)
fig.legend(*a1.get_legend_handles_labels(), frameon=False, fontsize=8.5, loc="lower center", ncol=3)
fig.suptitle("Chunking the exact loss gets almost all of the memory saving, and is faster",
             x=0.02, ha="left", fontsize=11, fontweight="bold", color=INK)
fig.tight_layout(rect=(0, 0.08, 1, 1))
save(fig, "fig10_chunked_baseline.png", layout=False)
