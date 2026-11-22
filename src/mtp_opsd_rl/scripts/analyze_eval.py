"""Analyze combined-eval results: per-benchmark + all-90 Avg/Pass/Maj@12, paired per-problem bootstrap CIs.

Base model results come from the earlier per-benchmark eval (outputs/opsd_1.7b/eval/base_step0_<bench>.json),
same protocol (Avg@12, T=1.0, top-p 0.95, thinking, 38,912 tokens); the base model is unaffected by the
padding fix since it is not trained.

Usage: .venv/bin/python src/mtp_opsd_rl/scripts/analyze_eval.py outputs/think_sweep thinking run1 run2 ...
"""
import json
import pathlib
import random
import sys

exp, mode, runs = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
BENCHES = ["aime24", "aime25", "hmmt25"]


def load_base():
    per, toks = {}, []
    for b in BENCHES:
        d = json.load(open(f"outputs/opsd_1.7b/eval/base_step0_{b}.json"))
        for r in d["results"]:
            per[(b, str(r["problem_id"]))] = {"acc": r["num_correct"] / r["val_n"], "pass": r["pass_at_n"],
                                               "maj": r["majority_vote_correct"]}
    return per


def load_run(run):
    d = json.load(open(exp / "eval_combined" / f"{run}_step100_{mode}.json"))
    per = {(r["bench"], str(r["problem_id"])): {"acc": r["num_correct"] / d["val_n"], "pass": r["pass_at_n"],
                                                 "maj": r["majority_vote_correct"]} for r in d["results"]}
    return per, d["metrics"]


models = {"base": (load_base(), None)}
for r in runs:
    models[r] = load_run(r)
keys = sorted(models["base"][0])
assert all(set(m[0]) == set(keys) for m in models.values()), "problem ids differ between evals"


def score(per, bench=None, k="acc"):
    sel = [per[x][k] for x in keys if bench is None or x[0] == bench]
    return 100 * sum(sel) / len(sel)


print(f"## Avg@12 (pass@12 / maj@12), {mode} eval, step 100\n")
print("| Model | " + " | ".join(BENCHES) + " | **all 90** | mean tokens | truncated |")
print("|---|" + "---|" * (len(BENCHES) + 3))
for name, (per, met) in models.items():
    cells = [f"{score(per, b):.1f} ({score(per, b, 'pass'):.0f}/{score(per, b, 'maj'):.0f})" for b in BENCHES]
    tok = f"{met['all']['mean_tokens']/1000:.1f}k" if met else "—"
    tr = f"{met['all']['truncated_pct']:.1f}%" if met else "—"
    print(f"| {name} | " + " | ".join(cells) + f" | **{score(per):.1f}** ({score(per, None, 'pass'):.0f}/{score(per, None, 'maj'):.0f}) | {tok} | {tr} |")


def paired(a, b, n_boot=10000):
    rng = random.Random(0)
    d = [models[b][0][x]["acc"] - models[a][0][x]["acc"] for x in keys]
    boots = sorted(sum(rng.choice(d) for _ in d) / len(d) * 100 for _ in range(n_boot))
    return sum(d) / len(d) * 100, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)], sum(v > 0 for v in d), sum(v < 0 for v in d)


print("\n## Paired per-problem comparison over all 90 problems (Avg@12 points, 95% bootstrap CI)\n")
print("| Comparison | diff | 95% CI | problems better / worse |")
print("|---|---|---|---|")
pairs = [("base", r) for r in runs] + [(runs[i], runs[j]) for i in range(len(runs)) for j in range(i + 1, len(runs))]
for a, b in pairs:
    m, lo, hi, w, l = paired(a, b)
    sig = " *" if lo > 0 or hi < 0 else ""
    print(f"| {b} − {a} | {m:+.1f}{sig} | [{lo:+.1f}, {hi:+.1f}] | {w} / {l} |")
print("\n`*` = 95% CI excludes 0 (eval-sampling uncertainty only; single training seed).")
