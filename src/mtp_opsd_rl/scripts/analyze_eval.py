"""Analyze eval results: per-subset and overall Avg/Pass/Maj@n, paired per-problem bootstrap CIs vs base and between runs.

Usage (from repo root):
  .venv/bin/python src/mtp_opsd_rl/scripts/analyze_eval.py <exp_dir> <mode> run1 run2[@step] ... [--eval_dir eval_combined]

A run's result file is <exp_dir>/<eval_dir>/<run>_step<step>_<mode>.json; without @step the highest step found is used.
Base model: <exp_dir>/<eval_dir>/base_step0_<mode>.json if present, else (math only) the earlier per-benchmark eval
outputs/opsd_1.7b/eval/base_step0_<bench>.json (same protocol: Avg@12, T=1.0, top-p 0.95, thinking, 38,912 tokens).
"""
import argparse
import json
import pathlib
import random

p = argparse.ArgumentParser()
p.add_argument("exp", type=pathlib.Path)
p.add_argument("mode")
p.add_argument("runs", nargs="+")
p.add_argument("--eval_dir", default="eval_combined")
a = p.parse_args()
DIR = a.exp / a.eval_dir
LEGACY_MATH = ["aime24", "aime25", "hmmt25"]


def per_problem(results, val_n):
    return {(r["bench"], str(r["problem_id"])): {"acc": r["num_correct"] / val_n, "pass": r["pass_at_n"],
                                                 "maj": r["majority_vote_correct"]} for r in results}


def load(run):
    name, _, step = run.partition("@")
    if not step:
        found = sorted(DIR.glob(f"{name}_step*_{a.mode}.json"), key=lambda f: int(f.stem.split("_step")[-1].split("_")[0]))
        if not found:
            raise FileNotFoundError(f"no results for {name} in {DIR}")
        path = found[-1]
    else:
        path = DIR / f"{name}_step{step}_{a.mode}.json"
    d = json.load(open(path))
    return per_problem(d["results"], d["val_n"]), d["metrics"], d["val_n"]


def load_base():
    f = DIR / f"base_step0_{a.mode}.json"
    if f.exists():
        d = json.load(open(f))
        return per_problem(d["results"], d["val_n"]), d["metrics"], d["val_n"]
    per = {}
    for b in LEGACY_MATH:
        d = json.load(open(f"outputs/opsd_1.7b/eval/base_step0_{b}.json"))
        per.update(per_problem([{**r, "bench": b} for r in d["results"]], d["results"][0]["val_n"]))
    return per, None, 12


models = {"base": load_base(), **{r: load(r) for r in a.runs}}
keys = sorted(models["base"][0])
assert all(set(m[0]) == set(keys) for m in models.values()), "problem ids differ between evals"
SUBSETS = list(dict.fromkeys(k[0] for k in keys))
N, VAL_N = len(keys), models[a.runs[0]][2]


def score(per, bench=None, k="acc"):
    sel = [per[x][k] for x in keys if bench is None or x[0] == bench]
    return 100 * sum(sel) / len(sel)


print(f"## Avg@{VAL_N} (pass@{VAL_N} / maj@{VAL_N}), {a.mode} eval\n")
print("| Model | " + " | ".join(SUBSETS) + f" | **all {N}** | mean tokens | truncated |")
print("|---|" + "---|" * (len(SUBSETS) + 3))
for name, (per, met, _) in models.items():
    cells = [f"{score(per, b):.1f} ({score(per, b, 'pass'):.0f}/{score(per, b, 'maj'):.0f})" for b in SUBSETS]
    tok = f"{met['all']['mean_tokens']/1000:.1f}k" if met else "—"
    tr = f"{met['all']['truncated_pct']:.1f}%" if met else "—"
    print(f"| {name} | " + " | ".join(cells) + f" | **{score(per):.1f}** ({score(per, None, 'pass'):.0f}/{score(per, None, 'maj'):.0f}) | {tok} | {tr} |")


def paired(x, y, n_boot=10000):
    rng = random.Random(0)
    d = [models[y][0][k]["acc"] - models[x][0][k]["acc"] for k in keys]
    boots = sorted(sum(rng.choice(d) for _ in d) / len(d) * 100 for _ in range(n_boot))
    return sum(d) / len(d) * 100, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)], sum(v > 0 for v in d), sum(v < 0 for v in d)


print(f"\n## Paired per-problem comparison over all {N} problems (Avg@{VAL_N} points, 95% bootstrap CI)\n")
print("| Comparison | diff | 95% CI | problems better / worse |")
print("|---|---|---|---|")
pairs = [("base", r) for r in a.runs] + [(a.runs[i], a.runs[j]) for i in range(len(a.runs)) for j in range(i + 1, len(a.runs))]
for x, y in pairs:
    m, lo, hi, w, l = paired(x, y)
    sig = " *" if lo > 0 or hi < 0 else ""
    print(f"| {y.partition('@')[0]} − {x.partition('@')[0]} | {m:+.1f}{sig} | [{lo:+.1f}, {hi:+.1f}] | {w} / {l} |")
print("\n`*` = 95% CI excludes 0 (eval-sampling uncertainty only; single training seed).")
