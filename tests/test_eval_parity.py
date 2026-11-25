"""Eval parity: grading stored generations through the env path reproduces the pre-refactor evaluator exactly.

Takes a finished math eval (written by the old eval_combined.py, which graded with evaluate_math.py's
extract_boxed_answer / grade_answer) and regrades every generation with OPSDMathEnv: per-generation correctness,
majority-vote correctness and the summary metrics must be identical. Skipped if the result file is not present.
Run: uv run pytest tests/test_eval_parity.py -q
"""
import json
import pathlib
import sys
from collections import Counter

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "mtp_opsd_rl"))
sys.path.insert(0, str(ROOT / "src" / "mtp_opsd_rl" / "eval"))

RESULT = ROOT / "outputs/think_sweep/eval_combined/softkl_nothink_lr5e-6_len1024_setclip20think_step100_thinking.json"


@pytest.mark.skipif(not RESULT.exists(), reason="stored eval result not available")
def test_regrade_matches_stored_eval():
    from envs import load_envs
    from eval_combined import summarize

    old = json.loads(RESULT.read_text())
    envs = {(e.subset, e.uid): e for e in load_envs("opsd_math", "eval")}
    items = []
    for it in old["results"]:
        e = envs[(it["bench"], str(it["problem_id"]))]
        gens = []
        for g in it["generations"]:
            pred = e.extract_answer(g["full_generation"])
            assert (pred is not None) == g["formatted"]
            assert (e.compute_reward(g["full_generation"])[0] == 1.0) == g["correct"]
            gens.append({**g, "_key": pred})
        votes = Counter(g["_key"] for g in gens if g["formatted"])
        top = votes.most_common(1)[0][0] if votes else None
        maj = bool(votes) and next(g["correct"] for g in gens if g["_key"] == top)
        assert maj == it["majority_vote_correct"], (it["bench"], it["problem_id"])
        items.append(it)
    new_metrics = summarize(items, old["val_n"])
    assert json.dumps(new_metrics, sort_keys=True) == json.dumps(old["metrics"], sort_keys=True)
