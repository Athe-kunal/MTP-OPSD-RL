"""Env parity tests (CPU; need the HF cache / network for the datasets and the Qwen3 tokenizer).

  * opsd_math: the env + new collator give token-identical student/teacher batches to the pre-refactor collator
    (tests/reference/old_data_collator.py), and the eval prompts equal eval_combined.py's old prompt string.
  * sdft_science / sdft_tooluse: conversations and graders equal SDFT's original code (tests/reference/sdft_reference.py).
Run: uv run pytest tests/test_envs.py -q
"""
import json
import pathlib
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "mtp_opsd_rl"))
sys.path.insert(0, str(ROOT / "tests"))

from envs import ENVS, load_envs, strip_thinking  # noqa: E402
from envs.opsd_math import EVAL_BENCHES  # noqa: E402
from reference import sdft_reference as ref  # noqa: E402

N = 64  # examples per check


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")


def rows(envs):
    return [{"student_messages": e.init()[0], "teacher_messages": e.teacher_messages()} for e in envs]


def test_registry():
    assert set(ENVS) == {"opsd_math", "sdft_science", "sdft_tooluse"}


# ------------------------------------------------------------------ opsd_math
@pytest.mark.parametrize("student_thinking,teacher_thinking", [(False, True), (True, True)])
def test_math_training_batches_token_identical(tok, student_thinking, teacher_thinking):
    from datasets import load_dataset
    from data_collator import SelfDistillationDataCollator
    from reference.old_data_collator import SelfDistillationDataCollator as OldCollator

    raw = load_dataset("siyanzhao/Openthoughts_math_30k_opsd", split="train").select(range(N))
    envs = load_envs("opsd_math", "train")[:N]
    kw = dict(max_length=20000, student_thinking=student_thinking, teacher_thinking=teacher_thinking)
    old = OldCollator(tok, reason_first=False, **kw)([{"problem": r["problem"], "solution": r["solution"]} for r in raw])
    new = SelfDistillationDataCollator(tok, **kw)(rows(envs))
    assert set(new) == set(old)
    for k in old:
        if torch.is_tensor(old[k]):
            assert torch.equal(old[k], new[k]), k
        else:
            assert old[k] == new[k], k


def test_math_eval_prompts_match_old_evaluator():
    from datasets import load_dataset
    envs = load_envs("opsd_math", "eval")
    assert len(envs) == 90
    i = 0
    for bench, (hf, split, pk, ak, ik) in EVAL_BENCHES.items():
        for j, ex in enumerate(load_dataset(hf, split=split)):
            e = envs[i]
            old_text = f"{ex[pk]}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
            assert e.init()[0] == [{"role": "user", "content": old_text}]
            assert (e.subset, e.uid, e.answer) == (bench, str(ex.get(ik, j)), str(ex[ak]))
            i += 1


def test_math_grader():
    e = load_envs("opsd_math", "eval")[0]
    assert e.compute_reward(f"... so the answer is \\boxed{{{e.answer}}}")[0] == 1.0
    assert e.compute_reward("no box here")[0] == 0.0
    assert e.extract_answer("\\boxed{1} then \\boxed{2}") == "2"


# ------------------------------------------------------------------ SDFT
def _sdft_raw(name, split):
    from envs.sdft import _load_split
    return _load_split(name, split)


def test_science_conversations_match_sdft():
    raw = _sdft_raw("science_data", "train").select(range(N))
    for r, e in zip(raw, load_envs("sdft_science", "train")[:N]):
        exp = ref.science_format_example(r)
        assert e.init()[0] == exp["prompt"]
        assert e.teacher_messages() == exp["teacher_prompt"]
    ev = load_envs("sdft_science", "eval")
    assert len(ev) == 507 and ev[0].init()[0] == _sdft_raw("science_data", "eval")[0]["prompt"]


def test_tooluse_conversations_match_sdft():
    raw = _sdft_raw("tooluse_data", "train").select(range(N))
    for r, e in zip(raw, load_envs("sdft_tooluse", "train")[:N]):
        exp = ref.tooluse_format_example(r)
        assert e.init()[0] == exp["prompt"]
        assert e.teacher_messages() == exp["teacher_prompt"]
    assert len(load_envs("sdft_tooluse", "eval")) == 97


SCIENCE_RESPONSES = ["<reasoning>x</reasoning>\n<answer>\nA\n</answer>", "<answer>B</answer>", "A", "no tags at all",
                     "<answer>A</answer> then <answer>C</answer>", "<answer> D </answer>"]


def test_science_grader_matches_sdft():
    for e in load_envs("sdft_science", "eval")[:8]:
        for resp in SCIENCE_RESPONSES:
            assert e.compute_reward(resp)[0] == float(ref.extract_xml_answer(resp) == e.answer), resp


def test_tooluse_grader_matches_sdft():
    envs = load_envs("sdft_tooluse", "eval")
    for e in envs[:20]:
        gold = e.golden_answer
        good = "\n".join(f"Thought: ok\nAction: {g['Action']}\nAction Input: {g['Action_Input']}" for g in gold)
        cands = [good, good.replace("Action:", "Act:"), "Action: wrongTool\nAction Input: {}",
                 good + "\nAction: extraTool\nAction Input: {}", f"Action: {gold[0]['Action']}\nAction Input: {{\"x\": 1}}"]
        for resp in cands:
            assert e.compute_reward(resp)[0] == float(ref.evaluate_correctness([resp], [gold])[0]), resp
    assert sum(e.compute_reward("\n".join(f"Action: {g['Action']}\nAction Input: {g['Action_Input']}"
                                          for g in e.golden_answer))[0] for e in envs) >= 0.9 * len(envs)


def test_thinking_block_is_ignored_by_graders():
    e = load_envs("sdft_tooluse", "eval")[0]
    gold = "\n".join(f"Action: {g['Action']}\nAction Input: {g['Action_Input']}" for g in e.golden_answer)
    assert e.compute_reward("<think>maybe Action: otherTool</think>\n\n" + gold)[0] == 1.0
    assert strip_thinking("no think tags") == "no think tags"
    s = load_envs("sdft_science", "eval")[0]
    assert s.compute_reward(f"<think>is it <answer>Z</answer>?</think><answer>{s.answer}</answer>")[0] == 1.0
