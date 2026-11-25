"""OPSD math (Self-Distilled Reasoner): OpenThoughts math 30k for training, AIME24 / AIME25 / HMMT25 for evaluation.

Prompts are copied from this repo's original `data_collator.py` (training) and `eval/eval_combined.py` (evaluation);
`tests/test_envs.py` checks they render token-identically to the pre-refactor code. Note the two differ on purpose
(OPSD's own code): training prompts start with "Problem: ", evaluation prompts do not.
"""
from __future__ import annotations

from typing import Any

from .base import Messages, OPDEnvBase
from .math_grading import extract_boxed_answer, grade_answer

TRAIN_ID = "siyanzhao/Openthoughts_math_30k_opsd"
INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
TRANSITION = (
    "\n\nAfter reading the reference solution above, make sure you truly understand "
    "the reasoning behind each step — do not copy or paraphrase it. Now, using your "
    "own words and independent reasoning, derive the same final answer to the problem above. "
    "Think step by step, explore different approaches, and don't be afraid to backtrack "
    "or reconsider if something doesn't work out:\n"
)
EVAL_BENCHES = {  # subset -> (hf id, split, problem key, answer key, id key)
    "aime24": ("HuggingFaceH4/aime_2024", "train", "problem", "answer", "id"),
    "aime25": ("yentinglin/aime_2025", "train", "problem", "answer", "problem_idx"),
    "hmmt25": ("MathArena/hmmt_feb_2025", "train", "problem", "answer", "problem_idx"),
}


class OPSDMathEnv(OPDEnvBase):
    dataset = "opsd_math"
    kind = "math"

    def __init__(self, problem: str, solution: str = "", answer: str = "", subset: str = "openthoughts", uid: str = "",
                 eval_prompt: bool = False):
        self.problem, self.solution, self.answer = problem, solution, answer
        self.subset, self.uid, self.eval_prompt = subset, uid, eval_prompt

    def init(self, prompt: Messages | None = None) -> tuple[Messages, dict[str, Any]]:
        text = f"{self.problem}\n\n{INSTRUCTION}" if self.eval_prompt else f"Problem: {self.problem}\n\n{INSTRUCTION}"
        return [{"role": "user", "content": text}], {}

    def get_privileged_information(self, action: str = "") -> str:
        return self.solution

    def teacher_messages(self) -> Messages:
        return [{"role": "user", "content": (
            f"Problem: {self.problem}\n\n"
            f"Here is a reference solution to this problem:\n"
            f"=== Reference Solution Begin ===\n{self.solution}\n=== Reference Solution End ===\n"
            f"{TRANSITION}\n"
            f"{INSTRUCTION}"
        )}]

    def extract_answer(self, action: str) -> str | None:
        return extract_boxed_answer(action)

    def compute_reward(self, action: str) -> tuple[float, bool]:
        return float(bool(grade_answer(extract_boxed_answer(action), self.answer))), True

    @classmethod
    def load(cls, split: str = "train") -> list["OPSDMathEnv"]:
        from datasets import load_dataset
        if split == "train":
            return [cls(problem=r["problem"], solution=r["solution"], uid=str(i))
                    for i, r in enumerate(load_dataset(TRAIN_ID, split="train"))]
        if split == "eval":
            envs = []
            for bench, (hf, hf_split, pk, ak, ik) in EVAL_BENCHES.items():
                for i, ex in enumerate(load_dataset(hf, split=hf_split)):
                    envs.append(cls(problem=ex[pk], answer=str(ex[ak]), subset=bench, uid=str(ex.get(ik, i)),
                                    eval_prompt=True))
            return envs
        raise ValueError(f"opsd_math has splits 'train' and 'eval', not {split!r}")
