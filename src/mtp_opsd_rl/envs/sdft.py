"""SDFT datasets (Shenfeld et al. 2026, "Self-Distillation Enables Continual Learning"; github.com/idanshen/Self-Distillation).

  sdft_science : SciKnowEval Chemistry L-3 multiple choice (2,674 train / 507 eval)
  sdft_tooluse : ToolAlpaca tool calls (4,046 train / 97 eval)

Prompts, the teacher template and the graders follow SDFT's original code (main.py, eval_science.py,
eval_tooluse.py at the pinned commit below); `tests/test_envs.py` checks them against verbatim copies. One deliberate
change: graders read the completion after `</think>` (see `strip_thinking`), since SDFT's patterns would also match
inside a thinking block.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from string import Template
from typing import Any

from .base import Messages, OPDEnvBase, replace_last_user, strip_thinking

SDFT_COMMIT = "d77573212fa0a3ae2eeb64b9b44db1c251f75e3e"
DATA_URL = f"https://github.com/idanshen/Self-Distillation/raw/{SDFT_COMMIT}/data"

# SDFT main.py (identical for both datasets)
TEACHER_TEMPLATE = Template("""
$orig_content

This is an example for a response to the question:
$output_text

Now answer with a response of your own, including the thinking process.
""")


def _load_split(name: str, split: str):
    from datasets import load_dataset
    url = f"{DATA_URL}/{name}/{split}_data/data-00000-of-00001.arrow"
    return load_dataset("arrow", data_files={split: url}, split=split)


class SdftScienceEnv(OPDEnvBase):
    """Student: the dataset's own [system (format instructions), user (question + options)] messages."""

    dataset = "sdft_science"
    kind = "mcq"

    def __init__(self, messages: Messages, demonstration: str = "", answer: str = "", uid: str = ""):
        self.messages, self.demonstration, self.answer = messages, demonstration, answer
        self.subset, self.uid = "science", uid

    def init(self, prompt: Messages | None = None) -> tuple[Messages, dict[str, Any]]:
        return list(self.messages), {}

    def get_privileged_information(self, action: str = "") -> str:
        return self.demonstration

    def teacher_messages(self) -> Messages:
        return replace_last_user(self.messages, TEACHER_TEMPLATE.substitute(
            orig_content=self.messages[-1]["content"], output_text=self.demonstration))

    def extract_answer(self, action: str) -> str | None:
        text = strip_thinking(action)          # SDFT eval_science.extract_xml_answer
        return text.split("<answer>")[-1].split("</answer>")[0].strip() if "<answer>" in text else None

    def compute_reward(self, action: str) -> tuple[float, bool]:
        text = strip_thinking(action)
        extracted = text.split("<answer>")[-1].split("</answer>")[0].strip()
        return float(extracted == self.answer), True

    @classmethod
    def load(cls, split: str = "train") -> list["SdftScienceEnv"]:
        ds = _load_split("science_data", split)
        if split == "train":
            return [cls(messages=r["messages"], demonstration=r["output_text"], uid=str(i)) for i, r in enumerate(ds)]
        return [cls(messages=r["prompt"], answer=r["answer"], uid=str(i)) for i, r in enumerate(ds)]


def _actions(text: str) -> list[str]:          # SDFT eval_tooluse.extract_actions
    return re.findall(r"Action:\s*(\w+)", text)


def _action_inputs(text: str) -> dict:         # SDFT eval_tooluse.extract_action_inputs
    merged = {}
    for block in re.findall(r"Action Input:\s*({.*?})", text, re.DOTALL):
        try:
            merged.update(json.loads(block))
        except json.JSONDecodeError:
            continue
    return merged


class SdftToolUseEnv(OPDEnvBase):
    """Student: the raw ToolAlpaca `prompt` (tool documentation + request) as a single user turn."""

    dataset = "sdft_tooluse"
    kind = "tooluse"

    def __init__(self, prompt: str, golden_response: list[str] | None = None, golden_answer: list[dict] | None = None,
                 uid: str = ""):
        self.prompt, self.golden_response, self.golden_answer = prompt, golden_response or [], golden_answer or []
        self.subset, self.uid = "tooluse", uid

    def init(self, prompt: Messages | None = None) -> tuple[Messages, dict[str, Any]]:
        return [{"role": "user", "content": self.prompt}], {}

    def get_privileged_information(self, action: str = "") -> str:
        return "\n".join(self.golden_response)

    def teacher_messages(self) -> Messages:
        return [{"role": "user", "content": TEACHER_TEMPLATE.substitute(
            orig_content=self.prompt, output_text=self.get_privileged_information())}]

    def extract_answer(self, action: str) -> tuple | None:
        text = strip_thinking(action)
        acts = _actions(text)
        if not acts:
            return None
        return tuple(sorted(Counter(acts).items())), json.dumps(_action_inputs(text), sort_keys=True)

    def compute_reward(self, action: str) -> tuple[float, bool]:
        """SDFT eval_tooluse.evaluate_correctness: same multiset of actions AND same merged Action Input dict."""
        text = strip_thinking(action)
        gt_inputs = {}
        for item in self.golden_answer:
            try:
                gt_inputs.update(json.loads(item["Action_Input"]))
            except Exception:
                pass
        ok = Counter(_actions(text)) == Counter(i["Action"] for i in self.golden_answer) and _action_inputs(text) == gt_inputs
        return float(ok), True

    @classmethod
    def load(cls, split: str = "train") -> list["SdftToolUseEnv"]:
        ds = _load_split("tooluse_data", split)
        return [cls(prompt=r["prompt"], golden_response=r.get("golden_response"), golden_answer=r["golden_answer"], uid=str(i))
                for i, r in enumerate(ds)]
