"""Dataset environments: one object per example, the only thing the trainer and evaluator know about a dataset.

Slim copy of nano-opd's `opd/envs/base.py` (`OPDEnvBase`): same method names and meaning, without the skyrl_gym,
wandb and rollout-worker dependencies. One addition: an env also builds its *teacher* conversation
(`teacher_messages`), because every dataset here comes with its own teacher template (OPSD's reference-solution
template for math, SDFT's demonstration template for science / tool use).

Contract
  init()                         -> (student conversation, metadata)       what the student sees
  get_privileged_information(a)  -> str                                    what only the teacher sees
  teacher_messages()             -> teacher conversation                   student context + privileged info
  compute_reward(a)              -> (reward, done)                         1.0 / 0.0 correctness of a completion
  extract_answer(a)              -> hashable | None                        canonical answer, for majority voting
  load(split)                    -> list[env]                              "train" for training, "eval" for evaluation
"""
from __future__ import annotations

import abc
from typing import Any, ClassVar, Hashable

Messages = list[dict[str, str]]


def strip_thinking(text: str) -> str:
    """The final answer of a completion: everything after the last `</think>` (unchanged if there is none).

    Graders written for non-thinking models (SDFT's) look for patterns such as `Action:` or `<answer>` anywhere in
    the text; in thinking mode the reasoning block can contain the same patterns, so they grade the answer only.
    """
    return text.rsplit("</think>", 1)[-1]


def replace_last_user(messages: Messages, content: str) -> Messages:
    """Copy of `messages` whose last turn (a user turn) has new content; earlier turns (e.g. system) are kept."""
    assert messages[-1]["role"] == "user", "the last turn of a prompt must be the user turn"
    return [*messages[:-1], {"role": "user", "content": content}]


class OPDEnvBase(abc.ABC):
    """One dataset example. Subclasses set `dataset` / `kind` and implement the abstract methods."""

    dataset: ClassVar[str]   # registry name, e.g. "sdft_science"
    kind: ClassVar[str]      # task family, e.g. "math", "mcq", "tooluse"
    subset: str              # per-instance: reporting group, e.g. "aime24" (metrics are given per subset and overall)
    uid: str                 # per-instance: stable id within the subset (pairs examples across runs for paired CIs)

    @abc.abstractmethod
    def init(self, prompt: Messages | None = None) -> tuple[Messages, dict[str, Any]]:
        """Student conversation (system/user turns, no assistant turn) and metadata."""

    @abc.abstractmethod
    def get_privileged_information(self, action: str = "") -> str:
        """Ground truth for the teacher (reference solution / demonstration). Fixed per example for OPSD-style envs,
        so `action` (the student's completion) is ignored."""

    @abc.abstractmethod
    def teacher_messages(self) -> Messages:
        """Teacher conversation: the student's context plus the privileged information, in this dataset's template."""

    @abc.abstractmethod
    def compute_reward(self, action: str) -> tuple[float, bool]:
        """(1.0 if `action` is correct else 0.0, done=True). Requires the env to carry its answer (eval split)."""

    def extract_answer(self, action: str) -> Hashable | None:
        """Canonical predicted answer for majority voting; None if the completion has no parsable answer."""
        return None

    @classmethod
    @abc.abstractmethod
    def load(cls, split: str = "train") -> list["OPDEnvBase"]:
        """All examples of a split."""
