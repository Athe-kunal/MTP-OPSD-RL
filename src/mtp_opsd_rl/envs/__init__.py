"""Dataset registry. Adding a dataset = one OPDEnvBase subclass + one entry here + one configs/data/*.yaml."""
from .base import Messages, OPDEnvBase, strip_thinking
from .opsd_math import OPSDMathEnv
from .sdft import SdftScienceEnv, SdftToolUseEnv

ENVS: dict[str, type[OPDEnvBase]] = {cls.dataset: cls for cls in (OPSDMathEnv, SdftScienceEnv, SdftToolUseEnv)}


def load_envs(dataset: str, split: str = "train") -> list[OPDEnvBase]:
    if dataset not in ENVS:
        raise KeyError(f"unknown dataset {dataset!r}; registered: {sorted(ENVS)}")
    return ENVS[dataset].load(split)


__all__ = ["ENVS", "Messages", "OPDEnvBase", "load_envs", "strip_thinking"]
