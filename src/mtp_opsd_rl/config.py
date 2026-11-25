"""Experiment configs (OmegaConf).

An experiment file names the configs it builds on and overrides what it needs:

    # configs/exp/science_opsd.yaml
    defaults: [data/sdft_science, method/opsd]
    run: {name: science_opsd}

`load_config` merges configs/base.yaml, then each `defaults` entry in order, then the experiment body, then command-line
dotlist overrides (`training.learning_rate=1e-5 run.gpus=[0,1]`); later values win. Every merged key must exist in
base.yaml or a defaults file, except keys of the `training` / `script` / `model` sections, which are trainer arguments
validated by the trainer's own argument parser.
"""
from __future__ import annotations

import pathlib

from omegaconf import DictConfig, OmegaConf

CONFIG_DIR = pathlib.Path(__file__).resolve().parents[2] / "configs"
TRAINER_SECTIONS = ("model", "training", "script")   # passed through to opsd_train.py as --key value


def _read(name_or_path: str | pathlib.Path) -> DictConfig:
    p = pathlib.Path(name_or_path)
    if not p.suffix:
        p = CONFIG_DIR / f"{name_or_path}.yaml"
    if not p.exists():
        raise FileNotFoundError(p)
    return OmegaConf.load(p)


def load_config(exp: str | pathlib.Path, overrides: list[str] | None = None) -> DictConfig:
    body = _read(exp)
    defaults = list(body.pop("defaults", []))
    cfg = _read("base")
    for part in [*(_read(d) for d in defaults), body, OmegaConf.from_dotlist(overrides or [])]:
        _check_keys(cfg, part)
        cfg = OmegaConf.merge(cfg, part)
    OmegaConf.resolve(cfg)
    missing = OmegaConf.missing_keys(cfg)
    if missing:
        raise ValueError(f"config values not set: {sorted(missing)}")
    return cfg


def _check_keys(cfg: DictConfig, part: DictConfig, path: str = "") -> None:
    """Catch typos: keys outside the trainer sections must already exist in the config built so far."""
    for k, v in part.items():
        key = f"{path}{k}"
        if path == "" and k in TRAINER_SECTIONS:
            continue
        if k not in cfg.keys():   # (`in` is False for keys whose value is still ???)
            raise KeyError(f"unknown config key {key!r}")
        if isinstance(v, DictConfig) and isinstance(OmegaConf.select(cfg, k, throw_on_missing=False), DictConfig):
            _check_keys(cfg[k], v, f"{key}.")


def trainer_argv(cfg: DictConfig) -> list[str]:
    """`--key value` arguments for opsd_train.py from the trainer sections (lists become space-separated values)."""
    argv = []
    for section in TRAINER_SECTIONS:
        for k, v in OmegaConf.to_container(cfg[section]).items():
            if v is None:
                continue
            vals = v if isinstance(v, list) else [v]
            argv += [f"--{k}", *(str(x) for x in vals)]
    return argv
