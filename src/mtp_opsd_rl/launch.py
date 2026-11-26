"""Config-driven launcher for training and evaluation.

    python -m mtp_opsd_rl.launch train configs/exp/science_opsd.yaml [key=value ...] [--dry-run]
    python -m mtp_opsd_rl.launch eval  configs/exp/science_opsd.yaml [key=value ...] [--base] [--dry-run]

train: one accelerate (DDP) process per GPU in `run.gpus`, gradient accumulation chosen so that
       per_device_train_batch_size x len(gpus) x accumulation = run.effective_batch. Writes
       <exp_dir>/ckpt/<name>/ (LoRA checkpoints), <exp_dir>/tb/<name>/, <exp_dir>/logs/<name>.log and the resolved
       config <exp_dir>/configs/<name>.yaml.
eval:  thinking-mode evaluation of the run's checkpoints on the dataset's eval split (eval/eval_combined.py),
       sharded over `eval.gpus`; results in <exp_dir>/<eval.out_name>/. --base also evaluates the base model.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys

from omegaconf import OmegaConf

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from config import load_config, trainer_argv  # noqa: E402

PKG = pathlib.Path(__file__).resolve().parent          # src/mtp_opsd_rl
REPO = PKG.parents[1]
PYTHON = sys.executable


def _paths(cfg):
    exp = (REPO / cfg.run.exp_dir).resolve()
    return exp, exp / "ckpt", exp / "tb" / cfg.run.name, exp / "logs" / f"{cfg.run.name}.log"


def train_command(cfg) -> tuple[list[str], dict[str, str]]:
    exp, ckpt, tb, _ = _paths(cfg)
    n = len(cfg.run.gpus)
    per_step = cfg.training.per_device_train_batch_size * n
    if cfg.run.effective_batch % per_step:
        raise ValueError(f"effective_batch {cfg.run.effective_batch} is not a multiple of per-device batch x GPUs = {per_step}")
    ga = cfg.run.effective_batch // per_step
    cmd = [str(pathlib.Path(PYTHON).with_name("accelerate")), "launch", "--config_file", "accelerate.yaml",
           "--num_processes", str(n), "--gradient_accumulation_steps", str(ga), "--main_process_port", str(cfg.run.port),
           "opsd_train.py", *trainer_argv(cfg),
           "--gradient_accumulation_steps", str(ga), "--output_dir", str(ckpt), "--run_config", cfg.run.name,
           "--logging_dir", str(tb)]
    env = {"CUDA_VISIBLE_DEVICES": ",".join(map(str, cfg.run.gpus)), "WANDB_MODE": "disabled", "TRL_EXPERIMENTAL_SILENCE": "1"}
    return cmd, env


def eval_command(cfg, base: bool) -> list[str]:
    exp, ckpt, _, _ = _paths(cfg)
    e = cfg.eval
    steps = []
    for s in e.steps:
        if s == "final":
            saved = sorted(int(p.name.split("-")[1]) for p in (ckpt / cfg.run.name).glob("checkpoint-*"))
            if not saved:
                raise FileNotFoundError(f"no checkpoints in {ckpt / cfg.run.name}")
            s = saved[-1]
        steps.append(str(s))
    return [PYTHON, "-W", "ignore", str(PKG / "eval" / "eval_combined.py"), "--exp", str(exp), "--out_name", e.out_name,
            "--env", cfg.script.env, "--runs", cfg.run.name, "--steps", *steps, "--modes", e.mode,
            "--base_model", cfg.model.model_name_or_path, "--val_n", str(e.val_n), "--temperature", str(e.temperature),
            "--top_p", str(e.top_p), "--max_new_tokens", str(e.max_new_tokens), "--gpu_mem", str(e.gpu_mem),
            "--gpus", *map(str, e.gpus), "--shards", str(len(e.gpus)), *(["--base"] if base else [])]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["train", "eval"])
    p.add_argument("config")
    p.add_argument("overrides", nargs="*", help="dotlist overrides, e.g. training.learning_rate=1e-5")
    p.add_argument("--dry-run", action="store_true", help="print the resolved config and command, do not run")
    p.add_argument("--base", action="store_true", help="eval: also evaluate the base model")
    a = p.parse_args(argv)

    cfg = load_config(a.config, a.overrides)
    exp, _, _, log = _paths(cfg)
    if a.action == "train":
        cmd, env = train_command(cfg)
        cwd = PKG
    else:
        cmd, env, cwd = eval_command(cfg, a.base), {}, REPO
    if a.dry_run:
        print(OmegaConf.to_yaml(cfg))
        print(" ".join(f"{k}={v}" for k, v in env.items()), " ".join(cmd))
        return 0

    (exp / "configs").mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, exp / "configs" / f"{cfg.run.name}.yaml")
    if a.action == "train":
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "w") as f:
            print(f"[launch] {cfg.run.name}: logging to {log}", flush=True)
            return subprocess.call(cmd, cwd=cwd, env={**os.environ, **env}, stdout=f, stderr=subprocess.STDOUT)
    return subprocess.call(cmd, cwd=cwd, env={**os.environ, **env})


if __name__ == "__main__":
    sys.exit(main())
