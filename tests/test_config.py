"""Config launcher parity: the OmegaConf configs reproduce the old env-var shell launcher exactly.

For two finished runs, the arguments from scripts/train_opsd_1b_1gpu.sh and from `launch.py train` are parsed by the
trainer's own parser (TrlParser over CustomScriptArguments, GOLDConfig, ModelConfig); every parsed field must match.
The only allowed difference is `env`, which the shell script did not have (it hard-coded the math dataset).
Run: uv run pytest tests/test_config.py -q
"""
import dataclasses
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "mtp_opsd_rl"
sys.path.insert(0, str(PKG))

from config import load_config  # noqa: E402
from launch import train_command  # noqa: E402

CASES = {  # exp config -> env vars of the shell launch that produced the run
    "math_opsd": dict(METHOD="explicit", RUN="opsd_nothink_len1024"),
    "math_softkl_clip_t5": dict(METHOD="soft_kl", RUN="softkl_nothink_lr5e-6_len1024_setclipT5", SETCLIP_K="0",
                                SETCLIP_C="0.05", SETCLIP_TEACHER_K="5"),
}


def shell_argv(env_vars):
    script = (PKG / "scripts" / "train_opsd_1b_1gpu.sh").read_text()
    script = script.replace('"$REPO_ROOT/.venv/bin/accelerate" launch', "printf '%s\\n'")
    env = {**os.environ, "GPU": "2,3", "LR": "5e-6", "MAXC": "1024", "STUDENT_THINKING": "False",
           "EXP": str(ROOT / "outputs" / "think_sweep"), **env_vars}
    out = subprocess.run(["bash", "-c", script, str(PKG / "scripts" / "train_opsd_1b_1gpu.sh")], env=env,
                         capture_output=True, text=True, check=True).stdout.splitlines()
    return out[out.index("opsd_train.py") + 1:]


def parse(argv):
    from opsd_train import CustomScriptArguments
    from trl import ModelConfig, TrlParser
    from trl.experimental.gold import GOLDConfig
    parsed = TrlParser((CustomScriptArguments, GOLDConfig, ModelConfig)).parse_args_into_dataclasses(args=argv)
    return [dataclasses.asdict(p) for p in parsed]


@pytest.mark.parametrize("exp", sorted(CASES))
def test_config_reproduces_shell_launch(exp):
    old = parse(shell_argv(CASES[exp]))
    cmd, env = train_command(load_config(ROOT / "configs" / "exp" / f"{exp}.yaml"))
    new = parse(cmd[cmd.index("opsd_train.py") + 1:])
    assert env["CUDA_VISIBLE_DEVICES"] == "2,3"
    for o, n in zip(old, new):
        diff = {k: (o[k], n[k]) for k in o if o[k] != n[k] and k != "env"}
        assert not diff, diff


def test_unknown_key_is_rejected():
    with pytest.raises(KeyError):
        load_config(ROOT / "configs" / "exp" / "science_opsd.yaml", ["eval.val_nn=4"])


def test_dataset_recipe_applied():
    cfg = load_config(ROOT / "configs" / "exp" / "tooluse_softkl_clip_t5.yaml")
    assert cfg.script.env == "sdft_tooluse" and cfg.training.num_train_epochs == 1 and cfg.training.learning_rate == 2e-5
    assert cfg.script.soft_kl_set_clip_teacher_k == 5 and cfg.run.exp_dir == "outputs/sdft_tooluse"
