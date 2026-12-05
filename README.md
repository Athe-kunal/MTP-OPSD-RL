# MTP-OPSD-RL

On-policy self-distillation (OPSD, *Self-Distilled Reasoner*) with **soft-KL**: the forward-KL gradient from two
cross-entropies (Teoh 2026, *Multi-Token Prediction Done Right*), so no full-vocabulary logits are kept for backward,
plus OPSD's per-entry clip applied exactly on a few candidate tokens. Results and analysis: [report.md](report.md).
Blog post: [athe-kunal.github.io/MTP-OPSD-RL](https://athe-kunal.github.io/MTP-OPSD-RL/), built by GitHub Pages from
`docs/` (Settings → Pages → branch `main`, folder `/docs`).

## Setup

```bash
python3 tools/fetch_flash_attn_wheel.py   # official flash-attn 2.8.3 wheel -> wheels/ (sha256-checked)
uv sync
```

The flash-attn wheel is saved without upstream's `+cu12torch2.8cxx11abiTRUE` filename tag, which its metadata lacks;
with the tag, uv reinstalls flash-attn on every `uv run`.

## Layout

| Path | What |
|---|---|
| `configs/` | experiment configs (OmegaConf): `base.yaml`, `data/*`, `method/*`, `exp/*` |
| `src/mtp_opsd_rl/launch.py` | config-driven launcher for training and evaluation |
| `src/mtp_opsd_rl/envs/` | datasets as environments: prompts, teacher template, graders |
| `src/mtp_opsd_rl/opsd_train.py`, `opsd_trainer.py`, `data_collator.py` | trainer (TRL GOLD/SFT based) |
| `src/mtp_opsd_rl/soft_kl.py`, `packing.py` | soft-KL loss and the packed (varlen) forward |
| `src/mtp_opsd_rl/eval/eval_combined.py` | vLLM evaluator (Avg@n / pass@n / maj@n, sharded over GPUs) |
| `src/mtp_opsd_rl/scripts/analyze_eval.py` | result tables + paired bootstrap CIs |
| `tools/fetch_flash_attn_wheel.py` | one-time setup: fetch the pinned flash-attn wheel |
| `docs/` | blog post (GitHub Pages, Jekyll + minima) and every figure (`docs/assets/figures/`) |
| `tests/` | CPU tests (`test_*.py`) and GPU checks (`gpu_*.py`) |

## Running an experiment

An experiment is a config that picks a dataset and a method:

```yaml
# configs/exp/science_softkl_clip_t5.yaml
defaults: [data/sdft_science, method/softkl_clip_t5]
run:
  name: science_softkl_clip_t5
```

```bash
python -m mtp_opsd_rl.launch train configs/exp/science_softkl_clip_t5.yaml            # DDP on run.gpus
python -m mtp_opsd_rl.launch eval  configs/exp/science_softkl_clip_t5.yaml --base     # + base model
.venv/bin/python src/mtp_opsd_rl/scripts/analyze_eval.py outputs/sdft_science thinking science_opsd science_softkl_clip_t5 --eval_dir eval
```

Any value can be overridden on the command line (`training.learning_rate=1e-5 run.gpus=[0,1] eval.val_n=4`);
unknown keys are rejected. `--dry-run` prints the resolved config and the exact command. Outputs go to
`outputs/<dataset>/{ckpt,tb,logs,eval,configs}/`; the resolved config of every launched run is saved.

Configs merge in order `base.yaml` → each `defaults` entry → the experiment → command-line overrides. Sections
`model` / `training` / `script` are the trainer's arguments (`opsd_train.py`); `run` and `eval` are for the launcher.

## Datasets

| `script.env` | Train | Eval | Source of prompts / graders |
|---|---|---|---|
| `opsd_math` | OpenThoughts math 30k | AIME24 + AIME25 + HMMT25 (90) | OPSD repo |
| `sdft_science` | SciKnowEval Chemistry L-3 (2,674) | 507 MCQ | SDFT repo (idanshen/Self-Distillation) |
| `sdft_tooluse` | ToolAlpaca (4,046) | 97 tool calls | SDFT repo |

Adding a dataset: subclass `envs.base.OPDEnvBase` (`init`, `get_privileged_information`, `teacher_messages`,
`compute_reward`, `extract_answer`, `load`), register it in `envs/__init__.py`, and add `configs/data/<name>.yaml`.
The trainer and evaluator need no changes.

## Tests

```bash
uv run pytest tests -q        # CPU: soft-KL math, packing, env/collator parity, config parity, eval regrade parity
```

GPU checks (run manually on a free GPU): `tests/gpu_soft_kl_equivalence.py`, `gpu_packing_check.py`,
`gpu_set_clip_check.py` (candidate-set clip vs OPSD's explicit clipped gradient; `--rollouts` for any dataset),
`gpu_lora_serving_check.py`.
