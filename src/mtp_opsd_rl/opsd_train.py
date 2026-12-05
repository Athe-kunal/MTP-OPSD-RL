import os
import wandb

from datasets import Dataset
from transformers import AutoTokenizer, GenerationConfig

from trl import (
    LogCompletionsCallback,
    ModelConfig,
    ScriptArguments,
    TrlParser,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)
from trl.experimental.gold import GOLDConfig
from opsd_trainer import OPSDTrainer
from envs import ENVS, load_envs
from dataclasses import dataclass, field

# Enable logging in a Hugging Face Space
os.environ.setdefault("TRACKIO_SPACE_ID", "trl-trackio")


@dataclass
class CustomScriptArguments(ScriptArguments):
    """Extended script arguments with Thinking Machines loss option."""

    use_tinker_loss: bool = field(
        default=False,
        metadata={
            "help": "Use Thinking Machines style on-policy reverse KL loss instead of GKD's full-vocab JSD loss. "
            "This is much more memory efficient (O(1) vs O(vocab_size) per token)."
        },
    )
    fixed_teacher: bool = field(
        default=False,
        metadata={
            "help": "Use the initial policy (step 0) as a fixed teacher. Only works with use_peft=True. "
            "The teacher will use the base model without LoRA adapters, while the student updates."
        },
    )
    run_config: str = field(
        default=None,
        metadata={
            "help": "Run name for this experiment. Will be used for both the output directory "
            "(appended to output_dir) and WandB run name. If not specified, will generate "
            "automatic name based on hyperparameters."
        },
    )
    presence_penalty: float = field(
        default=0.0,
        metadata={
            "help": "Float that penalizes new tokens based on whether they appear in the generated text so far. "
            "Values > 0 encourage the model to use new tokens, while values < 0 encourage the model to repeat tokens."
        },
    )
    env: str = field(
        default="opsd_math",
        metadata={"help": f"Training dataset (env registry name): one of {sorted(ENVS)}."},
    )
    reason_first: bool = field(
        default=False,
        metadata={
            "help": "Let the teacher model first rationalize (generate rationalization explictly) about the given reasoning first then act as teacher."
        },
    )
    top_k_loss: int = field(
        default=0,
        metadata={
            "help": "Restrict the JSD loss to only the top-k tokens of the teacher distribution. Both student and "
            "teacher distributions are renormalized over these k tokens before computing JSD. "
            "Set to 0 (default) to use the full vocabulary."
        },
    )
    jsd_token_clip: float = field(
        default=0.05,
        metadata={
            "help": "Clip the JSD loss for each token to a maximum value. This can improve stability by preventing "
            "extremely high-loss stylistic tokens from dominating the training signal. Set to 0 for no clipping."
        },
    )

    use_ema_teacher: bool = field(
        default=False,
        metadata={
            "help": "Use an exponential moving average (EMA) of student weights as the teacher. "
            "The EMA teacher is a smoothly-lagged version of the student, avoiding the teacher "
            "collapsing to the current policy (dynamic) or staying frozen (fixed_teacher). "
            "Mutually exclusive with fixed_teacher."
        },
    )
    ema_decay: float = field(
        default=0.999,
        metadata={
            "help": "EMA decay factor. Higher values make the teacher change more slowly. "
            "Typical range: 0.99–0.9999. Only used when use_ema_teacher=True."
        },
    )
    student_thinking: bool = field(
        default=False,
        metadata={
            "help": "Whether to enable Qwen3 thinking mode for the student during rollout. "
            "Default False (matches the main OPSD setup: student rolls out without <think>)."
        },
    )
    soft_kl: bool = field(
        default=False,
        metadata={
            "help": "Compute the forward-KL gradient with the KL gradient-recovery trick (two fused CEs on "
            "post-norm hidden states) instead of materializing full-vocab logits. Requires --beta 0."
        },
    )
    soft_kl_token_clip: float = field(
        default=0.0,
        metadata={"help": "Per-TOKEN KL clip for soft_kl (0 = off). Not the same as --jsd_token_clip (per vocab entry)."},
    )
    soft_kl_log_kl: bool = field(
        default=False,
        metadata={"help": "Log the true per-token forward KL in soft_kl mode (one extra no-grad chunked pass)."},
    )
    soft_kl_fp32: bool = field(
        default=False,
        metadata={"help": "Run soft_kl CE matmuls in fp32 (avoids bf16 cancellation between the two CE gradients)."},
    )
    packed_attention: bool = field(
        default=True,
        metadata={"help": "Padding-free forwards via flash-attn varlen (cu_seqlens): per-row positions restart at 0 "
                          "(no RoPE gap from prompt padding) and the first completion token is predicted from the last real "
                          "prompt token. Requires flash_attention_2."},
    )
    soft_kl_proxy_clip_frac: float = field(
        default=0.0,
        metadata={"help": "soft_kl only, KL-free: drop this fraction of tokens with the largest |CE_T - CE_S| "
                          "(teacher/student disagreement on the sampled token). 0 = off."},
    )
    soft_kl_proxy_clip_mode: str = field(
        default="",
        metadata={"help": "soft_kl only, KL-free token selection on d=|CE_T - CE_S|: frac | frac_seq | mad_seq | thr | dir_down ('' = off)."},
    )
    soft_kl_proxy_clip_param: float = field(
        default=0.0,
        metadata={"help": "Parameter of soft_kl_proxy_clip_mode: fraction (frac, frac_seq), k (mad_seq) or d threshold in nats (thr)."},
    )
    soft_kl_set_clip_k: int = field(
        default=0,
        metadata={"help": "soft_kl only: apply OPSD's per-vocab-entry clip exactly on the student's top-k tokens "
                          "(+ sampled token + --soft_kl_set_clip_extra). 0 = off."},
    )
    soft_kl_set_clip: float = field(default=0.05, metadata={"help": "Clip value for --soft_kl_set_clip_k (OPSD: 0.05)."})
    soft_kl_set_clip_teacher_k: int = field(
        default=0, metadata={"help": "Also add the teacher's top-k tokens to the clip candidate set (no-grad teacher pass)."}
    )
    soft_kl_set_clip_teacher_eps: float = field(
        default=0.0, metadata={"help": "Also add the teacher's nucleus (mass >= 1 - eps) to the clip candidates; bounds the "
                                       "per-token clipped-gradient error by 2*eps (report §7.3). 0 = off."}
    )
    soft_kl_set_clip_cap: int = field(default=256, metadata={"help": "Max teacher-nucleus size per token."})
    chunked_kl: bool = field(
        default=False, metadata={"help": "OPSD's explicit forward KL (with --jsd_token_clip as its per-entry clip), "
                                         "computed exactly in checkpointed chunks on the hidden states. Needs --beta 0."}
    )
    soft_kl_ce_impl: str = field(
        default="torch", metadata={"help": "Soft-KL cross-entropy backend: torch (chunked + checkpointed) | liger "
                                           "(Liger fused linear cross-entropy)."}
    )
    soft_kl_set_clip_extra: str = field(
        default="",
        metadata={"help": "Comma-separated tokens always added to the clip candidate set, e.g. '<think>'."},
    )
    mask_first_completion_token: bool = field(
        default=False,
        metadata={"help": "Exclude the first completion token of every row from the loss (both losses)."},
    )
    teacher_thinking: bool = field(
        default=True,
        metadata={
            "help": "Whether to enable Qwen3 thinking mode for the teacher when scoring student tokens. "
            "Default True. Set to False for the matched non-thinking ablation (both nonthink)."
        },
    )


if __name__ == "__main__":
    parser = TrlParser((CustomScriptArguments, GOLDConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()

    ################
    # WandB Run Name & Output Directory
    ################
    # Format learning rate (e.g., 2e-4 -> "2e-4" or 0.0002 -> "2e-4")
    lr_str = f"{training_args.learning_rate:.0e}".replace("e-0", "e-")

    # Get number of processes from environment (set by accelerate launch)
    num_processes = int(os.environ.get("WORLD_SIZE", 1))

    # Calculate effective batch size
    effective_batch_size = (
        training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps * num_processes
    )

    # Use custom run_config if provided, otherwise generate automatic name
    if script_args.run_config:
        full_wandb_run_config = f"{script_args.run_config}_lr{lr_str}_bs{effective_batch_size}"
        # Append run_config to output_dir if it doesn't already end with it
        if not training_args.output_dir.endswith(script_args.run_config):
            from pathlib import Path

            training_args.output_dir = str(Path(training_args.output_dir) / script_args.run_config)
    else:
        # Extract model name from path (e.g., "Qwen3-1.7B" from "/home/siyanzhao/models/Qwen3-1.7B")
        model_name = model_args.model_name_or_path.split("/")[-1]

        # Create concise run name
        full_wandb_run_config = (
            f"opsd_{model_name}_"
            f"lr{lr_str}_"
            f"bs{effective_batch_size}_"
            f"tok{training_args.max_completion_length}"
        )

        # Add fixed_teacher to wandb name if enabled
        if script_args.fixed_teacher:
            full_wandb_run_config += "_fixteach"

    # Print configuration info
    print(f"\n{'='*80}")
    print(f"RUN CONFIGURATION")
    print(f"{'='*80}")
    print(f"WandB Run Name: {full_wandb_run_config}")
    print(f"Output Directory: {training_args.output_dir}")
    print(f"{'='*80}\n")

    ################
    # WandB Initialization
    ################
    # Validate fixed_teacher argument
    if script_args.fixed_teacher and not model_args.use_peft:
        raise ValueError(
            "fixed_teacher=True requires use_peft=True. As the fixed teacher is implemented by disabling LoRA adapters."
        )

    # Only initialize wandb on main process (LOCAL_RANK 0 or not set), and only if it's a requested logger
    report_to = training_args.report_to or []
    if isinstance(report_to, str):
        report_to = [report_to]
    use_wandb = "wandb" in report_to or "all" in report_to
    if use_wandb and os.environ.get("LOCAL_RANK", "0") == "0":
        wandb.init(
            entity=training_args.wandb_entity,
            project=training_args.wandb_project,
            name=full_wandb_run_config,
            config={
                "model_name": model_args.model_name_or_path,
                "learning_rate": training_args.learning_rate,
                "per_device_train_batch_size": training_args.per_device_train_batch_size,
                "gradient_accumulation_steps": training_args.gradient_accumulation_steps,
                "effective_batch_size": effective_batch_size,
                "num_train_epochs": training_args.num_train_epochs,
                "max_completion_length": training_args.max_completion_length,
                "temperature": training_args.temperature,
                "beta": training_args.beta,
                "lmbda": training_args.lmbda,
                "max_length": training_args.max_length,
                "use_peft": model_args.use_peft,
                "lora_r": model_args.lora_r if model_args.use_peft else None,
                "lora_alpha": model_args.lora_alpha if model_args.use_peft else None,
                "gradient_checkpointing": training_args.gradient_checkpointing,
                "num_processes": num_processes,
                "use_tinker_loss": script_args.use_tinker_loss,
                "fixed_teacher": script_args.fixed_teacher,
                "top_k_loss": script_args.top_k_loss if script_args.top_k_loss > 0 else None,
                "use_ema_teacher": script_args.use_ema_teacher,
                "ema_decay": script_args.ema_decay if script_args.use_ema_teacher else None,
            },
        )

    ################
    # Model & Tokenizer
    ################
    import torch

    # Determine dtype - handle both old torch_dtype and new dtype attributes
    if hasattr(model_args, "torch_dtype") and model_args.torch_dtype is not None:
        if isinstance(model_args.torch_dtype, str):
            dtype_map = {
                "bfloat16": torch.bfloat16,
                "bf16": torch.bfloat16,
                "float16": torch.float16,
                "fp16": torch.float16,
                "float32": torch.float32,
                "fp32": torch.float32,
            }
            model_dtype = dtype_map.get(model_args.torch_dtype.lower(), torch.bfloat16)
        else:
            model_dtype = model_args.torch_dtype
    elif hasattr(model_args, "dtype") and model_args.dtype is not None:
        model_dtype = model_args.dtype
    else:
        model_dtype = torch.bfloat16

    print(f"\n{'='*80}")
    print(f"Loading model with dtype: {model_dtype}")
    print(f"Using attention implementation: {model_args.attn_implementation or 'flash_attention_2'}")
    print(f"{'='*80}\n")

    model_kwargs = dict(
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        attn_implementation=model_args.attn_implementation or "flash_attention_2",
        # string, not torch.dtype: training args get JSON-serialized by logging callbacks (tensorboard)
        torch_dtype=str(model_dtype).removeprefix("torch."),
        use_cache=False if training_args.gradient_checkpointing else True,
    )
    quantization_config = get_quantization_config(model_args)
    if quantization_config is not None:
        # Passing None would not be treated the same as omitting the argument, so we include it only when valid.
        model_kwargs["device_map"] = get_kbit_device_map()
        model_kwargs["quantization_config"] = quantization_config

    training_args.model_init_kwargs = model_kwargs

    # No separate teacher model needed - we use the same model with privileged info

    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        padding_side="left",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ################
    # Dataset
    ################
    # Load the math dataset with ground truth solutions
    ################
    # Training
    ################
    # Add presence_penalty to training_args so it can be accessed in the trainer
    training_args.presence_penalty = script_args.presence_penalty

    # Dataset: student / teacher conversations from the env registry (src/mtp_opsd_rl/envs)
    envs = load_envs(script_args.env, "train")
    train_dataset = Dataset.from_list([{"student_messages": e.init()[0], "teacher_messages": e.teacher_messages()} for e in envs])
    print(f"DATASET: {script_args.env} ({len(train_dataset)} training examples)")

    _extra_ids = []
    for t in filter(None, (x.strip() for x in script_args.soft_kl_set_clip_extra.split(","))):
        i = tokenizer.convert_tokens_to_ids(t)
        if i is None or i == tokenizer.unk_token_id:
            raise ValueError(f"--soft_kl_set_clip_extra: unknown token {t!r}")
        _extra_ids.append(i)
    if script_args.soft_kl_set_clip_k or script_args.soft_kl_set_clip_teacher_k or script_args.soft_kl_set_clip_teacher_eps:
        print(f"SET-CLIP: per-entry clip {script_args.soft_kl_set_clip} on student top-{script_args.soft_kl_set_clip_k}"
              f" + sampled token + extra ids {_extra_ids} + teacher top-{script_args.soft_kl_set_clip_teacher_k}"
              f" + teacher nucleus eps={script_args.soft_kl_set_clip_teacher_eps} (cap {script_args.soft_kl_set_clip_cap})")
    trainer = OPSDTrainer(
        model=model_args.model_name_or_path,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=None,
        processing_class=tokenizer,
        peft_config=get_peft_config(model_args),
        use_thinking_machines_loss=script_args.use_tinker_loss,
        fixed_teacher=script_args.fixed_teacher,
        reason_first=script_args.reason_first,
        top_k_loss=script_args.top_k_loss if script_args.top_k_loss > 0 else None,
        jsd_token_clip=script_args.jsd_token_clip if script_args.jsd_token_clip > 0 else None,
        use_ema_teacher=script_args.use_ema_teacher,
        ema_decay=script_args.ema_decay,
        student_thinking=script_args.student_thinking,
        teacher_thinking=script_args.teacher_thinking,
        soft_kl=script_args.soft_kl,
        soft_kl_token_clip=script_args.soft_kl_token_clip if script_args.soft_kl_token_clip > 0 else None,
        soft_kl_log_kl=script_args.soft_kl_log_kl,
        soft_kl_fp32=script_args.soft_kl_fp32,
        packed_attention=script_args.packed_attention,
        soft_kl_proxy_clip_frac=script_args.soft_kl_proxy_clip_frac if script_args.soft_kl_proxy_clip_frac > 0 else None,
        mask_first_completion_token=script_args.mask_first_completion_token,
        soft_kl_proxy_clip_mode=script_args.soft_kl_proxy_clip_mode or None,
        soft_kl_proxy_clip_param=script_args.soft_kl_proxy_clip_param,
        soft_kl_set_clip_k=script_args.soft_kl_set_clip_k or None,
        soft_kl_set_clip=script_args.soft_kl_set_clip,
        soft_kl_set_clip_extra_ids=_extra_ids or None,
        soft_kl_set_clip_teacher_k=script_args.soft_kl_set_clip_teacher_k,
        soft_kl_set_clip_teacher_eps=script_args.soft_kl_set_clip_teacher_eps,
        soft_kl_set_clip_cap=script_args.soft_kl_set_clip_cap,
        soft_kl_ce_impl=script_args.soft_kl_ce_impl,
        chunked_kl=script_args.chunked_kl,
    )

    if training_args.eval_strategy != "no":
        generation_config = GenerationConfig(
            max_new_tokens=training_args.max_completion_length,
            do_sample=True,
            temperature=training_args.temperature,
        )
        completions_callback = LogCompletionsCallback(trainer, generation_config, num_prompts=8)
        trainer.add_callback(completions_callback)

    trainer.train()

    trainer.save_model(training_args.output_dir)
