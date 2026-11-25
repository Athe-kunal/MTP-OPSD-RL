import torch


class SelfDistillationDataCollator:
    """
    Data collator for self-distillation that creates both student and teacher inputs.

    Each feature carries `student_messages` and `teacher_messages`, built by the dataset env (see envs/), which owns
    the dataset's prompts and teacher template. This collator only applies the chat template (thinking flag per role)
    and tokenizes.

    To enable batch-level operations (like original GKD), we pad prompts to the same length
    within each batch, and track the actual (unpadded) prompt lengths for loss masking.
    """

    def __init__(
        self,
        tokenizer,
        max_length=2048,
        reason_first=False,
        student_thinking=False,
        teacher_thinking=True,
    ):
        if reason_first:
            raise NotImplementedError(
                "reason_first built a math-specific teacher-reasoning prompt from problem/solution fields; "
                "it is not supported with env datasets")
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.reason_first = reason_first
        self.student_thinking = student_thinking
        self.teacher_thinking = teacher_thinking

        # Set padding side explicitly for consistency
        print(f"[DataCollator] Original padding_side: {self.tokenizer.padding_side}")
        self.tokenizer.padding_side = "right"
        print(f"[DataCollator] Set padding_side to: {self.tokenizer.padding_side}")

    def _encode(self, prompts, prefix):
        """Right-pad to the longest prompt in the batch; keep the true per-example lengths for loss masking."""
        lengths = [len(ids) for ids in self.tokenizer(prompts, padding=False, truncation=True,
                                                       max_length=self.max_length)["input_ids"]]
        max_len = max(lengths)
        enc = self.tokenizer(prompts, padding="max_length", truncation=True, max_length=max_len, return_tensors="pt")
        return {
            f"{prefix}_prompts": enc["input_ids"],
            f"{prefix}_prompt_attention_mask": enc["attention_mask"],
            f"{prefix}_prompt_length": max_len,  # Single value for batch!
            f"{prefix}_prompt_lengths_per_example": torch.tensor(lengths),
        }

    def __call__(self, features):
        student_prompts = [
            self.tokenizer.apply_chat_template(f["student_messages"], tokenize=False, add_generation_prompt=True,
                                               enable_thinking=self.student_thinking)
            for f in features
        ]
        teacher_prompts = [
            self.tokenizer.apply_chat_template(f["teacher_messages"], tokenize=False, add_generation_prompt=True,
                                               enable_thinking=self.teacher_thinking)
            for f in features
        ]
        return {**self._encode(student_prompts, "student"), **self._encode(teacher_prompts, "teacher")}
