"""Padding-free (packed) forward for OPSD via flash-attention varlen (cu_seqlens).

Why: the collator right-pads prompts, so a padded row is [prompt | PAD... | completion].
Flash-attention skips the pads, but HF assigns position_ids = arange(L), so the completion's
RoPE positions jump over the padding (teacher gaps of ~1000 positions, because reference
solutions differ in length). Also, slicing at the batch-max prompt length makes the first
completion token of shorter prompts be predicted from a PAD position.

Packing removes all pads: real tokens of all rows are concatenated into one [1, T] sequence,
position_ids restart at 0 for each row (exactly as vLLM saw the prompt + completion), and
cu_seqlens stops attention from crossing rows. It also skips the compute on padded
completion slots.
"""
import torch
import torch.nn.functional as F


def pack(input_ids, attention_mask):
    """Flatten the real (mask==1) tokens of a right/middle-padded batch into one packed sequence.

    Returns
      model_kwargs: dict for model(...) -> input_ids [1,T], position_ids [1,T], cu_seq_lens_q/k [B+1] int32,
                    max_length_q/k int. Call the model with attention_mask=None.
      rank:         [B, L] position of each padded slot among its row's real tokens (meaningless where mask==0)
      cu:           [B+1] row offsets into the packed sequence
    """
    mask = attention_mask.bool()
    lens = mask.sum(1)
    rank = mask.long().cumsum(1) - 1
    cu = F.pad(lens.cumsum(0), (1, 0)).to(torch.int32)
    max_len = int(lens.max())
    model_kwargs = {
        "input_ids": input_ids[mask].unsqueeze(0),       # row-major: row 0's tokens, then row 1's, ...
        "position_ids": rank[mask].unsqueeze(0),          # restarts at 0 for every row
        "cu_seq_lens_q": cu, "cu_seq_lens_k": cu,
        "max_length_q": max_len, "max_length_k": max_len,
    }
    return model_kwargs, rank, cu


def predictor_rows(rank, attention_mask, cu, start):
    """Packed row index of the hidden state that predicts each padded slot t in [start, L).

    The predictor of a real token is the previous REAL token of the same row (rank - 1), so
    padding gaps are skipped. Slots with mask==0 get row 0 and valid=False (their labels are -100).
    Returns rows [B, L-start] (long), valid [B, L-start] (bool).
    """
    valid = attention_mask[:, start:].bool()
    rows = cu[:-1, None].long() + rank[:, start:] - 1
    return torch.where(valid, rows, torch.zeros_like(rows)), valid
