"""Soft-KL: forward KL(teacher || student) gradients from two hard-label cross-entropies.

Implements the KL gradient-recovery trick (Teoh 2026, "Multi-Token Prediction Done Right")
for OPSD. No [N, V] logit tensor is kept for backward.
"""
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _acc_dtype(t):
    # at least float32 (bf16 -> fp32 for a stable log-softmax), never downcast fp64
    return torch.promote_types(t.dtype, torch.float32)


def _ce_chunk(h, W, labels):
    # logits for one chunk only
    logits = (h @ W.T).to(_acc_dtype(h))
    return F.cross_entropy(logits, labels, ignore_index=-100, reduction="sum")


def ce_sum(W, h, labels, chunk=1024):
    """Sum of CE(labels, softmax(h @ W.T)) over positions with labels != -100.

    h: [N, d], labels: [N], W: [V, d] (no grad).
    Chunked + checkpointed: each chunk's [chunk, V] logits are freed after the
    forward and recomputed during backward, so peak memory is one chunk.
    """
    total = h.new_zeros((), dtype=_acc_dtype(h))
    for s in range(0, h.shape[0], chunk):
        hc, yc = h[s:s + chunk], labels[s:s + chunk]
        if (yc != -100).any():
            total = total + checkpoint(_ce_chunk, hc, W, yc, use_reentrant=False)
    return total


def _ce_chunk_vec(h, W, labels):
    logits = (h @ W.T).to(_acc_dtype(h))
    return F.cross_entropy(logits, labels, ignore_index=-100, reduction="none")


def ce_per_token(W, h, labels, chunk=1024):
    """Per-position CE [N] (0 where labels == -100). Same chunking/checkpointing as ce_sum."""
    out = []
    for s in range(0, h.shape[0], chunk):
        hc, yc = h[s:s + chunk], labels[s:s + chunk]
        if (yc != -100).any():
            out.append(checkpoint(_ce_chunk_vec, hc, W, yc, use_reentrant=False))
        else:
            out.append(h.new_zeros(hc.shape[0], dtype=_acc_dtype(h)))
    return torch.cat(out)


@torch.no_grad()
def per_token_forward_kl(W, h_s, h_t, chunk=1024):
    """KL(q_i || p_i) VALUE per position, [N]. No grad, chunked: peak memory is one chunk of logits."""
    out = []
    for s in range(0, h_s.shape[0], chunk):
        lp = F.log_softmax((h_s[s:s + chunk] @ W.T).to(_acc_dtype(h_s)), -1)
        lq = F.log_softmax((h_t[s:s + chunk] @ W.T).to(_acc_dtype(h_t)), -1)
        out.append((lq.exp() * (lq - lp)).sum(-1))
    return torch.cat(out)


def proxy_keep_mask(dis, valid, mode, param, seq_ids=None, signed=None):
    """Which tokens to KEEP given the disagreement dis = |log p(x) - log q(x)| (no KL involved).

    mode="frac"     : drop the top `param` fraction of valid tokens in the whole batch
    mode="frac_seq" : drop the top `param` fraction of valid tokens within each generation (seq_ids)
    mode="mad_seq"  : per generation, drop robust outliers: log d > median + param * 1.4826 * MAD (log d)
    mode="thr"      : drop tokens with d > param (nats)
    mode="dir_down" : direction-aware; needs signed = log p(x) - log q(x). KEEP only tokens the teacher dislikes
                      (signed > param, default 0): their KL gradient pushes the student's token down; tokens the
                      teacher likes at least as much (the "pull-up" part) are dropped.
    """
    keep = valid.clone()
    if mode == "dir_down":
        return keep & (signed > (param or 0.0))
    if mode == "thr":
        return keep & (dis <= param)
    groups = [valid] if mode == "frac" else [valid & (seq_ids == r) for r in seq_ids[valid].unique()]
    for g in groups:
        n = int(g.sum())
        if n == 0:
            continue
        d = dis[g]
        if mode in ("frac", "frac_seq"):
            k = int(round(param * n))
            if k >= n:
                drop = torch.ones_like(d, dtype=torch.bool)
            elif k > 0:
                drop = d > d.kthvalue(n - k).values
            else:
                continue
        elif mode == "mad_seq":
            ld = torch.log(d + 1e-6)
            med = ld.median()
            mad = (ld - med).abs().median()
            drop = ld > med + param * 1.4826 * mad
        else:
            raise ValueError(f"unknown proxy clip mode {mode}")
        idx = g.nonzero(as_tuple=True)[0]
        keep[idx[drop]] = False
    return keep


def soft_kl_loss(W, h_s, h_t, labels, token_clip=None, compute_kl=False, stats=None, fp32=False, tau=1.0,
                 proxy_clip_frac=None, proxy_clip_mode=None, proxy_clip_param=None, seq_ids=None):
    """Loss whose gradient w.r.t. h_s equals that of
        sum_i KL(q_i || p_i) / num_valid                          (token_clip=None)
        sum_i clamp(KL(q_i || p_i), max=token_clip) / num_valid   (per-TOKEN clip)

    W:      [V, d] LM head (detached here; must be frozen)
    h_s:    [N, d] student post-norm hidden, requires grad
    h_t:    [N, d] teacher post-norm hidden
    tau:    softmax temperature; applied to the hidden states AFTER the optional fp32 upcast
            (W(h/tau) = (Wh)/tau; dividing a bf16 h by tau first would round every logit)
    labels: [N]    any valid token ids at completion positions, -100 elsewhere
    compute_kl: also compute the true KL value (one extra no-grad chunked pass) for logging
    stats:  optional dict, filled with "kl_mean" (and "clip_frac") when the KL is computed
    fp32:   run the CE matmuls in fp32. Each CE gradient is dominated by the large -W[x] term,
            and the KL gradient is their small difference; in bf16 that subtraction loses
            precision (catastrophic cancellation). Costs one fp32 copy of W (V*d*4 bytes).
    proxy_clip_frac: KL-FREE per-token clip. Drop (zero gradient) the given fraction of valid tokens with
            the largest |CE_T - CE_S| = |log p(x) - log q(x)| -- the teacher/student disagreement on the
            sampled token, which ranks tokens almost like the per-token KL (Spearman 0.98, report §6).
            Uses only the per-token CEs the loss computes anyway: no extra vocabulary pass, no KL.
            (Shorthand for proxy_clip_mode="frac", proxy_clip_param=proxy_clip_frac.)
    proxy_clip_mode / proxy_clip_param / seq_ids: general KL-free selection, see proxy_keep_mask;
            seq_ids [N] = generation index of each position (needed for the per-sequence modes).

    The returned VALUE is CE_student + CE_teacher (not the KL); only its gradient is meaningful.
    """
    W, h_t = W.detach(), h_t.detach()
    if fp32:
        W, h_s, h_t = W.float(), h_s.float(), h_t.float()
    if tau != 1.0:
        h_s, h_t = h_s / tau, h_t / tau
    valid = labels != -100
    n_valid = valid.sum().clamp_min(1)  # clipped tokens stay in the denominator, as with clamp()

    if token_clip is not None or compute_kl:
        kl = per_token_forward_kl(W, h_s.detach(), h_t)
        if stats is not None:
            stats["kl_mean"] = (kl[valid].sum() / n_valid).item()
        if token_clip is not None:
            clipped = valid & (kl > token_clip)          # clamp(max=c) has zero grad here
            labels = labels.masked_fill(clipped, -100)   # drop these tokens from BOTH CEs
            if stats is not None:
                stats["clip_frac"] = (clipped.sum() / n_valid).item()

    # Straight-through routing: forward value is exactly h_t,
    # but backward sends  -(grad w.r.t. h_t_aug)  into h_s.
    h_t_aug = h_t + (h_s.detach() - h_s)

    if proxy_clip_frac is not None and proxy_clip_mode is None:
        proxy_clip_mode, proxy_clip_param = "frac", proxy_clip_frac
    if proxy_clip_mode is not None:
        ce_s = ce_per_token(W, h_s, labels)                      # -log p(x)   (with grad)
        ce_t = ce_per_token(W, h_t_aug, labels)                  # -log q(x)   (value from h_t)
        signed = (ce_t - ce_s).detach()                          # log p(x) - log q(x)
        dis = signed.abs()                                       # |log p(x) - log q(x)|
        keep = proxy_keep_mask(dis, valid, proxy_clip_mode, proxy_clip_param, seq_ids, signed=signed)
        if stats is not None:
            stats["proxy_clip_frac"] = ((valid & ~keep).sum() / n_valid).item()
            stats["abs_logratio_mean"] = (dis[valid].mean()).item()
            stats["ce_s_mean"] = (ce_s.detach()[valid].mean()).item()
            stats["ce_t_mean"] = (ce_t.detach()[valid].mean()).item()
        return ((ce_s + ce_t) * keep).sum() / n_valid           # dropped tokens: zero grad, stay in denominator

    # grad wrt h_s:  W^T(p - e_x)  +  (-1) * W^T(q - e_x)  =  W^T(p - q)
    return (ce_sum(W, h_s, labels) + ce_sum(W, h_t_aug, labels)) / n_valid
