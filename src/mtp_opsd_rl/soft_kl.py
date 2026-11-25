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


@torch.no_grad()
def topk_ids(W, h, k, chunk=1024):
    """Indices of the k largest logits of softmax(h @ W.T) per row, [N, k]. No grad, one [chunk, V] at a time."""
    return torch.cat([(h[s:s + chunk] @ W.T).topk(k, -1).indices for s in range(0, h.shape[0], chunk)])


def set_clip_correction(W, h_s, h_t, labels, ce_s, ce_t, cand, clip, stats=None):
    """Per-token term whose gradient w.r.t. the student logits is  q_{C} - Q_C * p,  where C = entries of the
    candidate set `cand` whose forward-KL term q_v log(q_v / p_v) exceeds `clip`.

    Added to the soft-KL loss (gradient p - q) it gives  Q_A p - q_A  restricted to `cand` -- exactly OPSD's
    per-vocabulary-entry clamp(max=clip) gradient whenever every clipped entry is in `cand`.
    Needs no full-vocabulary tensor with grad: p_v, q_v for v in cand come from the |cand| lm_head rows and each
    model's log-normaliser, which the CE pair already gives (logsumexp = CE(x) + z_x). No KL is computed.

    h_s [N, d] (grad), h_t [N, d], labels [N], ce_s / ce_t [N] per-token CEs (ce_s with grad), cand [N, K] ids.
    Returns [N] (0 at ignored positions).
    """
    valid = labels != -100
    lab = labels.clamp(min=0)
    cand, _ = torch.cat([cand, lab[:, None]], -1).sort(-1)           # include the sampled token; dedupe below
    dup = torch.zeros_like(cand, dtype=torch.bool)
    dup[:, 1:] = cand[:, 1:] == cand[:, :-1]
    WK = W[cand]                                                      # [N, K, d]
    zs_K = torch.einsum("nd,nkd->nk", h_s, WK)                        # student logits on cand (grad)
    zs_x = (h_s * W[lab]).sum(-1)                                     # student logit of sampled token (grad)
    with torch.no_grad():
        zt_K = torch.einsum("nd,nkd->nk", h_t, WK)
        lse_s = ce_s.detach() + zs_x.detach()
        lse_t = ce_t.detach() + (h_t * W[lab]).sum(-1)
        lp = zs_K.detach() - lse_s[:, None]
        lq = zt_K - lse_t[:, None]
        q = lq.exp()
        in_c = (q * (lq - lp) > clip) & ~dup & valid[:, None]
        qC = q * in_c
        QC = qC.sum(-1)
    if stats is not None:
        binds = in_c.any(-1)
        n = valid.sum().clamp_min(1)
        stats["setclip_bind_frac"] = (binds.sum() / n).item()
        stats["setclip_QC_mean_when_binds"] = (QC[binds].mean().item() if binds.any() else 0.0)
        stats["setclip_nC_mean_when_binds"] = (in_c.sum(-1)[binds].float().mean().item() if binds.any() else 0.0)
    corr = (qC * zs_K).sum(-1) - QC * (ce_s + zs_x)                  # grad: q_C - Q_C * p   (lse = ce + z_x)
    return corr * valid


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
                 proxy_clip_frac=None, proxy_clip_mode=None, proxy_clip_param=None, seq_ids=None,
                 set_clip_k=None, set_clip=0.05, set_clip_extra_ids=None, set_clip_teacher_k=0):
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

    set_clip_k / set_clip / set_clip_extra_ids: OPSD's per-vocabulary-entry clip clamp(q_v log(q_v/p_v), max=set_clip),
            applied exactly on a small candidate set per token: the student's top-`set_clip_k` tokens, the sampled
            token and `set_clip_extra_ids` (e.g. the <think> id). See set_clip_correction. No KL is computed.
    set_clip_teacher_k: also add the teacher's top-k tokens (one no-grad, chunked h_t @ W.T pass for the indices).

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

    if set_clip_k or set_clip_teacher_k:
        ce_s = ce_per_token(W, h_s, labels)
        ce_t = ce_per_token(W, h_t_aug, labels)
        parts = []
        if set_clip_k:
            parts.append(topk_ids(W, h_s.detach(), set_clip_k))
        if set_clip_teacher_k:
            parts.append(topk_ids(W, h_t, set_clip_teacher_k))
        cand = torch.cat(parts, -1)
        if set_clip_extra_ids:
            extra = torch.as_tensor(set_clip_extra_ids, device=cand.device, dtype=cand.dtype)
            cand = torch.cat([cand, extra.expand(cand.shape[0], -1)], -1)
        corr = set_clip_correction(W, h_s, h_t, labels, ce_s, ce_t, cand, set_clip, stats)
        return (ce_s.sum() + ce_t.sum() + corr.sum()) / n_valid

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
