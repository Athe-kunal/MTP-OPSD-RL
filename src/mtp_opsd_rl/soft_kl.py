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


def liger_ce_sum(W, h, labels):
    """ce_sum via Liger's fused linear cross-entropy (Triton). Same value and gradient; the input gradient is
    computed in the forward pass, so backward does not recompute the [chunk, V] logits. Matmul in h's dtype."""
    from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
    return liger_fused_linear_cross_entropy(h, W, labels, ignore_index=-100, reduction="sum")


def liger_ce_per_token(W, h, labels):
    """ce_per_token via Liger. With reduction="none" Liger recomputes the logits in backward (like ce_per_token)."""
    from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
    return liger_fused_linear_cross_entropy(h, W, labels, ignore_index=-100, reduction="none")


def _clipped_kl_chunk(h_s, h_t, W, labels, clip):
    lp = F.log_softmax((h_s @ W.T).to(_acc_dtype(h_s)), -1)
    with torch.no_grad():
        lq = F.log_softmax((h_t @ W.T).to(_acc_dtype(h_t)), -1)
    kl = lq.exp() * (lq - lp)                      # q_v log(q_v / p_v), as F.kl_div(lp, lq, log_target=True)
    if clip is not None:
        kl = kl.clamp(max=clip)                    # OPSD's per-entry clip: clipped entries get zero gradient
    return (kl.sum(-1) * (labels != -100)).sum()


def chunked_forward_kl(W, h_s, h_t, labels, clip=None, tau=1.0, fp32=True, chunk=1024):
    """OPSD's explicit loss sum_i sum_v min(q_v log(q_v / p_v), clip) / num_valid, computed exactly on every vocabulary
    entry but chunked + checkpointed: each chunk's [chunk, V] planes are freed after the forward and rebuilt in the
    backward, so peak memory is one chunk. The baseline soft-KL must beat (no trick, no candidate set)."""
    W, h_t = W.detach(), h_t.detach()
    if fp32:  # at least fp32, never a downcast
        W, h_s, h_t = W.to(_acc_dtype(W)), h_s.to(_acc_dtype(h_s)), h_t.to(_acc_dtype(h_t))
    if tau != 1.0:
        h_s, h_t = h_s / tau, h_t / tau
    n_valid = (labels != -100).sum().clamp_min(1)
    total = h_s.new_zeros((), dtype=_acc_dtype(h_s))
    for s in range(0, h_s.shape[0], chunk):
        yc = labels[s:s + chunk]
        if (yc != -100).any():
            total = total + checkpoint(_clipped_kl_chunk, h_s[s:s + chunk], h_t[s:s + chunk], W, yc, clip,
                                       use_reentrant=False)
    return total / n_valid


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


@torch.no_grad()
def teacher_nucleus_pairs(W, h_t, eps, cap=256, chunk=1024, stats=None):
    """Teacher nucleus per row: the smallest set of top tokens with probability mass >= 1 - eps (at most `cap`).

    Returns ragged (row, token id) pairs. Missing a clipped entry outside this set changes the clipped gradient by at
    most 2 * (1 - covered mass) <= 2 * eps in L1 (report §7.3), so the candidate-set clip is within that bound.
    Rows where the top `cap` tokens hold less than 1 - eps lose that guarantee (bound 2 * (1 - their mass));
    their share is reported as stats["setclip_cap_hit_frac"].
    """
    rows, ids, n_hit = [], [], 0
    for s in range(0, h_t.shape[0], chunk):
        q = F.softmax((h_t[s:s + chunk] @ W.T).to(_acc_dtype(h_t)), -1)
        top_q, top_i = q.topk(cap, -1)
        cum = top_q.cumsum(-1)
        take = (cum - top_q) < 1 - eps                                # keep while mass before this token < 1 - eps
        n_hit += int((cum[:, -1] < 1 - eps).sum())
        r, j = take.nonzero(as_tuple=True)
        rows.append(r + s)
        ids.append(top_i[r, j])
    if stats is not None:
        stats["setclip_cap_hit_frac"] = n_hit / max(h_t.shape[0], 1)
    none = torch.zeros(0, dtype=torch.long, device=h_t.device)       # also covers h_t with 0 rows
    return torch.cat([none, *rows]), torch.cat([none, *ids])


def set_clip_correction(W, h_s, h_t, labels, ce_s, ce_t, cand, clip, stats=None, chunk=1 << 16):
    """Per-token term whose gradient w.r.t. the student logits is  q_C - Q_C * p,  where C = entries of the candidate
    set whose forward-KL term q_v log(q_v / p_v) exceeds `clip`.

    Added to the soft-KL loss (gradient p - q) it gives  Q_A p - q_A  restricted to the candidates -- exactly OPSD's
    per-vocabulary-entry clamp(max=clip) gradient whenever every clipped entry is a candidate.
    Needs no full-vocabulary tensor with grad: p_v, q_v for a candidate come from its lm_head row and each model's
    log-normaliser, which the CE pair already gives (logsumexp = CE(x) + z_x). No KL is computed.

    cand: [N, K] candidate ids per row, or ragged (rows, ids) pairs. The sampled token is always added, duplicates are
    removed. Candidates are scored without grad in chunks of `chunk` pairs; only the clipped ones (C, typically about
    one per token) get a gradient path, so memory does not grow with the candidate-set size.
    h_s [N, d] (grad), h_t [N, d], labels [N], ce_s / ce_t [N] per-token CEs (ce_s with grad). Returns [N] (0 at
    ignored positions).
    """
    N, V = h_s.shape[0], W.shape[0]
    valid = labels != -100
    lab = labels.clamp(min=0)
    ar = torch.arange(N, device=h_s.device)
    if isinstance(cand, tuple):
        rows, ids = cand
    else:
        rows, ids = ar[:, None].expand_as(cand).reshape(-1), cand.reshape(-1)
    key = torch.unique(torch.cat([rows * V + ids, ar * V + lab]))   # + sampled token, deduplicated
    key = key[valid[key // V]]
    rows, ids = key // V, key % V
    zs_x = (h_s * W[lab]).sum(-1)                                     # student logit of the sampled token (grad)
    with torch.no_grad():
        lse_s = ce_s.detach() + zs_x.detach()
        lse_t = ce_t.detach() + (h_t * W[lab]).sum(-1)
        hs = h_s.detach()
        in_c, q_all = [], []
        for s in range(0, rows.numel(), chunk):
            r, v = rows[s:s + chunk], ids[s:s + chunk]
            Wv = W[v]
            lp = (hs[r] * Wv).sum(-1) - lse_s[r]
            lq = (h_t[r] * Wv).sum(-1) - lse_t[r]
            q = lq.exp()
            in_c.append(q * (lq - lp) > clip)
            q_all.append(q)
        in_c, q_all = torch.cat(in_c), torch.cat(q_all)
        rc, vc, qc = rows[in_c], ids[in_c], q_all[in_c]
        QC = torch.zeros(N, dtype=qc.dtype, device=qc.device).index_add_(0, rc, qc)
    if stats is not None:
        n = valid.sum().clamp_min(1)
        binds = QC > 0
        stats["setclip_bind_frac"] = (binds.sum() / n).item()
        stats["setclip_QC_mean_when_binds"] = QC[binds].mean().item() if binds.any() else 0.0
        stats["setclip_nC_mean_when_binds"] = (rc.numel() / binds.sum()).item() if binds.any() else 0.0
        stats["setclip_candidates_per_token"] = (rows.numel() / n).item()
    zc = (h_s[rc] * W[vc]).sum(-1)                                    # student logits of clipped entries (grad)
    corr = torch.zeros(N, dtype=zc.dtype, device=zc.device).index_add(0, rc, qc.to(zc.dtype) * zc)
    corr = corr - QC.to(zc.dtype) * (ce_s + zs_x)                     # grad: q_C - Q_C * p   (lse = ce + z_x)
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
                 set_clip_k=None, set_clip=0.05, set_clip_extra_ids=None, set_clip_teacher_k=0,
                 set_clip_teacher_eps=0.0, set_clip_cap=256, ce_impl="torch"):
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
    set_clip_teacher_eps / set_clip_cap: also add the teacher's nucleus (smallest top set with mass >= 1 - eps, at most
            `cap` tokens); bounds the per-token error of the clipped gradient by 2 * eps (L1). See teacher_nucleus_pairs.

    ce_impl: "torch" (chunked + checkpointed F.cross_entropy) or "liger" (Liger fused linear cross-entropy).
            Only the two CEs change; the nucleus / top-k / KL-logging passes stay chunked PyTorch.

    The returned VALUE is CE_student + CE_teacher (not the KL); only its gradient is meaningful.
    """
    impls = {"torch": (ce_sum, ce_per_token), "liger": (liger_ce_sum, liger_ce_per_token)}  # built per call: patchable
    if ce_impl not in impls:
        raise ValueError(f"ce_impl must be one of {sorted(impls)}, got {ce_impl!r}")
    ce_tot, ce_tok = impls[ce_impl]
    W, h_t = W.detach(), h_t.detach()
    if fp32:
        W, h_s, h_t = W.float(), h_s.float(), h_t.float()
    set_clip_on = bool(set_clip_k or set_clip_teacher_k or set_clip_teacher_eps)
    if set_clip_on and torch.finfo(h_s.dtype).bits < 32:
        # the clip test compares q_v log(q_v / p_v) with `set_clip` per entry; in bf16 the log-probs carry ~0.1-nat
        # errors, so membership in C (and the gradient) would be wrong
        raise ValueError(f"the candidate-set clip needs fp32 or wider (got {h_s.dtype}); pass fp32=True")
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

    if set_clip_on:
        ce_s = ce_tok(W, h_s, labels)
        ce_t = ce_tok(W, h_t_aug, labels)
        N = labels.shape[0]
        ar = torch.arange(N, device=labels.device)
        rows, ids = [ar[:0]], [ar[:0]]

        def add_dense(cand):
            rows.append(ar[:, None].expand_as(cand).reshape(-1))
            ids.append(cand.reshape(-1))

        if set_clip_k:
            add_dense(topk_ids(W, h_s.detach(), set_clip_k))
        if set_clip_teacher_k:
            add_dense(topk_ids(W, h_t, set_clip_teacher_k))
        if set_clip_teacher_eps:
            vi = valid.nonzero(as_tuple=True)[0]                     # padded positions need no nucleus
            r, v = teacher_nucleus_pairs(W, h_t[vi], set_clip_teacher_eps, set_clip_cap, stats=stats)
            rows.append(vi[r])
            ids.append(v)
        if set_clip_extra_ids:
            add_dense(torch.as_tensor(set_clip_extra_ids, device=labels.device).expand(N, -1))
        corr = set_clip_correction(W, h_s, h_t, labels, ce_s, ce_t, (torch.cat(rows), torch.cat(ids)), set_clip, stats)
        return (ce_s.sum() + ce_t.sum() + corr.sum()) / n_valid

    if proxy_clip_frac is not None and proxy_clip_mode is None:
        proxy_clip_mode, proxy_clip_param = "frac", proxy_clip_frac
    if proxy_clip_mode is not None:
        ce_s = ce_tok(W, h_s, labels)                            # -log p(x)   (with grad)
        ce_t = ce_tok(W, h_t_aug, labels)                        # -log q(x)   (value from h_t)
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
    return (ce_tot(W, h_s, labels) + ce_tot(W, h_t_aug, labels)) / n_valid
