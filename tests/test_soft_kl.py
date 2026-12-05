"""CPU unit tests for mtp_opsd_rl.soft_kl. Run from repo root: uv run pytest tests -q"""
import pytest
import torch
import torch.nn.functional as F

from mtp_opsd_rl import soft_kl
from mtp_opsd_rl.soft_kl import ce_sum, soft_kl_loss

N, d, V, TAU = 37, 16, 101, 1.1


def repo_forward_kl(h_s, h_t, W, labels, tau):
    """Same math as OPSDTrainer.generalized_jsd_loss with beta=0, token_clip=None."""
    s = F.log_softmax((h_s @ W.T) / tau, dim=-1)
    t = F.log_softmax((h_t @ W.T) / tau, dim=-1)
    jsd = F.kl_div(s, t, reduction="none", log_target=True)
    mask = labels != -100
    return jsd[mask].sum() / mask.sum()


def make(seed=0):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(V, d, generator=g, dtype=torch.float64, requires_grad=True)
    h_s = torch.randn(N, d, generator=g, dtype=torch.float64, requires_grad=True)
    h_t = torch.randn(N, d, generator=g, dtype=torch.float64)
    labels = torch.randint(0, V, (N,), generator=g)
    labels[::5] = -100  # some ignored positions (prompt / padding)
    return W, h_s, h_t, labels


def grad_hs(loss, h_s):
    return torch.autograd.grad(loss, h_s, retain_graph=True)[0]


def test_ce_sum_matches_plain_ce():
    W, h_s, _, labels = make()
    ref = F.cross_entropy(h_s @ W.T, labels, ignore_index=-100, reduction="sum")
    assert torch.allclose(ce_sum(W, h_s, labels, chunk=8), ref)


def test_gradient_equals_forward_kl():
    W, h_s, h_t, labels = make()
    g_ref = grad_hs(repo_forward_kl(h_s, h_t, W, labels, TAU), h_s)
    g_soft = grad_hs(soft_kl_loss(W, h_s / TAU, h_t / TAU, labels), h_s)
    assert torch.allclose(g_soft, g_ref, atol=1e-10)


def test_chunking_does_not_change_gradient():
    W, h_s, h_t, labels = make(1)
    g_big = grad_hs(soft_kl_loss(W, h_s, h_t, labels), h_s)
    orig = soft_kl.ce_sum
    soft_kl.ce_sum = lambda W_, h_, y_: orig(W_, h_, y_, chunk=7)
    try:
        g_small = grad_hs(soft_kl_loss(W, h_s, h_t, labels), h_s)
    finally:
        soft_kl.ce_sum = orig
    assert torch.allclose(g_big, g_small, atol=1e-12)


def test_label_choice_is_irrelevant():
    W, h_s, h_t, labels = make(2)
    other = torch.randint(0, V, (N,))
    other[labels == -100] = -100  # same mask, different token ids
    g1 = grad_hs(soft_kl_loss(W, h_s, h_t, labels), h_s)
    g2 = grad_hs(soft_kl_loss(W, h_s, h_t, other), h_s)
    assert torch.allclose(g1, g2, atol=1e-10)


def test_ignored_positions_get_zero_grad_and_head_untouched():
    W, h_s, h_t, labels = make(3)
    soft_kl_loss(W, h_s, h_t, labels).backward()
    assert torch.all(h_s.grad[labels == -100] == 0)
    assert W.grad is None  # W is detached inside the loss


def test_per_token_clip_matches_clamped_per_token_kl():
    W, h_s, h_t, labels = make(4)
    s = F.log_softmax(h_s @ W.T, -1)
    t = F.log_softmax(h_t @ W.T, -1)
    kl_tok = (t.exp() * (t - s)).sum(-1)              # per-TOKEN KL (summed over vocab first)
    mask = labels != -100
    c = kl_tok[mask].median().item()                  # clip about half the tokens
    ref = kl_tok.clamp(max=c)[mask].sum() / mask.sum()
    stats = {}
    g_ref = grad_hs(ref, h_s)
    g_soft = grad_hs(soft_kl_loss(W, h_s, h_t, labels, token_clip=c, stats=stats), h_s)
    assert torch.allclose(g_soft, g_ref, atol=1e-10)
    assert abs(stats["kl_mean"] - (kl_tok[mask].sum() / mask.sum()).item()) < 1e-10
    assert 0.3 < stats["clip_frac"] < 0.7


def test_ce_per_token_matches_ce_sum():
    from mtp_opsd_rl.soft_kl import ce_per_token
    W, h_s, _, labels = make(5)
    v = ce_per_token(W, h_s, labels, chunk=7)
    assert torch.allclose(v.sum(), ce_sum(W, h_s, labels, chunk=7))
    assert torch.all(v[labels == -100] == 0)


def test_proxy_clip_zero_equals_plain_soft_kl():
    W, h_s, h_t, labels = make(6)
    g0 = grad_hs(soft_kl_loss(W, h_s, h_t, labels), h_s)
    g1 = grad_hs(soft_kl_loss(W, h_s, h_t, labels, proxy_clip_frac=0.0), h_s)
    assert torch.allclose(g0, g1, atol=1e-12)


def test_proxy_clip_gradient_is_kl_on_kept_tokens():
    """Gradient == forward-KL gradient summed over tokens NOT in the top-frac |log p(x) - log q(x)|, / n_valid."""
    W, h_s, h_t, labels = make(7)
    frac = 0.25
    s = F.log_softmax(h_s @ W.T, -1)
    t = F.log_softmax(h_t @ W.T, -1)
    valid = labels != -100
    lab = labels.clamp(min=0)
    dis = (s.gather(-1, lab[:, None]) - t.gather(-1, lab[:, None]))[:, 0].abs().detach()
    k = round(frac * int(valid.sum()))
    drop_idx = dis.masked_fill(~valid, -1).topk(k).indices
    keep = valid.clone(); keep[drop_idx] = False
    kl_tok = (t.exp() * (t - s)).sum(-1)
    ref = kl_tok[keep].sum() / valid.sum()
    stats = {}
    g_ref = grad_hs(ref, h_s)
    g_new = grad_hs(soft_kl_loss(W, h_s, h_t, labels, proxy_clip_frac=frac, stats=stats), h_s)
    assert torch.allclose(g_new, g_ref, atol=1e-10)
    assert abs(stats["proxy_clip_frac"] - k / int(valid.sum())) < 1e-6   # stat computed in float32
    assert torch.all(g_new[~keep] == 0)          # dropped and ignored tokens get no gradient


def test_mask_first_completion_token():
    import sys, pathlib, types
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src" / "mtp_opsd_rl"))
    src = (pathlib.Path(__file__).resolve().parents[1] / "src/mtp_opsd_rl/opsd_trainer.py").read_text()
    body = src[src.index("    def _maybe_mask_first"):src.index("    def _completion_forward")]
    ns = {"torch": torch}
    exec("class _T:\n" + body, ns)
    stub = ns["_T"](); stub.mask_first_completion_token = True
    labels = torch.tensor([[-100, 5, 6, 7], [-100, -100, 8, 9], [-100, -100, -100, -100], [1, 2, -100, -100]])
    out = stub._maybe_mask_first(labels)
    assert out.tolist() == [[-100, -100, 6, 7], [-100, -100, -100, 9], [-100, -100, -100, -100], [-100, 2, -100, -100]]
    assert labels[0, 1] == 5                        # input not modified in place


def test_proxy_threshold_mode_gradient_is_kl_on_kept_tokens():
    W, h_s, h_t, labels = make(8)
    s = F.log_softmax(h_s @ W.T, -1); t = F.log_softmax(h_t @ W.T, -1)
    valid = labels != -100; lab = labels.clamp(min=0)
    dis = (s.gather(-1, lab[:, None]) - t.gather(-1, lab[:, None]))[:, 0].abs().detach()
    thr = dis[valid].median().item()
    keep = valid & (dis <= thr)
    ref = (t.exp() * (t - s)).sum(-1)[keep].sum() / valid.sum()
    seq = torch.arange(N) // 10
    g_ref = grad_hs(ref, h_s)
    g_new = grad_hs(soft_kl_loss(W, h_s, h_t, labels, proxy_clip_mode="thr", proxy_clip_param=thr, seq_ids=seq), h_s)
    assert torch.allclose(g_new, g_ref, atol=1e-10)


def test_proxy_per_sequence_fraction():
    from mtp_opsd_rl.soft_kl import proxy_keep_mask
    dis = torch.tensor([5., 1, 1, 1, 1, 9, 2, 2, 2, 2.])
    seq = torch.tensor([0] * 5 + [1] * 5)
    keep = proxy_keep_mask(dis, torch.ones(10, dtype=torch.bool), "frac_seq", 0.2, seq)
    assert keep.tolist() == [False, True, True, True, True, False, True, True, True, True]   # top-1 of EACH sequence


def test_dir_down_keeps_only_teacher_disliked_tokens():
    W, h_s, h_t, labels = make(9)
    s = F.log_softmax(h_s @ W.T, -1); t = F.log_softmax(h_t @ W.T, -1)
    valid = labels != -100; lab = labels.clamp(min=0)
    signed = (s.gather(-1, lab[:, None]) - t.gather(-1, lab[:, None]))[:, 0].detach()   # log p(x) - log q(x)
    keep = valid & (signed > 0)
    assert 0 < keep.sum() < valid.sum()
    ref = (t.exp() * (t - s)).sum(-1)[keep].sum() / valid.sum()
    g_ref = grad_hs(ref, h_s)
    g_new = grad_hs(soft_kl_loss(W, h_s, h_t, labels, proxy_clip_mode="dir_down", proxy_clip_param=0.0,
                                 seq_ids=torch.zeros(N, dtype=torch.long)), h_s)
    assert torch.allclose(g_new, g_ref, atol=1e-10)
    assert torch.all(g_new[valid & ~keep] == 0)


def _clipped_ref(h_s, h_t, W, labels, c):
    s = F.log_softmax(h_s @ W.T, -1); t = F.log_softmax(h_t @ W.T, -1)
    jsd = F.kl_div(s, t, reduction="none", log_target=True).clamp(max=c)
    mask = labels != -100
    return jsd[mask].sum() / mask.sum()


def test_set_clip_with_full_candidate_set_equals_opsd_clip():
    W, h_s, h_t, labels = make(10)
    h_s2 = (h_s * 2).detach().requires_grad_(); h_t2 = h_t * 2           # sharper -> the clip binds often
    c = 0.05
    g_ref = grad_hs(_clipped_ref(h_s2, h_t2, W, labels, c), h_s2)
    stats = {}
    g_new = grad_hs(soft_kl_loss(W, h_s2, h_t2, labels, set_clip_k=V, set_clip=c, stats=stats), h_s2)
    assert stats["setclip_bind_frac"] > 0.3
    assert torch.allclose(g_new, g_ref, atol=1e-9)


def test_set_clip_small_set_matches_restricted_formula_and_extra_ids():
    W, h_s, h_t, labels = make(11)
    h_s2 = (h_s * 2).detach().requires_grad_(); h_t2 = h_t * 2
    c, k, extra = 0.05, 3, [7, 42]
    lp = F.log_softmax(h_s2 @ W.T, -1).detach(); lq = F.log_softmax(h_t2 @ W.T, -1)
    p, q = lp.exp(), lq.exp()
    K = torch.zeros_like(p, dtype=torch.bool)
    K.scatter_(-1, lp.topk(k, -1).indices, True); K[:, extra] = True
    K.scatter_(-1, labels.clamp(min=0)[:, None], True)
    C = (q * (lq - lp) > c) & K
    g_logit = (p - q) + q * C - (q * C).sum(-1, keepdim=True) * p          # d loss_i / d z_i
    valid = (labels != -100)[:, None]
    g_ref = (g_logit * valid) @ W / valid.sum()
    g_new = grad_hs(soft_kl_loss(W, h_s2, h_t2, labels, set_clip_k=k, set_clip=c, set_clip_extra_ids=extra), h_s2)
    assert torch.allclose(g_new, g_ref, atol=1e-9)


def test_set_clip_teacher_only_candidates():
    W, h_s, h_t, labels = make(12)
    h_s2 = (h_s * 2).detach().requires_grad_(); h_t2 = h_t * 2
    c, kt = 0.05, 4
    lp = F.log_softmax(h_s2 @ W.T, -1).detach(); lq = F.log_softmax(h_t2 @ W.T, -1)
    p, q = lp.exp(), lq.exp()
    K = torch.zeros_like(p, dtype=torch.bool)
    K.scatter_(-1, lq.topk(kt, -1).indices, True); K.scatter_(-1, labels.clamp(min=0)[:, None], True)
    C = (q * (lq - lp) > c) & K
    g_logit = (p - q) + q * C - (q * C).sum(-1, keepdim=True) * p
    valid = (labels != -100)[:, None]
    g_ref = (g_logit * valid) @ W / valid.sum()
    g_new = grad_hs(soft_kl_loss(W, h_s2, h_t2, labels, set_clip_k=0, set_clip_teacher_k=kt, set_clip=c), h_s2)
    assert torch.allclose(g_new, g_ref, atol=1e-9)


def _restricted_clip_grad(h_s2, h_t2, W, labels, K, c):
    lp = F.log_softmax(h_s2 @ W.T, -1).detach(); lq = F.log_softmax(h_t2 @ W.T, -1)
    p, q = lp.exp(), lq.exp()
    C = (q * (lq - lp) > c) & K
    g_logit = (p - q) + q * C - (q * C).sum(-1, keepdim=True) * p
    valid = (labels != -100)[:, None]
    return (g_logit * valid) @ W / valid.sum(), (p, q, lp, lq, valid)


def test_set_clip_teacher_nucleus_matches_restricted_formula():
    W, h_s, h_t, labels = make(13)
    h_s2 = (h_s * 2).detach().requires_grad_(); h_t2 = h_t * 2
    c, eps = 0.05, 0.1
    q = F.softmax(h_t2 @ W.T, -1)
    sq, si = q.sort(-1, descending=True)
    take = (sq.cumsum(-1) - sq) < 1 - eps                     # smallest prefix with mass >= 1 - eps
    K = torch.zeros_like(q, dtype=torch.bool).scatter_(-1, si, take)
    K.scatter_(-1, labels.clamp(min=0)[:, None], True)
    assert 1 < K.sum(-1).float().mean() < V / 2
    g_ref, _ = _restricted_clip_grad(h_s2, h_t2, W, labels, K, c)
    g_new = grad_hs(soft_kl_loss(W, h_s2, h_t2, labels, set_clip=c, set_clip_teacher_eps=eps, set_clip_cap=V), h_s2)
    assert torch.allclose(g_new, g_ref, atol=1e-9)


def test_set_clip_nucleus_error_within_bound():
    """Per-token logit-space error of the nucleus clip vs the exact clip is <= 2 * eps (L1)."""
    W, h_s, h_t, labels = make(14)
    h_s2 = (h_s * 3).detach(); h_t2 = h_t * 3
    c = 0.05
    lp = F.log_softmax(h_s2 @ W.T, -1); lq = F.log_softmax(h_t2 @ W.T, -1)
    p, q = lp.exp(), lq.exp()
    C = q * (lq - lp) > c
    exact = (p - q) + q * C - (q * C).sum(-1, keepdim=True) * p
    for eps in (0.2, 0.05, 0.01):
        sq, si = q.sort(-1, descending=True)
        K = torch.zeros_like(C).scatter_(-1, si, (sq.cumsum(-1) - sq) < 1 - eps)
        CK = C & K
        approx = (p - q) + q * CK - (q * CK).sum(-1, keepdim=True) * p
        assert torch.all((approx - exact).abs().sum(-1) <= 2 * eps + 1e-12)


def test_set_clip_refuses_low_precision():
    W, h_s, h_t, labels = make(15)
    W, h_s, h_t = W.detach().bfloat16(), h_s.detach().bfloat16().requires_grad_(), h_t.bfloat16()
    try:
        soft_kl_loss(W, h_s, h_t, labels, set_clip_teacher_eps=0.01, set_clip_cap=V)
    except ValueError:
        pass
    else:
        raise AssertionError("bf16 candidate-set clip should be rejected")
    soft_kl_loss(W, h_s, h_t, labels, fp32=True, set_clip_teacher_eps=0.01, set_clip_cap=V)  # upcast: allowed
    soft_kl_loss(W, h_s, h_t, labels)                                         # plain soft-KL: allowed in bf16


def test_set_clip_nucleus_cap_hit_stat():
    """setclip_cap_hit_frac = share of VALID tokens whose top-`cap` teacher mass is below 1 - eps."""
    W, h_s, h_t, labels = make(16)
    eps, cap = 0.05, 8
    q = F.softmax(h_t @ W.T, -1)
    valid = labels != -100
    expected = (q.topk(cap, -1).values.sum(-1)[valid] < 1 - eps).double().mean().item()
    assert 0 < expected < 1
    stats = {}
    soft_kl_loss(W, h_s, h_t, labels, set_clip_teacher_eps=eps, set_clip_cap=cap, stats=stats)
    assert abs(stats["setclip_cap_hit_frac"] - expected) < 1e-12


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Liger is a Triton (CUDA) kernel")
@pytest.mark.parametrize("mode", [{}, {"proxy_clip_frac": 0.2}, {"set_clip_teacher_eps": 0.01, "set_clip_cap": 64},
                                  {"set_clip_teacher_k": 5}])
def test_liger_ce_matches_torch(mode):
    # fp32 at a realistic hidden size; liger must give the same loss and h_s gradient as the chunked torch path
    g = torch.Generator().manual_seed(0)
    n, dd, vv = 700, 256, 3000
    W = torch.randn(vv, dd, generator=g).cuda() * 0.05
    h_t = torch.randn(n, dd, generator=g).cuda()
    h_s0 = (h_t + 0.3 * torch.randn(n, dd, generator=g).cuda())
    labels = torch.randint(0, vv, (n,), generator=g).cuda()
    labels[::7] = -100
    out = {}
    for impl in ("torch", "liger"):
        h_s = h_s0.clone().requires_grad_()
        loss = soft_kl_loss(W, h_s, h_t, labels, tau=TAU, ce_impl=impl, **mode)
        loss.backward()
        out[impl] = (loss.detach(), h_s.grad)
    (lt, gt), (ll, gl) = out["torch"], out["liger"]
    assert torch.allclose(lt, ll, rtol=1e-5, atol=1e-5)
    assert torch.allclose(gt, gl, rtol=1e-4, atol=1e-7), (gt - gl).abs().max()


def test_unknown_ce_impl_raises():
    W, h_s, h_t, labels = make()
    with pytest.raises(ValueError, match="ce_impl"):
        soft_kl_loss(W, h_s, h_t, labels, ce_impl="cce")


def test_chunked_kl_matches_opsd_clipped_loss():
    # exact per-entry clip on every vocabulary entry: value and gradient equal OPSD's loss, independent of the chunking
    from mtp_opsd_rl.soft_kl import chunked_forward_kl
    W, h_s, h_t, labels = make(12)
    h_s2 = (h_s * 2).detach().requires_grad_(); h_t2 = h_t * 2
    for clip in (None, 0.05):
        ref = _clipped_ref(h_s2 / TAU, h_t2 / TAU, W, labels, clip) if clip else repo_forward_kl(h_s2, h_t2, W, labels, TAU)
        out = chunked_forward_kl(W, h_s2, h_t2, labels, clip=clip, tau=TAU, chunk=7)
        assert torch.allclose(out, ref, atol=1e-12)
        assert torch.allclose(grad_hs(out, h_s2), grad_hs(ref, h_s2), atol=1e-12)
    # the clip must bind here, or the clipped case above would not test it
    assert not torch.allclose(chunked_forward_kl(W, h_s2, h_t2, labels, clip=0.05, tau=TAU),
                              chunked_forward_kl(W, h_s2, h_t2, labels, tau=TAU))
