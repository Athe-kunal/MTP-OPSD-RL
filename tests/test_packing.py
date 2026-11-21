"""CPU unit tests for mtp_opsd_rl.packing. Run from repo root: PYTHONPATH=src:tests python -c ..."""
import torch

from mtp_opsd_rl.packing import pack, predictor_rows

PAD = 0


def make_batch():
    # rows: [prompt | PAD gap | completion | PAD tail]; prompt region padded to 6, completion to 5
    rows = [
        ([11, 12, 13, 14, 15, 16], [21, 22, 23, 24, 25]),   # longest prompt, full completion
        ([31, 32, 33], [41, 42, 43]),                        # gap of 3, short completion
        ([51, 52], [61, 62, 63, 64, 65]),                    # gap of 4
        ([71, 72, 73, 74], [81, PAD, 83, 84]),               # PAD token generated mid-completion
    ]
    P, C = 6, 5
    ids = torch.full((len(rows), P + C), PAD)
    for i, (p, c) in enumerate(rows):
        ids[i, : len(p)] = torch.tensor(p)
        ids[i, P : P + len(c)] = torch.tensor(c)
    return ids, (ids != PAD).long(), P, rows


def test_pack_layout_and_positions():
    ids, am, P, rows = make_batch()
    kw, rank, cu = pack(ids, am)
    real = [[t for t in p + c if t != PAD] for p, c in rows]
    assert kw["input_ids"][0].tolist() == sum(real, [])                       # pads removed, rows concatenated
    assert kw["position_ids"][0].tolist() == sum([list(range(len(r))) for r in real], [])  # restart per row
    assert cu.tolist() == [0] + torch.tensor([len(r) for r in real]).cumsum(0).tolist()
    assert cu.dtype == torch.int32 and kw["max_length_q"] == max(len(r) for r in real)


def test_predictor_is_previous_real_token():
    ids, am, P, rows = make_batch()
    kw, rank, cu = pack(ids, am)
    rows_idx, valid = predictor_rows(rank, am, cu, P)
    flat = kw["input_ids"][0]
    for i in range(ids.shape[0]):
        seq = [t.item() for t, m in zip(ids[i], am[i]) if m]                  # this row's real tokens
        for j in range(ids.shape[1] - P):
            t = P + j
            if not am[i, t]:
                assert not valid[i, j]
                continue
            assert valid[i, j]
            k = int(am[i, : t + 1].sum()) - 1                                  # index of slot t among real tokens
            assert flat[rows_idx[i, j]].item() == seq[k - 1]                   # predictor = previous real token
            assert flat[rows_idx[i, j] + 1].item() == ids[i, t].item()         # and it is followed by the target


def test_first_completion_token_predicted_from_last_prompt_token():
    ids, am, P, rows = make_batch()
    kw, rank, cu = pack(ids, am)
    rows_idx, valid = predictor_rows(rank, am, cu, P)
    flat = kw["input_ids"][0]
    for i, (p, c) in enumerate(rows):
        assert flat[rows_idx[i, 0]].item() == p[-1]                            # never a PAD position


def test_matches_padded_slice_when_no_padding():
    torch.manual_seed(0)
    ids = torch.randint(1, 100, (3, 12))
    am = torch.ones_like(ids)
    kw, rank, cu = pack(ids, am)
    rows_idx, valid = predictor_rows(rank, am, cu, 5)
    legacy = torch.arange(ids.numel()).view(3, 12)[:, 4:-1]                    # repo slice [:, sp-1:-1]
    assert valid.all() and torch.equal(rows_idx, legacy)
