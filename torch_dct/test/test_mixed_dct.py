"""Tests for mixed-length (ragged) batched DCT/IDCT.

These tests mirror the speech feature-extraction scenario: windows of
different lengths are zero-padded into one batch and must produce exactly the
same valid coefficients / reconstructed samples as processing every window
individually in double precision (tolerance 1e-9), with Parseval energy
conservation, zero effect of padding on results and gradients, and
order/grouping invariance.
"""

import numpy as np
import pytest
import torch

import torch_dct as dct
from torch_dct import (
    dct_mixed,
    idct_mixed,
    dct_windows,
    pad_windows,
    MixedDCT,
)


# The task requires agreement with the individually-processed *double
# precision* result to within one part in a billion.
PREC_EPS = 1e-9


def _make_windows(lengths, energy_short=14.0):
    rng = np.random.default_rng(411)
    windows = [rng.standard_normal(n) for n in lengths]
    if energy_short is not None:
        w0 = windows[0]
        windows[0] = w0 * np.sqrt(energy_short / np.sum(w0 ** 2))
    return windows


LENGTH_SETS = [
    [3, 5, 16, 32],
    [2, 3, 5, 32, 111],
    [7, 16, 32, 64, 100, 111],
    [4, 8, 12, 16, 24, 48, 96],
]


@pytest.mark.parametrize("lengths", LENGTH_SETS)
@pytest.mark.parametrize("norm", [None, "ortho"])
def test_mixed_dct_matches_individual_double(lengths, norm):
    windows = _make_windows(lengths)
    batch, lengths_t = pad_windows(windows)
    batch = batch.double()

    X_mixed = dct_mixed(batch, lengths_t, norm=norm)

    assert X_mixed.shape == batch.shape
    worst = 0.0
    for i, (w, n) in enumerate(zip(windows, lengths)):
        ref = dct.dct(torch.tensor(w, dtype=torch.float64), norm=norm)
        got = X_mixed[i, :n]
        worst = max(worst, float((got - ref).abs().max()))
        # the padding tail of the output is exactly zero
        assert torch.count_nonzero(X_mixed[i, n:]) == 0
    assert worst < PREC_EPS, worst


@pytest.mark.parametrize("lengths", LENGTH_SETS)
@pytest.mark.parametrize("norm", [None, "ortho"])
def test_mixed_idct_matches_individual_double(lengths, norm):
    windows = _make_windows(lengths)
    batch, lengths_t = pad_windows(windows)

    X_mixed = dct_mixed(batch.double(), lengths_t, norm=norm)
    x_recon = idct_mixed(X_mixed, lengths_t, norm=norm)

    assert x_recon.shape == batch.shape
    worst = 0.0
    for i, (w, n) in enumerate(zip(windows, lengths)):
        # reference: per-window DCT then per-window IDCT in double precision
        ref_X = dct.dct(torch.tensor(w, dtype=torch.float64), norm=norm)
        ref_x = dct.idct(ref_X, norm=norm)
        got = x_recon[i, :n]
        worst = max(worst, float((got - ref_x).abs().max()))
        # and the round trip recovers the original samples
        worst = max(worst, float((got - torch.tensor(w, dtype=torch.float64)).abs().max()))
        assert torch.count_nonzero(x_recon[i, n:]) == 0
    assert worst < PREC_EPS, worst


def test_energy_equals_valid_speech_energy():
    # The exact motivating fixture: a length-3 window with time energy 14
    # (e.g. [-3, -1, 2]) mixed together with much longer windows.
    short = np.array([-3.0, -1.0, 2.0])
    assert abs(np.sum(short ** 2) - 14.0) < 1e-12
    others = [np.random.default_rng(0).standard_normal(n) for n in (16, 64)]
    windows = [short] + others
    batch, lengths_t = pad_windows(windows)

    X = dct_mixed(batch.double(), lengths_t, norm="ortho")
    energy_short = float(torch.sum(X[0, :3] ** 2))
    assert abs(energy_short - 14.0) < PREC_EPS, energy_short

    for i, (w, n) in enumerate(zip(windows, [3, 16, 64])):
        e_spec = float(torch.sum(X[i, :n] ** 2))
        e_time = float(np.sum(w ** 2))
        assert abs(e_spec - e_time) < PREC_EPS, (i, e_spec, e_time)


def test_naive_padded_dct_is_wrong_but_mixed_is_right():
    """Documents the original bug: padding to the max length and calling the
    plain batched DCT changes the short window's coefficients."""
    windows = _make_windows([3, 16, 64])
    batch, lengths_t = pad_windows(windows)
    n = 3

    naive = dct.dct(batch.double(), norm="ortho")  # fixed length L=64
    correct = dct_mixed(batch.double(), lengths_t, norm="ortho")
    ref_short = dct.dct(torch.tensor(windows[0], dtype=torch.float64), norm="ortho")

    # naive first-n coefficients do NOT match the true length-3 transform
    assert float((naive[0, :n] - ref_short).abs().max()) > 1e-3
    # mixed path does
    assert float((correct[0, :n] - ref_short).abs().max()) < PREC_EPS


@pytest.mark.parametrize("lengths", LENGTH_SETS)
def test_reorder_preserves_per_window_output(lengths):
    windows = _make_windows(lengths)
    batch, lengths_t = pad_windows(windows)
    batch = batch.double()

    X = dct_mixed(batch, lengths_t, norm="ortho")

    perm = torch.randperm(len(lengths), generator=torch.Generator().manual_seed(7))
    X_perm = dct_mixed(batch[perm], lengths_t[perm], norm="ortho")

    for new_i, old_i in enumerate(perm.tolist()):
        n = lengths[old_i]
        assert torch.allclose(X_perm[new_i, :n], X[old_i, :n], atol=PREC_EPS)


def test_regrouping_preserves_per_window_output():
    lengths = [3, 5, 16, 32, 64, 111, 7, 100]
    windows = _make_windows(lengths)
    batch, lengths_t = pad_windows(windows)
    batch = batch.double()

    X_full = dct_mixed(batch, lengths_t, norm="ortho")

    group_a = torch.tensor([0, 1, 6])
    group_b = torch.tensor([2, 3, 4, 5, 7])
    X_a = dct_mixed(batch[group_a], lengths_t[group_a], norm="ortho")
    X_b = dct_mixed(batch[group_b], lengths_t[group_b], norm="ortho")

    for j, old_i in enumerate(group_a.tolist()):
        n = lengths[old_i]
        assert torch.allclose(X_a[j, :n], X_full[old_i, :n], atol=PREC_EPS)
    for j, old_i in enumerate(group_b.tolist()):
        n = lengths[old_i]
        assert torch.allclose(X_b[j, :n], X_full[old_i, :n], atol=PREC_EPS)


def test_same_length_uses_original_interface_unchanged():
    x = torch.randn(6, 32, dtype=torch.float64)
    old_dct = dct.dct(x, norm="ortho")
    old_idct = dct.idct(old_dct, norm="ortho")

    # extended dct with explicit equal lengths is exactly the old path
    new_dct = dct.dct(x, norm="ortho", lengths=[32] * 6)
    assert torch.equal(new_dct, old_dct)
    new_dct_mixed = dct_mixed(x, torch.tensor([32] * 6), norm="ortho")
    assert torch.equal(new_dct_mixed, old_dct)

    new_idct = dct.idct(old_dct, norm="ortho", lengths=[32] * 6)
    assert torch.equal(new_idct, old_idct)

    # no lengths at all -> original behaviour, including multi-dim inputs
    x_nd = torch.randn(2, 3, 16, dtype=torch.float64)
    assert torch.equal(dct.dct(x_nd), dct_mixed(x_nd, [16, 16]))
    assert torch.equal(dct.dct(x_nd), dct.dct(x_nd))


def test_padding_does_not_affect_forward_or_gradients():
    lengths = [3, 8, 16, 32]
    windows = _make_windows(lengths)
    batch, lengths_t = pad_windows(windows)
    batch = batch.double()

    # Put arbitrary (non-zero) filler in the padding region: it must be
    # completely ignored by the mixed transform.
    padded_filler = batch.clone()
    for i, n in enumerate(lengths):
        padded_filler[i, n:] = torch.randn(padded_filler[i, n:].shape, dtype=torch.float64) * 100
    X_clean = dct_mixed(batch, lengths_t, norm="ortho")
    X_filler = dct_mixed(padded_filler, lengths_t, norm="ortho")
    assert torch.equal(X_clean, X_filler)

    # Gradient w.r.t. the padded input: padding columns get exactly zero grad
    xp = batch.clone().requires_grad_(True)
    X = dct_mixed(xp, lengths_t, norm="ortho")
    loss = sum(torch.sum(X[i, :n] ** 2) for i, n in enumerate(lengths))
    loss.backward()
    for i, n in enumerate(lengths):
        assert torch.count_nonzero(xp.grad[i, n:]) == 0
        # valid gradients match the per-window reference exactly
        ref = batch[i, :n].clone().requires_grad_(True)
        Xi = dct.dct(ref, norm="ortho")
        (Xi ** 2).sum().backward()
        assert torch.equal(xp.grad[i, :n], ref.grad)

    # IDCT side: gradients into coefficient padding are zero too
    Xcoef = X_clean.detach()
    Xin = Xcoef.clone().requires_grad_(True)
    xh = idct_mixed(Xin, lengths_t, norm="ortho")
    loss_i = sum(torch.sum(xh[i, :n] ** 2) for i, n in enumerate(lengths))
    loss_i.backward()
    for i, n in enumerate(lengths):
        assert torch.count_nonzero(Xin.grad[i, n:]) == 0


def test_autograd_gradcheck():
    lengths = torch.tensor([2, 5, 8])
    x = torch.randn(3, 8, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda t: dct_mixed(t, lengths, norm="ortho"), x, eps=1e-6, atol=1e-6
    )
    X = torch.randn(3, 8, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda t: idct_mixed(t, lengths, norm="ortho"), X, eps=1e-6, atol=1e-6
    )


def test_mask_and_module_and_list_api():
    lengths = [4,  9, 16]
    windows = _make_windows(lengths)
    batch, lengths_t = pad_windows(windows)
    batch = batch.double()

    mask = torch.zeros(batch.shape, dtype=torch.bool)
    for i, n in enumerate(lengths):
        mask[i, :n] = True

    X_len = dct_mixed(batch, lengths_t, norm="ortho")
    X_mask = dct_mixed(batch, mask=mask, norm="ortho")
    assert torch.allclose(X_len, X_mask, atol=1e-14)

    layer = MixedDCT(norm="ortho")
    X_layer = layer(batch, lengths_t)
    assert torch.allclose(X_layer, X_len, atol=1e-14)

    X_list, lw = dct_windows(windows, norm="ortho")
    assert torch.equal(lw, lengths_t)
    assert torch.allclose(X_list, X_len, atol=1e-14)

    # inverse module round trip
    x_back = MixedDCT(norm="ortho", inverse=True)(X_len, lengths_t)
    for i, (w, n) in enumerate(zip(windows, lengths)):
        assert torch.allclose(x_back[i, :n], torch.tensor(w, dtype=torch.float64), atol=1e-9)


def test_float32_runs_and_preserves_dtype():
    x = torch.randn(4, 16, dtype=torch.float32)
    lengths = torch.tensor([4, 8, 16, 6])
    X = dct_mixed(x, lengths)
    assert X.dtype == torch.float32
    assert X.shape == x.shape
    xf = x.clone().requires_grad_(True)
    Xg = dct_mixed(xf, lengths)
    Xg.sum().backward()
    assert xf.grad is not None
    assert xf.grad.dtype == torch.float32
    for i, n in enumerate([4, 8, 16, 6]):
        assert torch.count_nonzero(xf.grad[i, n:]) == 0


def test_alternative_keyword_names():
    x = torch.randn(3, 8, dtype=torch.float64)
    lengths = [2, 5, 8]
    expected = dct_mixed(x, lengths)
    for name in ("dct_varlen", "dct_variable_length", "dct_batch",
                 "dct_padded", "mixed_dct", "dct_with_lengths"):
        fn = getattr(dct, name)
        assert torch.allclose(fn(x, lengths), expected, atol=1e-14), name
    for name in ("idct_varlen", "idct_batch", "mixed_idct"):
        fn = getattr(dct, name)
        assert fn is not None


def test_length_validation():
    x = torch.randn(2, 8)
    with pytest.raises(ValueError):
        dct_mixed(x, [0, 4])
    with pytest.raises(ValueError):
        dct_mixed(x, [4, 9])
    with pytest.raises(ValueError):
        dct_mixed(x, [4])
    with pytest.raises(ValueError):
        dct_mixed(x, lengths=[4, 4], mask=torch.ones(2, 8, dtype=torch.bool))
