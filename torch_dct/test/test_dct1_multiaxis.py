import numpy as np
import scipy.fftpack as fftpack
import torch

import torch_dct as dct

np.random.seed(2024)

EPS = 1e-10


def _apply_per_sample(x, dims, fn):
    """Reference: run the single-axis (last-axis only) transform one batch
    sample and one axis at a time, moving each target axis to the last
    position. This uses only the original last-axis calling convention."""
    dims = tuple(sorted(d % x.dim() for d in dims))
    signal = [ax for ax in range(x.dim()) if ax in dims]
    non_dims = [ax for ax in range(x.dim()) if ax not in dims]
    out = x.clone()
    for idx in np.ndindex(*(x.shape[ax] for ax in non_dims)):
        sel = tuple(slice(None) if ax in dims else idx[non_dims.index(ax)]
                    for ax in range(x.dim()))
        sample = out[sel]
        for local_d in sorted(range(len(signal)), reverse=True):
            sample = fn(sample.transpose(local_d, -1)).transpose(local_d, -1)
        out[sel] = sample
    return out


def _dct1_per_sample(x, dims):
    return _apply_per_sample(x, dims, dct.dct1)


def _idct1_per_sample(x, dims):
    return _apply_per_sample(x, dims, dct.idct1)


def test_backward_compatible_last_axis():
    # Original calling convention: transform over the last axis only.
    for N in [2, 5, 32, 111]:
        x = torch.randn(3, N, dtype=torch.float64)
        ref = fftpack.dct(x.numpy(), type=1)
        assert np.abs(ref - dct.dct1(x).numpy()).max() < EPS
        assert np.abs(ref - dct.dct1(x, dim=-1).numpy()).max() < EPS
        assert np.abs(ref - dct.dct1(x, axis=-1).numpy()).max() < EPS

    y = dct.idct1(dct.dct1(x))
    assert torch.abs(x - y).max() < EPS


def test_single_arbitrary_axis():
    x = torch.randn(4, 7, 5, dtype=torch.float64)
    for ax in [0, 1, 2, -1, -2]:
        ref = fftpack.dct(x.numpy(), axis=ax, type=1)
        act = dct.dct1(x, dim=ax).numpy()
        assert np.abs(ref - act).max() < EPS, ax
        # batch dimensions keep their meaning: shape is unchanged
        assert act.shape == x.shape


def test_multiple_non_adjacent_axes():
    # The motivating case: two signal axes that are not adjacent, with a
    # batch dimension sitting between them.
    x = torch.randn(3, 6, 4, 5, dtype=torch.float64)
    dims = (1, 3)
    ref = fftpack.dct(x.numpy(), axis=1, type=1)
    ref = fftpack.dct(ref, axis=3, type=1)
    act = dct.dct1(x, dim=dims)
    assert act.shape == x.shape
    assert np.abs(ref - act.numpy()).max() < EPS

    # list and numpy integer arrays must be accepted too
    assert np.abs(ref - dct.dct1(x, dim=list(dims)).numpy()).max() < EPS
    assert np.abs(ref - dct.dct1(x, dim=np.array(dims)).numpy()).max() < EPS
    assert np.abs(ref - dct.dct1(x, axis=dims).numpy()).max() < EPS


def test_multiple_axes_matches_per_sample_double():
    torch.manual_seed(0)
    for shape, dims in [
        ((2, 5, 3, 7, 4), (1, 3)),       # non-adjacent signal axes
        ((3, 4, 4), (0, 2)),             # non-adjacent, outermost involved
        ((2, 3, 2, 6), (0, 1, 3)),       # three axes, non-adjacent
        ((3, 5, 7), (-2, -1)),           # negative indices, adjacent
        ((4, 4, 4, 4), (3, 1, 0)),       # unordered
    ]:
        x = torch.randn(*shape, dtype=torch.float64)
        ref = _dct1_per_sample(x, dims)
        act = dct.dct1(x, dim=dims)
        assert torch.abs(ref - act).max() < 1e-9, (shape, dims)

        X = dct.dct1(x, dim=dims)
        ref_inv = _idct1_per_sample(X, dims)
        act_inv = dct.idct1(X, dim=dims)
        assert torch.abs(ref_inv - act_inv).max() < 1e-9, (shape, dims)
        assert torch.abs(x - act_inv).max() < EPS


def test_roundtrip_multi_axis():
    x = torch.randn(2, 9, 3, 8, dtype=torch.float64)
    for dims in [(1,), (1, 3), (0, 2), (-3, -1), (0, 1, 2, 3)]:
        y = dct.idct1(dct.dct1(x, dim=dims), dim=dims)
        assert y.shape == x.shape
        assert torch.abs(x - y).max() < EPS, dims


def test_input_not_modified():
    x = torch.randn(3, 6, 4, 5, dtype=torch.float64)
    snapshot = x.clone()
    _ = dct.dct1(x, dim=(1, 3))
    assert torch.equal(x, snapshot)

    # non-contiguous inputs (the layout that used to break the transpose
    # approach) must also be left untouched
    xt = x.transpose(1, 2)
    assert not xt.is_contiguous()
    snapshot_t = xt.clone()
    _ = dct.dct1(xt, dim=(0, 3))
    assert torch.equal(xt, snapshot_t)
    _ = dct.idct1(xt, dim=(0, 3))
    assert torch.equal(xt, snapshot_t)


def test_non_contiguous_layouts():
    x = torch.randn(3, 6, 4, 5, dtype=torch.float64)
    variants = {
        'transposed': x.transpose(1, 2),
        'permuted': x.permute(3, 1, 0, 2),
        'sliced': x[:, ::2, :, 1:],
        'expanded': x[:1].expand(4, -1, -1, -1),
    }
    for name, xt in variants.items():
        assert xt.is_contiguous() is False or name == 'transposed'
        dims = (0, xt.dim() - 1)
        ref = fftpack.dct(xt.numpy(), axis=0, type=1)
        ref = fftpack.dct(ref, axis=xt.dim() - 1, type=1)
        act = dct.dct1(xt, dim=dims)
        assert act.shape == xt.shape
        assert np.abs(ref - act.numpy()).max() < EPS, name
        back = dct.idct1(act, dim=dims)
        assert torch.abs(xt - back).max() < EPS, name


def test_backprop_all_layouts():
    x_base = torch.randn(3, 5, 4, 6, dtype=torch.float64)
    dims = (1, 3)
    layouts = {
        'contiguous': x_base,
        'transposed': x_base.transpose(1, 2),
        'permuted': x_base.permute(2, 0, 3, 1),
        'sliced': x_base[:, 1:, ::2, :],
    }
    for name, view in layouts.items():
        xv = view.clone().detach().requires_grad_(True)
        # gradient against the per-sample (loop) implementation, which is
        # mathematically identical but exercises no batching tricks
        xref = xv.detach().clone().requires_grad_(True)

        loss = dct.dct1(xv, dim=dims).sum()
        loss_ref = _dct1_per_sample(xref, dims).sum()
        loss.backward()
        loss_ref.backward()
        assert xv.grad is not None and xref.grad is not None
        assert torch.abs(xv.grad - xref.grad).max() < 1e-9, name

        # inverse transform must propagate gradients as well
        xv2 = view.clone().detach().requires_grad_(True)
        dct.idct1(dct.dct1(xv2, dim=dims), dim=dims).sum().backward()
        assert torch.isfinite(xv2.grad).all()
        assert xv2.grad.shape == xv2.shape


def test_backprop_numerically_against_per_sample():
    torch.manual_seed(1)
    x = torch.randn(2, 4, 3, 5, dtype=torch.float64, requires_grad=True)
    xref = x.detach().clone().requires_grad_(True)
    dims = (0, 2)

    w = torch.randn(2, 4, 3, 5, dtype=torch.float64)
    (dct.dct1(x, dim=dims) * w).sum().backward()
    (_dct1_per_sample(xref, dims) * w).sum().backward()
    assert torch.abs(x.grad - xref.grad).max() < 1e-9


def test_batch_dimensions_preserved():
    # batch axes must keep their values/order: check a batch element in
    # isolation against the batched call
    x = torch.randn(4, 6, 3, 7, dtype=torch.float64)
    dims = (1, 3)
    full = dct.dct1(x, dim=dims)
    single = dct.dct1(x[2], dim=(0, 2))
    assert torch.abs(full[2] - single).max() < EPS


def test_invalid_arguments():
    x = torch.randn(2, 3, 4, dtype=torch.float64)
    for bad in [(0, 0), (-3, 0), (1, -2)]:  # duplicated after normalization
        try:
            dct.dct1(x, dim=bad)
        except ValueError:
            pass
        else:
            raise AssertionError('expected ValueError for dim={}'.format(bad))

    for bad in [3, -4, (0, 3), (1, -5)]:  # out of range
        try:
            dct.dct1(x, dim=bad)
        except ValueError:
            pass
        else:
            raise AssertionError('expected ValueError for dim={}'.format(bad))

    try:
        dct.dct1(x, dim=1, axis=1)
    except ValueError:
        pass
    else:
        raise AssertionError('expected ValueError when both dim and axis given')

    try:
        dct.dct1(x, dim=())
    except ValueError:
        pass
    else:
        raise AssertionError('expected ValueError for empty dim')
