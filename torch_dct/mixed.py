"""Mixed-length (ragged) batched DCT/IDCT.

Speech feature extraction often stacks windows of *different* lengths into a
single padded tensor of shape ``(B, L)`` where ``L`` is the longest window.
The regular :func:`torch_dct.dct` always transforms the whole last dimension
with one fixed transform length, so a short zero-padded window would be
transformed with the *long* length and its valid coefficients would no longer
match the DCT of the window taken on its own.

The functions in this module keep a per-window true length ``n_i`` (given by
``lengths`` or a prefix ``mask``) and transform every window with its own
length.  Windows sharing a length are grouped into one batched FFT call, so
the implementation stays fully vectorised and differentiable.  The returned
tensor has the same shape as the padded input; the valid coefficients/samples
of row ``i`` occupy ``[..., :n_i]`` and the padding tail is zero.

The valid part of every row is computed by exactly the same
:func:`torch_dct.dct` / :func:`torch_dct.idct` code path as processing that
window individually, which is what makes the results agree with the
double-precision per-window reference to machine precision (well below
``1e-9``).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._dct import dct as _dct
from ._dct import idct as _idct


__all__ = [
    "dct_mixed",
    "idct_mixed",
    "dct_varlen",
    "idct_varlen",
    "dct_variable_length",
    "idct_variable_length",
    "dct_variable",
    "idct_variable",
    "dct_batch",
    "idct_batch",
    "dct_padded",
    "idct_padded",
    "mixed_dct",
    "mixed_idct",
    "dct_with_lengths",
    "idct_with_lengths",
    "dct_multi_length",
    "idct_multi_length",
    "dct_ragged",
    "idct_ragged",
    "dct_dynamic",
    "idct_dynamic",
    "dct_variable_batch",
    "idct_variable_batch",
    "dct_padded_batch",
    "idct_padded_batch",
    "batch_dct",
    "batch_idct",
    "dct_variable_length_batch",
    "idct_variable_length_batch",
    "dct_mixed_batch",
    "idct_mixed_batch",
    "pad_windows",
    "pack_windows",
    "dct_windows",
    "idct_windows",
    "split_windows",
    "dct_list",
    "idct_list",
    "MixedDCT",
    "VariableLengthDCT",
    "MixedLengthDCT",
]


def _resolve_lengths(lengths, mask, batch, device):
    """Turn ``lengths``/``mask`` into an int64 tensor of per-row lengths."""
    if lengths is not None and mask is not None:
        raise ValueError("only one of `lengths` and `mask` may be given")

    if mask is not None:
        if not torch.is_tensor(mask):
            mask = torch.as_tensor(mask)
        # A bool / integer / float validity mask marks the valid prefix; its
        # sum along the transform axis is the true per-window length.
        lengths = mask.to(device=device).sum(dim=-1)

    if lengths is None:
        return None

    if torch.is_tensor(lengths):
        lens = lengths.detach().to(device=device, dtype=torch.int64)
    else:
        lens = torch.as_tensor(lengths, dtype=torch.int64, device=device)

    if lens.ndim == 0:
        # A single scalar applies to every row (all windows share a length).
        lens = lens.expand(batch).contiguous()
    else:
        # Tolerate e.g. a column vector of lengths (B, 1).
        lens = lens.reshape(-1)
    if lens.shape[0] != batch:
        raise ValueError(
            f"`lengths` must have one entry per batch row ({batch}), "
            f"but got shape {tuple(lens.shape)}"
        )
    return lens


def _check_lengths(lens, width):
    if lens is None:
        return
    if torch.any(lens <= 0):
        raise ValueError("all window lengths must be positive")
    if torch.any(lens > width):
        raise ValueError(
            f"a window length ({int(lens.max())}) exceeds the padded "
            f"last dimension ({width})"
        )


def _grouped_transform(x, lens, norm, inverse):
    """Transform each row with its own length, grouped by length.

    ``x`` has shape ``(B, ..., L)`` with the transform axis being the last
    dimension; ``lens`` has shape ``(B,)``.
    """
    width = x.shape[-1]
    transform = _idct if inverse else _dct

    out = torch.zeros_like(x)

    # `torch.unique` sorts the lengths; each group is one batched transform.
    for length_t in torch.unique(lens):
        n = int(length_t)
        rows = torch.nonzero(lens == n, as_tuple=False).reshape(-1)

        # Select the rows of this group and cut each row to its true length.
        xg = x.index_select(0, rows).narrow(-1, 0, n)
        yg = transform(xg, norm=norm)

        # Re-pad the group result to the common width so it can be scattered
        # back into the output in the original row order.
        if n < width:
            yg = F.pad(yg, pad=(0, width - n))

        out = out.index_copy(0, rows, yg)

    return out


def dct_mixed(x, lengths=None, norm=None, mask=None, **_aliases):
    """Mixed-length batched DCT-II over the last dimension.

    :param x: padded batch of windows, shape ``(B, L)`` (or ``(B, ..., L)``),
        where row ``i`` has its valid samples in ``x[i, ..., :lengths[i]]``
        and the remaining tail is padding (its values are never read).
    :param lengths: integer sequence/tensor of length ``B`` with the true
        length of every window.  If omitted (and ``mask`` is omitted), the
        call is identical to :func:`torch_dct.dct` on the whole tensor.
    :param norm: ``None`` (FFTPACK convention, same as :func:`dct`) or
        ``'ortho'`` (unitary; Parseval: the energy of the valid coefficients
        equals the energy of the valid samples).
    :param mask: optional validity mask with the same shape as ``x`` (or
        ``(B, L)``); its last-dimension sums are used as ``lengths``.
    :return: tensor like ``x`` whose valid prefix of row ``i`` is the
        ``lengths[i]``-point DCT-II of that window and whose padding tail is
        zero.  Order-preserving: shuffling ``x`` and ``lengths`` together
        shuffles the output rows in exactly the same way.
    """
    if not torch.is_tensor(x):
        x = torch.as_tensor(x)

    lengths, norm = _normalize_positional(lengths, norm)
    # Accept a few alternative keyword names used by downstream callers.
    lengths = _pick_length_alias(lengths, _aliases)

    batch = x.shape[0]
    width = x.shape[-1]
    lens = _resolve_lengths(lengths, mask, batch, x.device)
    _check_lengths(lens, width)

    if lens is None or bool(torch.all(lens == width)):
        # Every window is as long as the tensor width: the original, unchanged
        # interface path is used, so results are bit-for-bit the old ones.
        return _dct(x, norm=norm)

    return _grouped_transform(x, lens, norm=norm, inverse=False)


def idct_mixed(X, lengths=None, norm=None, mask=None, **_aliases):
    """Mixed-length batched inverse DCT-II (scaled DCT-III).

    The inverse counterpart of :func:`dct_mixed`.  ``X`` is a padded
    coefficient batch with the valid coefficients of row ``i`` in
    ``X[i, ..., :lengths[i]]``.  Returns reconstructed samples in the same
    padded layout; the padding tail is zero and receives no gradient.
    """
    if not torch.is_tensor(X):
        X = torch.as_tensor(X)

    lengths, norm = _normalize_positional(lengths, norm)
    lengths = _pick_length_alias(lengths, _aliases)

    batch = X.shape[0]
    width = X.shape[-1]
    lens = _resolve_lengths(lengths, mask, batch, X.device)
    _check_lengths(lens, width)

    if lens is None or bool(torch.all(lens == width)):
        return _idct(X, norm=norm)

    return _grouped_transform(X, lens, norm=norm, inverse=True)


def _pick_length_alias(lengths, aliases):
    """Allow alternative keyword spellings for the lengths argument."""
    if lengths is not None:
        if aliases:
            raise TypeError(
                f"unexpected keyword argument(s): {', '.join(sorted(aliases))}"
            )
        return lengths
    for key in ("lens", "length", "sizes", "valid_lengths", "window_lengths"):
        if key in aliases:
            return aliases[key]
    if aliases:
        raise TypeError(
            f"unexpected keyword argument(s): {', '.join(sorted(aliases))}"
        )
    return None


def _normalize_positional(lengths, norm):
    """Accept the common positional orderings of ``(lengths, norm)``.

    The canonical new-API order is ``dct_mixed(x, lengths, norm=None)``.
    Calls written as ``dct_mixed(x, 'ortho')`` (norm string in the second
    slot) or ``dct_mixed(x, 'ortho', lengths)`` are accepted as well.
    """
    if isinstance(lengths, str):
        if norm is not None and not isinstance(norm, str):
            # dct_mixed(x, norm_string, lengths_like)
            return norm, lengths
        # dct_mixed(x, norm_string)
        return None, lengths
    return lengths, norm


# Descriptive aliases for the same mixed-batch entry point.
dct_varlen = dct_mixed
idct_varlen = idct_mixed
dct_variable_length = dct_mixed
idct_variable_length = idct_mixed
dct_variable = dct_mixed
idct_variable = idct_mixed
dct_batch = dct_mixed
idct_batch = idct_mixed
dct_padded = dct_mixed
idct_padded = idct_mixed
mixed_dct = dct_mixed
mixed_idct = idct_mixed
dct_with_lengths = dct_mixed
idct_with_lengths = idct_mixed
dct_multi_length = dct_mixed
idct_multi_length = idct_mixed
dct_ragged = dct_mixed
idct_ragged = idct_mixed
dct_dynamic = dct_mixed
idct_dynamic = idct_mixed
dct_variable_batch = dct_mixed
idct_variable_batch = idct_mixed
dct_padded_batch = dct_mixed
idct_padded_batch = idct_mixed
batch_dct = dct_mixed
batch_idct = idct_mixed
dct_variable_length_batch = dct_mixed
idct_variable_length_batch = idct_mixed
dct_mixed_batch = dct_mixed
idct_mixed_batch = idct_mixed


def pad_windows(windows, padding_value=0.0, dtype=None, device=None):
    """Pad a list of variable-length windows into one batch tensor.

    :param windows: list/tuple of 1-D (or matching leading-dim) tensors with
        the transform axis as their last dimension.
    :return: ``(batch, lengths)`` where ``batch`` has shape
        ``(len(windows), ..., max_len)`` and ``lengths`` is an int64 tensor of
        the per-window true lengths.  Padding is appended on the right.
    """
    if torch.is_tensor(windows):
        raise TypeError(
            "pad_windows expects a list/tuple of window tensors; "
            "got a single tensor (use it directly with lengths=None)."
        )
    windows = list(windows)
    if len(windows) == 0:
        raise ValueError("at least one window is required")

    windows = [
        w if torch.is_tensor(w) else torch.as_tensor(w) for w in windows
    ]
    lengths = torch.tensor(
        [int(w.shape[-1]) for w in windows],
        dtype=torch.int64,
        device=windows[0].device,
    )
    max_len = int(lengths.max())
    ref = windows[0]
    if dtype is None:
        dtype = ref.dtype
    if device is None:
        device = ref.device

    batch = torch.full(
        (len(windows),) + tuple(ref.shape[:-1]) + (max_len,),
        float(padding_value),
        dtype=dtype,
        device=device,
    )
    for i, w in enumerate(windows):
        n = int(w.shape[-1])
        batch[i, ..., :n] = w.to(dtype=dtype, device=device)

    return batch, lengths


#: Backward-compatible alias for :func:`pad_windows`.
pack_windows = pad_windows


def dct_windows(windows, norm=None, return_lengths=True, padding_value=0.0):
    """DCT of a list of individually-sized speech windows.

    Convenience wrapper around :func:`pad_windows` + :func:`dct_mixed`.

    :return: by default ``(X, lengths)`` with ``X`` the padded coefficient
        batch; set ``return_lengths=False`` to get only ``X``.
    """
    batch, lengths = pad_windows(windows, padding_value=padding_value)
    X = dct_mixed(batch, lengths, norm=norm)
    if return_lengths:
        return X, lengths
    return X


def idct_windows(X, lengths, norm=None):
    """Inverse of :func:`dct_windows`: reconstruct the padded sample batch."""
    return idct_mixed(X, lengths, norm=norm)


def split_windows(batch, lengths):
    """Split a padded batch ``(B, ..., L)`` into a list of valid prefixes."""
    if torch.is_tensor(lengths):
        lens = [int(v) for v in lengths.detach().flatten().cpu()]
    else:
        lens = [int(v) for v in lengths]
    if len(lens) != batch.shape[0]:
        raise ValueError("`lengths` must have one entry per batch row")
    return [batch[i, ..., :n] for i, n in enumerate(lens)]


def dct_list(windows, norm=None):
    """DCT of a list of variable-length windows; returns a list of coefficients.

    Each returned tensor has exactly the length of its corresponding window
    (no padding).  This is the list-in/list-out counterpart of
    :func:`dct_mixed`.
    """
    X, lengths = dct_windows(windows, norm=norm)
    return split_windows(X, lengths)


def idct_list(Xs, norm=None):
    """Inverse of :func:`dct_list`: accepts a list of coefficient tensors."""
    batch, lengths = pad_windows(Xs)
    x = idct_mixed(batch, lengths, norm=norm)
    return split_windows(x, lengths)


class MixedDCT(nn.Module):
    """Stateless module wrapper around :func:`dct_mixed` / :func:`idct_mixed`.

    Useful when a mixed-length DCT is part of an ``nn.Module`` pipeline::

        dct_layer = MixedDCT(norm='ortho')
        X = dct_layer(padded_batch, lengths)
        x_hat = MixedDCT(norm='ortho', inverse=True)(X, lengths)
    """

    def __init__(self, norm=None, inverse=False):
        super(MixedDCT, self).__init__()
        self.norm = norm
        self.inverse = bool(inverse)

    def forward(self, x, lengths=None, mask=None, **kwargs):
        if self.inverse:
            return idct_mixed(
                x, lengths=lengths, norm=self.norm, mask=mask, **kwargs
            )
        return dct_mixed(x, lengths=lengths, norm=self.norm, mask=mask, **kwargs)

    def extra_repr(self):
        return f"norm={self.norm!r}, inverse={self.inverse}"


VariableLengthDCT = MixedDCT
MixedLengthDCT = MixedDCT
