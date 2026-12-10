# DCT (Discrete Cosine Transform) for pytorch

[![Build Status](https://travis-ci.com/zh217/torch-dct.svg?branch=master)](https://travis-ci.com/zh217/torch-dct)
[![codecov](https://codecov.io/gh/zh217/torch-dct/branch/master/graph/badge.svg)](https://codecov.io/gh/zh217/torch-dct)
[![PyPI version](https://img.shields.io/pypi/v/torch-dct.svg)](https://pypi.python.org/pypi/torch-dct/)
[![PyPI version](https://img.shields.io/pypi/pyversions/torch-dct.svg)](https://pypi.python.org/pypi/torch-dct/)
[![PyPI status](https://img.shields.io/pypi/status/torch-dct.svg)](https://pypi.python.org/pypi/torch-dct/)
[![GitHub license](https://img.shields.io/github/license/zh217/torch-dct.svg)](https://github.com/zh217/torch-dct/blob/master/LICENSE)


This library implements DCT in terms of the built-in FFT operations in pytorch so that
back propagation works through it, on both CPU and GPU. For more information on
DCT and the algorithms used here, see 
[Wikipedia](https://en.wikipedia.org/wiki/Discrete_cosine_transform) and the paper by
[J. Makhoul](https://ieeexplore.ieee.org/document/1163351/). This
[StackExchange article](https://dsp.stackexchange.com/questions/2807/fast-cosine-transform-via-fft)
might also be helpful.

The following are currently implemented:

* 1-D DCT-I and its inverse (which is a scaled DCT-I)
* 1-D DCT-II and its inverse (which is a scaled DCT-III)
* 2-D DCT-II and its inverse (which is a scaled DCT-III)
* 3-D DCT-II and its inverse (which is a scaled DCT-III)

## Install

```
pip install torch-dct
```

Requires `torch>=0.4.1` (lower versions are probably OK but I haven't tested them).

You can run test by getting the source and run `pytest`. To run the test you also
need `scipy` installed.

## Usage

```python
import torch
import torch_dct as dct

x = torch.randn(200)
X = dct.dct(x)   # DCT-II done through the last dimension
y = dct.idct(X)  # scaled DCT-III done through the last dimension
assert (torch.abs(x - y)).sum() < 1e-10  # x == y within numerical tolerance
```

`dct.dct1` and `dct.idct1` are for DCT-I and its inverse. The usage is the same.

Just replace `dct` and `idct` by `dct_2d`, `dct_3d`, `idct_2d`, `idct_3d`, etc
to get the multidimensional versions.

## Mixed-length (ragged) batches

Speech feature extraction often stacks windows of *different* lengths into one
zero-padded batch `(B, L)` with `L` the longest window. Calling `dct` on such
a batch transforms every row with the same length `L`, so the coefficients of
the short windows no longer match their individually computed DCT (and the
spectral energy is wrong).

Use `dct_mixed` / `idct_mixed` with the per-window true lengths. Every window
is transformed with its own length (windows of equal length are grouped into
one batched FFT), and the valid prefix of each output row matches the
double-precision result of processing that window separately to within `1e-9`:

```python
import torch
import torch_dct as dct

windows = [torch.randn(3, dtype=torch.float64),   # short window, energy 14-ish
           torch.randn(32, dtype=torch.float64),
           torch.randn(64, dtype=torch.float64)]

batch, lengths = dct.pad_windows(windows)          # (3, 64) padded batch, lengths=[3, 32, 64]

X = dct.dct_mixed(batch, lengths, norm='ortho')   # valid coeffs in X[i, :lengths[i]]
x_hat = dct.idct_mixed(X, lengths, norm='ortho')  # reconstructed padded samples

# Parseval: the energy of the valid ortho coefficients equals the energy
# of the valid samples for every window.
for i, w in enumerate(windows):
    assert torch.allclose(X[i, :lengths[i]].pow(2).sum(), w.pow(2).sum(), atol=1e-9)
```

The same entry point is available as `dct.dct(x, lengths=lengths)` /
`dct.idct(X, lengths=lengths)`, and under the aliases `dct_varlen`,
`dct_variable_length`, `dct_batch`, `dct_ragged`, `dct_padded`, ...
A boolean validity `mask` can be passed instead of `lengths`, and
`dct_windows` / `dct_list` accept a plain list of windows.

Properties guaranteed by the implementation:

* the padding tail is never read: arbitrary filler there changes nothing, and
  its gradient is exactly zero;
* shuffling rows together with `lengths`, or splitting/regrouping the batch by
  length, leaves each window's output unchanged;
* when all windows have the same length (or `lengths` is omitted), the original
  `dct` / `idct` code path is used unchanged, so existing results are
  bit-for-bit identical.

A stateless `dct.MixedDCT(norm='ortho')` module (alias
`dct.VariableLengthDCT`) wraps the functional API for use in `nn.Module`
pipelines.

