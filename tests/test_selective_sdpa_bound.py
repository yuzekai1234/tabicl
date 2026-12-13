"""A800: python -m pytest tests/test_selective_sdpa_bound.py."""

from pathlib import Path
import sys

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from study_selective_bound import _bounded
from tabicl._model import attention
from tabicl._sdpa_batch import _sdpa_chunks, bounded_sdpa


# ---- The scope is batch-only, including last partial tiles
@pytest.mark.parametrize("mask_size", [0, 1, 11])
@pytest.mark.parametrize("boolean", [True, False])
@pytest.mark.parametrize("shared", [False, True])
def test_mask_and_gradient(mask_size, boolean, shared):
    gen = torch.Generator().manual_seed(301)
    q = torch.randn(11, 2, 5, 8, generator=gen, requires_grad=True)
    k, v = [torch.randn(1 if shared else 11, 2, 7, 8, generator=gen, requires_grad=True) for _ in range(2)]
    mask = torch.randn(mask_size, 1, 5, 7, generator=gen) if mask_size else None
    if boolean and mask is not None:
        mask = mask > -.7
    expected = F.scaled_dot_product_attention(q, k, v, mask)
    got = _sdpa_chunks(q, k, v, mask, 0., 4)
    torch.testing.assert_close(got, expected)
    for a, b in zip(torch.autograd.grad(expected.sum(), (q, k, v)), torch.autograd.grad(got.sum(), (q, k, v))):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


def test_worker_isolation():
    base = attention.F
    with _bounded():
        assert attention.F.scaled_dot_product_attention is bounded_sdpa
        assert F is base
    assert attention.F is base
    q = torch.randn(11, 2, 5, 8)
    with pytest.raises(ValueError):
        _sdpa_chunks(q, q, q[:3], None, 0., 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA flash-attention backend")
@pytest.mark.parametrize("n", [65535, 65536, 74900, 128523])
def test_real_cuda_batch(n):
    q = torch.randn(n, 2, 7, 16, dtype=torch.float16, device="cuda")
    with attention.flash_attn3_toggle(False):
        out = attention.sdpa_with_flattened_batch(q, q, q)
    ref = torch.cat([F.scaled_dot_product_attention(x, x, x) for x in q.split(16000)])
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


@pytest.mark.parametrize("size", [(5, 7), (1, 5, 7), (2, 5, 7)])
def test_broadcast_mask_across_outer_chunks(size):
    q = torch.randn(11, 2, 5, 8)
    k, v = torch.randn(2, 11, 2, 7, 8)
    bias = torch.randn(*size)
    torch.testing.assert_close(_sdpa_chunks(q, k, v, bias, 0., 4), F.scaled_dot_product_attention(q, k, v, bias))


def test_small_batch_uses_original_sdpa(monkeypatch):
    q = torch.randn(4, 3, 2, 5, 8)
    k, v = torch.randn(2, 4, 3, 2, 7, 8)
    mask = torch.randn(4, 3, 1, 5, 7)
    expected = F.scaled_dot_product_attention(q, k, v, mask)
    calls = []
    original = F.scaled_dot_product_attention

    def observed(*args, **kwargs):
        calls.append(args[0].shape)
        return original(*args, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", observed)
    output = attention.sdpa_with_flattened_batch(q, k, v, mask)
    assert calls == [(12, 2, 5, 8)]
    torch.testing.assert_close(expected, output)
