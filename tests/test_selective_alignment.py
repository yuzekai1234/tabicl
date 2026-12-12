"""Per-table linear alignment must preserve query independence and gradients."""

import pytest
import torch

from tabicl._model._alignment import align_values
from tabicl._model._reader import ResidualReader
from tabicl._model.learning import ICLearning


def test_alignment_exact_affine_recovery_and_single_example():
    torch.manual_seed(37)
    x = torch.randn(3, 2, 128, 8)
    w = torch.randn(3, 2, 8, 5)
    y = x @ w + torch.randn(3, 2, 1, 5)
    fitted = align_values(x, y, regularization=1e-6)
    torch.testing.assert_close(fitted, w, atol=1e-5, rtol=1e-5)
    # The difference of two normalized sums cancels a constant offset.
    a = torch.randn(3, 2, 4, 128).softmax(-1)
    b = torch.randn(3, 2, 4, 128).softmax(-1)
    torch.testing.assert_close(((a - b) @ x) @ fitted, (a - b) @ y, atol=1e-5, rtol=1e-5)
    assert not align_values(x[:, :, :1], y[:, :, :1]).any()


@pytest.mark.parametrize("scope", ["both", "query"])
def test_alignment_cache_and_support_permutation(scope):
    torch.manual_seed(941)
    p = ICLearning(max_classes=5, out_dim=5, d_model=16, num_blocks=2, nhead=2,
                    dim_feedforward=32, zero_init=False).eval()
    reader = ResidualReader(16, (0, 1), 2, 8, scope=scope, alignment=True).eval()
    for layer in [*reader.route.values(), *reader.output.values(), *reader.aligned_output.values()]:
        torch.nn.init.normal_(layer.weight, std=0.07)
    keys, q, y = torch.randn(2, 31, 16), torch.randn(2, 9, 16), torch.randint(5, (2, 31))
    support = p.prepare_repr_cache(keys.clone(), y.float()).detach()
    ids = torch.rand(2, 31).argsort(1)[:, :13]
    out = reader(p, support, keys, q, ids)
    shuffled = reader(p, support, keys, q, ids.flip(1))
    torch.testing.assert_close(out, shuffled, atol=2e-5, rtol=2e-5)
    assert not torch.allclose(out, reader(p, support, keys, q, ids, use_alignment=False))
    cache = reader.prefill(p, support, keys, ids)
    assert len(cache.memory.alignment) == 2
    assert all(m.shape == (2, 2, 8, 8) for m in cache.memory.alignment.values())
    expected = reader.read_cache(p, q[:, :1], cache)
    torch.testing.assert_close(out[:, :1], expected, atol=2e-5, rtol=2e-5)
    out.sum().backward()
    for param in reader.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()
    assert reader.deep_value["0"].weight.grad.abs().sum() > 0
