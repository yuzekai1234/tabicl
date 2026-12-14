"""Native class-coordinate contrast invariants."""

from types import SimpleNamespace

import pytest
import torch

from tabicl._model._anchor_contrast import label_contrast, write_contrast
from tabicl._model.layers import OneHotAndLinear


# ---- No query mixing or label-map bias
def test_contrast_equivariance_and_query_isolation() -> None:
    encoder = OneHotAndLinear(10, 24)
    model = SimpleNamespace(max_classes=10, y_encoder=encoder)
    logits = torch.randn(24, 4)
    messages = label_contrast(model, logits, 11)
    labels = encoder(torch.arange(4).float())
    p = logits.softmax(1)
    torch.testing.assert_close(messages, (p - p[:11].mean(0)) @ labels)
    torch.testing.assert_close(messages[:11].mean(0), torch.zeros(24))
    torch.testing.assert_close(messages[:12], label_contrast(model, logits[:12], 11))
    with pytest.raises(ValueError):
        label_contrast(model, logits, 24)


def test_contrast_zero_gain_and_no_mutation() -> None:
    x, y, msg = torch.randn(5, 10), torch.randn(2, 10), torch.randn(7, 10)
    before = x.clone()
    support, test = write_contrast(x, y, msg, 0., 0.)
    assert support is x and test is y
    support, test = write_contrast(x, y, msg, .2, -.3)
    torch.testing.assert_close(x, before)
    torch.testing.assert_close(support, before + .2 * msg[:5])
    torch.testing.assert_close(test, y - .3 * msg[5:])
    with pytest.raises(ValueError):
        write_contrast(x, y, msg[:-1], .1, 0.)
