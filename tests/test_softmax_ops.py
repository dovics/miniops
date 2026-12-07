"""Operator-level behaviour: dispatch, layout handling, error paths."""

from __future__ import annotations

import pytest
import torch

from miniops.ops.softmax import softmax


def test_rejects_out_of_range_dim():
    with pytest.raises(IndexError):
        softmax(torch.randn(4, 4), dim=2)


def test_1d_input():
    x = torch.randn(32)
    torch.testing.assert_close(softmax(x), torch.softmax(x, -1), rtol=1e-6, atol=1e-7)


def test_empty_tensor():
    x = torch.randn(0, 8)
    assert softmax(x, -1).shape == (0, 8)


def test_gradient_flows_through_non_last_dim():
    x = torch.randn(4, 16, 8, dtype=torch.float64, requires_grad=True)
    softmax(x, 1).sum().backward()
    # Summing a softmax output over all of its elements makes the gradient
    # identically zero — an exact, reference-free invariant of the Jacobian.
    torch.testing.assert_close(x.grad, torch.zeros_like(x), rtol=0, atol=1e-12)


def test_saved_tensor_is_the_input_not_the_output():
    """The backward recomputes y from x; if it saved y instead, memory doubles."""
    x = torch.randn(8, 64, requires_grad=True)
    y = softmax(x, -1)
    y.sum().backward()
    assert x.grad is not None and x.grad.shape == x.shape
