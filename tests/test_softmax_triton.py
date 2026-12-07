"""Triton softmax: the full correctness matrix from ``specs.softmax.spec()``."""

from __future__ import annotations

import os

import torch

# On a GPU box the tests drive the real Triton kernel; on CI the same cases run
# through Triton's CPU interpreter, which only emulates fp32.
os.environ.setdefault("TRITON_INTERPRET", "0" if torch.cuda.is_available() else "1")

from miniops.specs.softmax import spec  # noqa: E402
from tests.op_driver import bind  # noqa: E402

globals().update(bind(spec("triton")))
