"""Session-level pytest setup for the harness.

Two jobs:

1. Pick the execution mode before anything imports Triton (the interpreter flag
   is read once at import time).
2. Release GPU memory between tests.

The second matters more than it sounds.  A correctness case builds a dozen
large tensors (input, two outputs, two input clones, two gradients, fp64
comparison buffers).  Autograd frees them at the end of the test, but the CUDA
caching allocator keeps the blocks, so by the time the suite reaches the big
shapes a shared 8 GB card is full of cached blocks from earlier cases and the
run dies with an OOM that looks like a kernel bug.  It passes in isolation and
fails in the full run, which is the signature to watch for.
"""

from __future__ import annotations

import gc
import os

import pytest
import torch

import miniops.harness.runtime as runtime


def pytest_configure(config):  # noqa: ARG001 - pytest hook signature
    if not runtime.cuda_available():
        os.environ.setdefault("TRITON_INTERPRET", "1")


@pytest.fixture(autouse=True)
def _release_gpu_memory():
    """Return freed blocks to the driver after every test."""
    yield
    if not runtime.cuda_available():
        return
    gc.collect()
    torch.cuda.empty_cache()
