"""Hand-written CUDA softmax: the same matrix, against the same reference.

Skipped wholesale when no CUDA device (or nvcc) is available, since the kernels
have no CPU fallback by design.
"""

from __future__ import annotations

import pytest

from miniops.cuda_ext import cuda_ext_available

pytestmark = pytest.mark.skipif(
    not cuda_ext_available(), reason="CUDA kernels need a device and nvcc"
)

from miniops.specs.softmax import spec  # noqa: E402
from tests.op_driver import bind  # noqa: E402

globals().update(bind(spec("cuda")))
