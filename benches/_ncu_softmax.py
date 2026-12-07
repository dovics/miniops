"""Minimal driver for ``tools/ncu_profile.sh``: run one kernel, once.

Profiling wants a short, predictable process — not the benchmark harness with
its warmup loops and timer noise.  One launch of the shape that matters, then
exit.
"""

from __future__ import annotations

import sys

import torch

from miniops.cuda_ext import load_cuda_ext

SHAPE = (4096, 4096)
DTYPE = torch.float32


def main() -> int:
    if not torch.cuda.is_available():
        print("needs CUDA", file=sys.stderr)
        return 1
    ext = load_cuda_ext()
    x = torch.randn(*SHAPE, device="cuda", dtype=DTYPE)
    y = ext.softmax_forward(x)
    dy = torch.randn_like(x)
    dx = ext.softmax_backward(dy, x)
    torch.cuda.synchronize()
    # Touch the outputs so nothing is optimised away and the copy is measurable.
    print(float(y[0, 0]), float(dx[0, 0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
