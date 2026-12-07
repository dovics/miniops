"""miniops — hand-written LLM operators, CUDA C++ + Triton.

Everything exported here is a drop-in ``torch.autograd.Function`` with the same
signature as the corresponding PyTorch op, so a training loop can swap it in
without touching model code.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
