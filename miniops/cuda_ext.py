"""JIT build of the CUDA kernels through ``torch.utils.cpp_extension``.

``load()`` keeps the loop tight: a change to ``csrc/*.cu`` is one ``python -c``
away from being tested.  A proper ``setup.py`` with ``BuildExtension`` becomes
worth it once the number of translation units makes a full JIT rebuild annoying.

The build is cached by torch under ``~/.cache/torch_extensions``, keyed on the
source and flags, so the second import is instant.
"""

from __future__ import annotations

import os
import pathlib
import subprocess

import torch

__all__ = ["cuda_ext_available", "load_cuda_ext"]

_CSRC = pathlib.Path(__file__).resolve().parents[1] / "csrc"

# The extension is optional: without a GPU or nvcc everything else still works,
# so a failed build must never break `import miniops`.
_LOADED = None
_BUILD_ERROR: str | None = None


def _nvcc_usable() -> bool:
    from torch.utils.cpp_extension import CUDA_HOME

    if CUDA_HOME is None:
        return False
    nvcc = os.path.join(CUDA_HOME, "bin", "nvcc")
    if not os.path.exists(nvcc):
        return False
    try:
        subprocess.run([nvcc, "--version"], capture_output=True, check=True, timeout=30)
    except (subprocess.SubprocessError, OSError):
        return False
    return True


def cuda_ext_available() -> bool:
    return torch.cuda.is_available() and _nvcc_usable()


def load_cuda_ext():
    """Build (once per process) and return the ``miniops_cuda`` module.

    Raises ``RuntimeError`` with the build log when compilation fails, which is
    more useful than a bare import error.
    """
    global _LOADED, _BUILD_ERROR

    if _LOADED is not None:
        return _LOADED
    if _BUILD_ERROR is not None:
        raise RuntimeError(_BUILD_ERROR)

    if not cuda_ext_available():
        _BUILD_ERROR = (
            "CUDA extension unavailable: needs a CUDA device, nvcc, and a "
            "torch build with matching CUDA support"
        )
        raise RuntimeError(_BUILD_ERROR)

    from torch.utils.cpp_extension import load

    try:
        _LOADED = load(
            name="miniops_cuda",
            # module.cu holds the single PYBIND11_MODULE block; the rest only bind.
            sources=[
                str(_CSRC / "module.cu"),
                str(_CSRC / "softmax.cu"),
                str(_CSRC / "rmsnorm.cu"),
            ],
            extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
            verbose=os.environ.get("MINIOPS_VERBOSE_BUILD", "0") == "1",
        )
    except Exception as exc:  # noqa: BLE001 - surface the compiler log verbatim
        _BUILD_ERROR = f"CUDA extension build failed:\n{exc}"
        raise RuntimeError(_BUILD_ERROR) from exc
    return _LOADED
