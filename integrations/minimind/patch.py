"""Monkey-patch MiniMind's operators from the outside, reversibly.

MiniMind is never edited: the model imports its ``RMSNorm`` class from
``model.model_minimind``, so replacing the ``forward`` of *that class object*
reaches every instance (`input_layernorm`, `post_attention_layernorm`,
`q_norm`, `k_norm`, ``model.norm``) — 33 calls per 8-layer step — without
touching the repository.

    from integrations.minimind.patch import apply
    apply(["rmsnorm", "backend=cuda"])   # or "backend=triton"
    apply([])                            # back to eager, exactly as it was

Two invariants this module exists to keep:

* **Reversible.** ``apply([])`` restores the original function object, so
  repeated toggling in one process leaves no state behind and no patch stacked
  on a patch.  ``apply()`` also resets from the original before installing, so
  a crash mid-toggle cannot leave a half-patched class.
* **Semantics-preserving.** MiniMind's ``forward`` is
  ``(weight * norm(x.float())).type_as(x)``.  Our op does the fp32 reduction and
  the weight multiply in fp32, and writes the result in ``x``'s dtype *inside
  the kernel* — so the operation matches to one ulp, and the ``.type_as`` DtoD
  copy disappears (33/step, ~2.5 ms).  ``verify.py`` asserts this rather than
  trusting it.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Callable

from integrations.minimind import _env

__all__ = [
    "AVAILABLE",
    "PatchState",
    "apply",
    "current",
    "resolve",
    "targets",
]

#: What ``apply`` accepts.
AVAILABLE = ("rmsnorm",)

_BACKENDS = ("triton", "cuda")


@dataclass(frozen=True)
class PatchState:
    active: tuple[str, ...] = ()
    #: Triton is the default because it is the backend MiniMind's venv can run
    #: without a CUDA toolchain — the Python-only path is the one that always
    #: exists.  The two are within ~1% of each other end to end at MiniMind's
    #: shapes (see README), so the default is not a performance statement.
    #: ``apply(["rmsnorm", "backend=cuda"])`` selects the CUDA extension.
    backend: str = "triton"

    def __str__(self) -> str:
        return f"apply({list(self.active)!r}, backend={self.backend!r})"


_STATE = PatchState()
_ORIGINAL: Callable | None = None


def resolve(specs: list[str], backend: str | None = None) -> PatchState:
    """Turn the CLI-ish form into a validated ``PatchState``.

    ``"backend=cuda"`` may appear anywhere in the list, so one list carries
    both "which operators" and "which implementation of them".
    """
    names: set[str] = set()
    chosen = backend
    for item in specs:
        item = item.strip()
        if not item:
            continue
        if item.startswith("backend="):
            chosen = item.split("=", 1)[1]
            continue
        if item == "all":
            names.update(AVAILABLE)
            continue
        if item not in AVAILABLE:
            raise ValueError(f"unknown operator {item!r}; have {list(AVAILABLE)}")
        names.add(item)
    chosen = chosen or "triton"
    if chosen not in _BACKENDS:
        raise ValueError(f"unknown backend {chosen!r}; have {list(_BACKENDS)}")
    return PatchState(tuple(op for op in AVAILABLE if op in names), chosen)


def _model_module():
    _env.ensure_paths()
    return importlib.import_module("model.model_minimind")


def _rmsnorm_impl(backend: str) -> Callable:
    """The ``forward`` replacement for one backend.

    Both ops share the contract ``rmsnorm(x, weight, eps) -> Tensor``.  The
    forward reads ``self.weight``/``self.eps``; ``x`` arrives as bf16 inside
    autocast (which is why the eager code calls ``.float()`` first).
    """
    _env.ensure_paths()
    if backend == "cuda":
        from miniops.ops.rmsnorm_cuda import rmsnorm_cuda as op
    else:
        from miniops.ops.rmsnorm import rmsnorm as op

    def forward(self, x):
        return op(x, self.weight, self.eps)

    forward.__name__ = f"miniops_{backend}_forward"
    forward.__qualname__ = f"miniops_{backend}_forward"
    forward.__doc__ = f"miniops RMSNorm ({backend} backend), monkey-patched into MiniMind."
    return forward


def apply(specs: list[str] | tuple[str, ...] = (), *, backend: str | None = None) -> PatchState:
    """Patch the requested operators in; an empty list restores everything."""
    global _STATE, _ORIGINAL

    _env.ensure_paths()
    target = resolve(list(specs), backend)
    cls = _model_module().RMSNorm

    if _ORIGINAL is None:
        _ORIGINAL = cls.__dict__.get("forward", cls.forward)

    # Always start from the pristine function, then install the target.  That
    # makes apply() idempotent and makes a backend switch a single assignment.
    cls.forward = _ORIGINAL
    if target.active:
        # Setting ``forward`` on the class is enough: Python looks it up on the
        # class at call time, so every already-constructed module follows.
        cls.forward = _rmsnorm_impl(target.backend)

    _STATE = target
    return _STATE


def current() -> PatchState:
    return _STATE


def targets(model) -> dict:
    """Which modules in ``model`` the patch actually reaches.

    The issue asks whether patching the class covers all 33 calls.  This answers
    it from the live model instead of counting constructor sites by hand:
    ``instances`` is every ``RMSNorm`` module, and ``calls_per_step`` is the
    count the model's own forward graph performs (one call per instance, the
    ``model.norm`` one included).
    """
    _env.ensure_paths()
    cls = _model_module().RMSNorm
    names = [name for name, mod in model.named_modules() if isinstance(mod, cls)]
    return {
        "instances": names,
        "total": len(names),
        "class_forward": getattr(cls.forward, "__name__", repr(cls.forward)),
        "patched": getattr(cls.forward, "__name__", "").startswith("miniops_"),
    }
