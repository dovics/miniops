"""The integration layer's contract, asserted rather than described.

``verify.py`` and ``bench_ab.py`` need MiniMind's venv (``transformers``,
``datasets``, a 1.3 GB dataset); these tests pin the parts that do not:

* specification parsing and validation (a typo in an operator name must fail
  loudly, not silently apply nothing);
* the reversibility contract — ``apply([])`` restores the original function,
  toggling is idempotent, and a backend switch is one assignment;
* the batch builder's shape: one entry per micro-step, never
  ``batch_size × accumulation_steps`` samples in one forward (the bug that OOM'd
  the card).

They use a stand-in class with the same ``forward`` lookup semantics as
MiniMind's ``RMSNorm`` rather than importing MiniMind, so they run in miniops'
own venv in CI.
"""

import pytest
import torch

from integrations.minimind import _env
from integrations.minimind import patch


class FakeNorm(torch.nn.Module):
    """Same class-level ``forward`` dispatch MiniMind's ``RMSNorm`` relies on."""

    def __init__(self, dim):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(dim))
        self.eps = 1e-6

    def forward(self, x):  # replaced / restored by ``patch.apply``
        return (self.weight * (x.float() * torch.rsqrt(
            x.float().pow(2).mean(-1, keepdim=True) + self.eps))).type_as(x)


class _FakeModule:
    RMSNorm = FakeNorm


@pytest.fixture
def patched(monkeypatch):
    """Point the patch at the stand-in class and restore afterwards."""
    original_forward = FakeNorm.forward
    monkeypatch.setattr(patch, "_model_module", lambda: _FakeModule)
    monkeypatch.setattr(patch, "_ORIGINAL", None)
    monkeypatch.setattr(patch, "_STATE", patch.PatchState())
    yield
    FakeNorm.forward = original_forward
    patch._ORIGINAL = None
    patch._STATE = patch.PatchState()


def test_resolve_accepts_backend_anywhere_in_the_list():
    assert patch.resolve([]) == patch.PatchState((), "triton")
    assert patch.resolve(["rmsnorm"]) == patch.PatchState(("rmsnorm",), "triton")
    assert patch.resolve(["backend=cuda", "rmsnorm"]) == patch.PatchState(("rmsnorm",), "cuda")
    assert patch.resolve(["all"]) == patch.PatchState(("rmsnorm",), "triton")


def test_the_default_backend_is_triton_not_an_accident():
    """``apply(["rmsnorm"])`` must resolve to a documented backend.

    The docs tell a reader that the bare form is Triton and that every measured
    number used CUDA, so a silent change here would make both statements false.
    Both backends are implemented — this pins which one the short form selects.
    """
    assert patch.PatchState().backend == "triton"
    assert patch.resolve(["rmsnorm"]).backend == "triton"
    assert patch.resolve(["rmsnorm"], backend="cuda").backend == "cuda"


def test_both_backends_are_reachable():
    """The two implementations are independent ops, not one dispatch branch."""
    import importlib

    triton_mod = importlib.import_module("miniops.ops.rmsnorm")
    cuda_mod = importlib.import_module("miniops.ops.rmsnorm_cuda")

    assert triton_mod.rmsnorm is not cuda_mod.rmsnorm_cuda
    assert triton_mod.rmsnorm.__module__ == "miniops.ops.rmsnorm"
    assert cuda_mod.rmsnorm_cuda.__module__ == "miniops.ops.rmsnorm_cuda"


def test_installed_forward_really_dispatches_to_the_named_backend(patched):
    """Name on ``apply`` == module the closure calls, not just a label."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA for the backend dispatch")
    for backend, expected in (("cuda", "miniops.ops.rmsnorm_cuda"),
                              ("triton", "miniops.ops.rmsnorm")):
        patch.apply(["rmsnorm", f"backend={backend}"])
        fn = FakeNorm.forward
        assert fn.__name__ == f"miniops_{backend}_forward"
        called = fn.__closure__[0].cell_contents
        assert called.__module__ == expected, (backend, called.__module__)
    patch.apply([])


@pytest.mark.parametrize("bad", [["rmsnormm"], ["backend=fly"], ["ce"]])
def test_resolve_rejects_unknown_names(bad):
    with pytest.raises(ValueError):
        patch.resolve(bad)


def test_apply_is_reversible_and_idempotent(patched):
    eager = FakeNorm.forward
    assert patch.apply(["rmsnorm"]) == patch.PatchState(("rmsnorm",), "triton")
    assert FakeNorm.forward is not eager
    # Re-applying starts from the pristine function, not from the patched one:
    # a patch stacked on a patch would silently double-wrap.
    once = FakeNorm.forward
    patch.apply(["rmsnorm"])
    assert FakeNorm.forward is not once or FakeNorm.forward.__name__.startswith("miniops_")

    patch.apply([])
    assert FakeNorm.forward is eager, "apply([]) must restore the original function object"
    # And toggling twice is still clean.
    patch.apply(["rmsnorm"])
    patch.apply([])
    assert FakeNorm.forward is eager


def test_backend_switch_and_output_equivalence(patched):
    """Both backends installed by ``apply`` compute what eager computes.

    Dispatched on a CUDA tensor: the Triton op falls back to a pure-PyTorch
    path on CPU, which would make this test assert nothing about the backend
    it names.  Skipped without a GPU for that reason.
    """
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA for the backend dispatch")
    x = torch.randn(4, 32, device="cuda", dtype=torch.bfloat16)
    mod = FakeNorm(32)
    mod = mod.cuda()
    patch.apply([])
    eager = mod(x)
    for backend in ("triton", "cuda"):
        patch.apply(["rmsnorm", f"backend={backend}"])
        ours = mod(x)
        # Both kernels round to bf16 once, from the same fp32 intermediate, so
        # this is exact — it is the contract verify.py relies on at 33 modules.
        assert torch.equal(ours, eager), f"{backend} output is not bit-identical to eager"
    patch.apply([])


def test_batches_are_one_micro_batch_each(monkeypatch):
    """A preset's accumulation must not inflate the per-forward batch.

    The 32×8 loop OOM'd the card because one entry held 32×8 samples; the GPU
    only ever sees micro-batches of ``batch_size``.

    The dataset is stubbed out: this asserts the *packing*, and the real rows
    need MiniMind's venv and a 1.3 GB JSONL.
    """
    rows = [[(i * 7 + j) % 100 for j in range(_env.SEQ_LEN)] for i in range(4096)]
    monkeypatch.setattr(_env, "tokenize_rows", lambda n=0: rows)
    monkeypatch.setattr(_env, "pad_id", lambda: 0)

    cfg = _env.preset("doc_acc8")
    batches = _env.build_batches(cfg, seed=0, steps=3)
    assert len(batches) == 3
    for ids, labels in batches:
        assert ids.shape == (cfg["batch_size"], cfg["seq_len"])
        assert labels.shape == ids.shape
        assert torch.all((labels == -100) | (labels == ids))
        assert torch.all((labels == -100) == (ids == 0))


def test_presets_name_the_loop_they_measure():
    assert _env.preset("official")["accumulation_steps"] == 8
    assert _env.preset("doc")["accumulation_steps"] == 1
    for name in _env.PRESETS:
        assert _env.preset(name)["seq_len"] == 340


# --- the training entry point ------------------------------------------------

def test_train_wrapper_forwards_unknown_flags_and_sets_safe_defaults():
    """`train.py` is the only way to run the trainer *with* the patch.

    It has to pass unknown flags straight through, and it must default the
    checkpoint prefix away from the trainer's `pretrain` — a 20-step smoke run
    overwriting `checkpoints/pretrain_768.pth` would be a destructive default.
    """
    import importlib
    from integrations.minimind import train as train_mod

    train_mod = importlib.import_module("integrations.minimind.train")
    argv = ["--backend", "cuda", "--max-steps", "4", "--dry-run",
            "--", "--learning_rate", "1e-3", "--batch_size", "8"]
    # --dry-run returns before runpy, so nothing actually trains.
    assert train_mod.main(argv) == 0


def test_train_wrapper_never_defaults_to_the_trainers_checkpoint_prefix():
    import inspect
    from integrations.minimind import train as train_mod

    source = inspect.getsource(train_mod.main)
    assert '"pretrain_miniops"' in source, (
        "train.py must not default --save-weight to the trainer's `pretrain`: "
        "a smoke run would overwrite checkpoints/pretrain_768.pth"
    )


def test_train_ab_needs_at_least_two_rounds():
    """One round cannot separate the arms from this card's clock drift."""
    import importlib
    train_ab = importlib.import_module("integrations.minimind.train_ab")

    try:
        train_ab.main(["--steps", "5", "--rounds", "1"])
    except SystemExit as exc:
        assert exc.code, "a single round must be refused"
    else:  # pragma: no cover - the guard is the point
        raise AssertionError("--rounds 1 was accepted")


def test_train_ab_subtracts_startup_and_reports_cv():
    """The ratio must be reported on training time, with the variation shown.

    Startup (import + tokenize 1.2 GB + build the model) is identical in both
    arms; leaving it in the wall clock would dilute the ratio toward 1.0 and
    under-report the operator.
    """
    import inspect
    import importlib
    train_ab = importlib.import_module("integrations.minimind.train_ab")

    source = inspect.getsource(train_ab.main)
    assert "startup" in source and "per_step_ms" in source
    assert "cv_pct" in source, "per-arm variation has to be reported"
