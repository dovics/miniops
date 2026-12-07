"""Benchmark softmax: Triton and CUDA backends against ``torch.softmax``."""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from benches._runner import main  # noqa: E402
from miniops.specs.softmax import spec  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(
        main(
            [spec("triton"), spec("cuda")],
            docs_path="docs/ops/softmax_bench.md",
        )
    )
