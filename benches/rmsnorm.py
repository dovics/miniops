"""Benchmark RMSNorm: Triton and CUDA backends against ``F.rms_norm``.

    python benches/rmsnorm.py              # both backends, write docs table
    python benches/rmsnorm.py --markdown   # print only
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from benches._runner import main  # noqa: E402
from miniops.specs.rmsnorm import spec  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(
        main(
            [spec("triton"), spec("cuda")],
            docs_path="docs/ops/rmsnorm_bench.md",
            title="rmsnorm benchmark",
        )
    )
