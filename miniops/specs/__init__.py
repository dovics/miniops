"""OpSpec definitions: each op declares its own test/bench matrix.

Tests and benchmarks both import from here, so there is exactly one definition
of "what shapes and dtypes does this operator have to handle".
"""

from __future__ import annotations

__all__: list[str] = []
