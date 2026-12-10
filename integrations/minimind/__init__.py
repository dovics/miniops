"""MiniMind integration layer: monkey-patch, verify, A/B benchmark.

Nothing here imports MiniMind at import time.  ``patch.py`` decides which
interpreter should run the model (see ``_env.py``) and the rest of the package
is plain Python, so ``pytest`` on a GPU-less box still collects it.
"""
