"""Launch heuristics shared by the Triton kernels."""


def num_warps(block: int) -> int:
    """Warps per program for a row-length ``block``.

    Measured on an RTX 3070; re-sweep on other hardware.  4 warps wins for rows
    up to 2048, and 4096-element rows need 8 to keep the reduction off the
    critical path.  ``benches/<op>.py`` re-derives the shape table.
    """
    if block >= 4096:
        return 8
    if block >= 256:
        return 4
    return 1
