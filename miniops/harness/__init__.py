"""Harness: the shared correctness + benchmark machinery every op plugs into."""

from .op import OpSpec, ShapeCase
from .tolerances import get_tolerance

__all__ = ["OpSpec", "ShapeCase", "get_tolerance"]
