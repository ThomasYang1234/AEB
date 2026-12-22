"""Benchmark adapters for the shared AEB core."""

from .base import BenchmarkAdapter
from .swebench import SWEBenchAdapter
from .webarena import WebArenaAdapter

__all__ = ["BenchmarkAdapter", "SWEBenchAdapter", "WebArenaAdapter"]
