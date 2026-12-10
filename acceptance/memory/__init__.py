"""B15-B26 memory budget model and audit acceptance suite.

This package owns the per-card VRAM budget model (``budget.py``) and its
unit tests for the Qwen4-35B-A3B / gfx936 TP2 deployment. It does not load
weights, open a device, or depend on torch: all numbers are pure-Python
arithmetic so the model can be exercised on a CPU-only Slurm allocation.
"""

__all__ = ["budget"]
