"""G0-G9 acceptance suite for the gfx936 dual-card target.

Contract: every stage has its own deadline, its own evidence directory, and
declares whether it needs a device. A GPU stage on a CPU node is SKIPPED, not
failed, so the suite stays meaningful before cards are allocated.
"""
__version__ = "0.1.0"
