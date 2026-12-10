"""Spawn-reentry audit probe (A05).

Modes:
  * ``dump``         write this process's audit_dump() to Q4_AUDIT_OUT
  * ``spawn_child``  child target run under a multiprocessing spawn context;
                     writes its own audit_dump() to Q4_AUDIT_CHILD
  * ``spawn_parent`` starts a spawn child, then writes the parent dump to
                     Q4_AUDIT_PARENT. Comparing parent/child shows what a
                     fresh spawn re-exec repeats.

The module-level ``bootstrap_install`` runs both on first launch and again when
the spawn child re-imports this module as ``__mp_main__``; that repeat is the
spawn re-entry evidence the audit report quotes.
"""
from __future__ import annotations

import json
import os
import sys

# Reuse the same repo resolution and explicit install as the worker bootstrap.
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from acceptance.g0g9 import instrument  # noqa: E402

instrument.bootstrap_install(source="audit_probe")


def _write(path: str, payload: dict) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def dump() -> None:
    _write(os.environ["Q4_AUDIT_OUT"], instrument.audit_dump())


def spawn_child() -> None:
    _write(os.environ["Q4_AUDIT_CHILD"], instrument.audit_dump())


def spawn_parent() -> None:
    import multiprocessing
    ctx = multiprocessing.get_context("spawn")
    p = ctx.Process(target=spawn_child)
    p.start()
    p.join(30)
    _write(os.environ["Q4_AUDIT_PARENT"], instrument.audit_dump())


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "dump"
    {"dump": dump, "spawn_child": spawn_child,
     "spawn_parent": spawn_parent}[mode]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
