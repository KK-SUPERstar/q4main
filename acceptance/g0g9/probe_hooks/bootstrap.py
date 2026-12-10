"""Explicit worker bootstrap: the A05 primary injection entry point.

Launch shape
------------
  * ``python -m bootstrap --entry <script.py> [args...]``
  * ``python -m bootstrap --entry <module:func> [args...]``

``install()`` runs in the child **before** the entry imports any vllm target
module. The same module-level bootstrap also runs again on a multiprocessing
*spawn* re-entry: a spawned child re-imports this module as ``__mp_main__``, so
the hook lands on the spawn re-entry path instead of relying solely on the
sitecustomize import hook. Installation is idempotent, so the re-entry repeat
neither adds a second finder nor re-wraps a target.

Environment
-----------
  Q4_TRACE_DIR                trace output directory (required for markers)
  Q4_REPO                     repository root (probed from this file if unset)
  Q4_DISABLE_SITECUSTOMIZE=1  switch the sitecustomize fallback off
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import runpy
import sys


def _repo_root() -> str | None:
    repo = os.environ.get("Q4_REPO")
    if repo and os.path.isdir(repo):
        return repo
    # probe_hooks/bootstrap.py -> g0g9 -> acceptance -> repo root
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(os.path.dirname(here))
    if os.path.isdir(os.path.join(root, "acceptance")):
        return root
    return None


_repo = _repo_root()
if _repo and _repo not in sys.path:
    sys.path.insert(0, _repo)

from acceptance.g0g9 import instrument  # noqa: E402

# Runs on first launch and again on spawn re-entry; bootstrap_install is
# idempotent and records the source that installed the hook.
instrument.bootstrap_install(source="bootstrap")


def _run_entry(entry: str, rest: list[str]) -> int:
    if ":" in entry:
        module_name, func_name = entry.split(":", 1)
        mod = importlib.import_module(module_name)
        func = getattr(mod, func_name)
        sys.argv = [entry] + rest
        rc = func()
        return rc if isinstance(rc, int) else 0
    sys.argv = [entry] + rest
    runpy.run_path(entry, run_name="__main__")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="q4-bootstrap")
    ap.add_argument("--entry", required=True,
                    help="script path or module:func to exec after install()")
    ap.add_argument("--audit-out", default=None,
                    help="write a subprocess identity dump JSON here, then continue")
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    args, _ = ap.parse_known_args(argv)

    if args.audit_out:
        dump = instrument.audit_dump()
        parent = os.path.dirname(os.path.abspath(args.audit_out))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.audit_out, "w") as f:
            json.dump(dump, f, indent=2, ensure_ascii=False)

    rest = list(args.rest or [])
    if rest and rest[0] == "--":
        rest = rest[1:]
    return _run_entry(args.entry, rest)


if __name__ == "__main__":
    raise SystemExit(main())
