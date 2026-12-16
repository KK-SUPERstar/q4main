#!/usr/bin/env python3
"""q4ctl - operator entry point for the q4 runtime controller.

  q4ctl doctor   show the full pre-start gate report plus device identity
  q4ctl check    exit non-zero if any fatal gate fails (use in CI / sbatch)

The gates are the same code the controller uses, so what you see here is
exactly what will block a real launch.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "runtime"))

from q4runtime import envcheck, hwcheck  # noqa: E402


def default_spec() -> envcheck.EnvSpec:
    home = Path(os.environ.get("Q4HOME", "/public/home/scnlt6gwid"))
    venv = home / "qwen4_vllm" / "venv310"
    site = venv / "lib" / "python3.10" / "site-packages"
    py = os.environ.get("Q4PY") or sys.executable
    return envcheck.EnvSpec(
        python=py,
        site_packages=str(site),
        model_dir=str(home / "qwen4_vllm" / "model_qwen4_exp"),
        chat_template=str(home / "qwen4_vllm" / "chat_template_official.jinja"),
        op_lib_dir=str(home / "q4main" / "release" / "lib_gfx936"),
        port=int(os.environ.get("Q4PORT", "8001")),
        min_model_bytes=int(os.environ.get("Q4MIN_MODEL_BYTES", "0")),
    )


def doctor(verbose: bool = True) -> int:
    spec = default_spec()
    rows = envcheck.run_all(spec, "gfx936")
    if verbose:
        print(envcheck.format_report(rows))
        print()
    info = hwcheck.probe()
    if info is None:
        if verbose:
            print("HW: no GPU visible on this node (CPU-only)")
            print("    the model cannot be served here; only static gates "
                  "are meaningful")
    else:
        print(f"HW: arch={info.arch} count={info.count} source={info.source}")
        if info.arch != "gfx936":
            print(f"HW: REFUSING - expected gfx936, device says {info.arch}")
    return 0 if envcheck.passed(rows) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="q4ctl")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="full gate report plus device identity")
    sub.add_parser("check", help="exit non-zero if any fatal gate fails")
    ns = ap.parse_args(argv)
    if ns.cmd == "doctor":
        return doctor(verbose=True)
    if ns.cmd == "check":
        return doctor(verbose=False)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
