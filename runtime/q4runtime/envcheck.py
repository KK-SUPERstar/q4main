"""Pre-start environment gate.

What this prevents: work began while files were still copying, and the model
directory looked fine because the directory merely existed. Every check
reports a name, ok, fatal flag and a detail string; any fatal failure stops
the launch before a single process is spawned.
"""
from __future__ import annotations

import importlib.util
import os
import socket
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    fatal: bool
    detail: str

    def line(self) -> str:
        tag = "PASS" if self.ok else ("FAIL" if self.fatal else "WARN")
        return f"[{tag}] {self.name}: {self.detail}"


@dataclass
class EnvSpec:
    python: str
    site_packages: str
    model_dir: str
    chat_template: str
    op_lib_dir: str
    port: int = 8001
    require_pkgs: Tuple[str, ...] = ("torch", "vllm", "vllm_fl")
    require_op_libs: Tuple[str, ...] = ("libq4gemv.so", "libq4moe.so", "libq4gdn.so")
    min_model_bytes: int = 0
    require_arch: str = ""


def _dir_bytes(p: Path, limit_files: int = 200000) -> Tuple[int, int]:
    total = 0
    files = 0
    for root, _dirs, names in os.walk(p):
        for n in names:
            try:
                total += os.path.getsize(os.path.join(root, n))
            except OSError:
                continue
            files += 1
            if files >= limit_files:
                return total, files
    return total, files


def check_python(spec: EnvSpec) -> CheckResult:
    p = Path(spec.python)
    if not p.exists():
        return CheckResult("python.interpreter", False, True, f"missing {p}")
    if not os.access(p, os.X_OK):
        return CheckResult("python.interpreter", False, True, f"not executable {p}")
    return CheckResult("python.interpreter", True, True, str(p))


def check_site_packages(spec: EnvSpec) -> CheckResult:
    sp = Path(spec.site_packages)
    if not sp.is_dir():
        return CheckResult("python.site_packages", False, True, f"missing {sp}")
    missing = [pkg for pkg in spec.require_pkgs
               if importlib.util.find_spec(pkg) is None
               and not (sp / pkg).exists()]
    if missing:
        return CheckResult("python.site_packages", False, True,
                           f"not importable: {','.join(missing)}")
    return CheckResult("python.site_packages", True, True,
                       f"{len(list(sp.iterdir()))} entries, pkgs ok")


def check_model_dir(spec: EnvSpec) -> CheckResult:
    d = Path(spec.model_dir)
    if not d.is_dir():
        return CheckResult("model.dir", False, True, f"missing {d}")
    cfg = d / "config.json"
    if not cfg.is_file():
        return CheckResult("model.config", False, True,
                           "config.json absent - copy may be incomplete")
    total, files = _dir_bytes(d)
    if files == 0:
        return CheckResult("model.weights", False, True, "directory is empty")
    if spec.min_model_bytes and total < spec.min_model_bytes:
        return CheckResult(
            "model.weights", False, True,
            f"{total} bytes < required {spec.min_model_bytes} - copy incomplete",
        )
    return CheckResult("model.weights", True, True,
                       f"{files} files, {total / 2**30:.2f} GiB")


def check_chat_template(spec: EnvSpec) -> CheckResult:
    p = Path(spec.chat_template)
    if not p.is_file():
        return CheckResult("model.chat_template", False, False,
                           f"missing {p} - chat requests will 400")
    return CheckResult("model.chat_template", True, False, str(p))


def check_op_libs(spec: EnvSpec, arch: str = "") -> CheckResult:
    d = Path(spec.op_lib_dir)
    if not d.is_dir():
        return CheckResult("ops.lib_dir", False, True, f"missing {d}")
    missing = [n for n in spec.require_op_libs if not (d / n).is_file()]
    if missing:
        return CheckResult("ops.libs", False, True,
                           f"missing: {','.join(missing)}")
    if arch:
        wrong = []
        for n in spec.require_op_libs:
            blob = (d / n).read_bytes()
            if arch.encode() not in blob:
                wrong.append(n)
        if wrong:
            return CheckResult("ops.arch", False, True,
                               f"no {arch} in: {','.join(wrong)}")
    return CheckResult("ops.libs", True, True, f"{len(spec.require_op_libs)} libs present")


def check_port(spec: EnvSpec) -> CheckResult:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind(("0.0.0.0", spec.port))
        return CheckResult("net.port", True, True, f"{spec.port} free")
    except OSError as e:
        return CheckResult("net.port", False, True,
                           f"{spec.port} busy ({e.strerror}) - another instance?")
    finally:
        s.close()


def run_all(spec: EnvSpec, arch: str = "") -> List[CheckResult]:
    return [
        check_python(spec),
        check_site_packages(spec),
        check_model_dir(spec),
        check_chat_template(spec),
        check_op_libs(spec, arch),
        check_port(spec),
    ]


def passed(results: Iterable[CheckResult]) -> bool:
    return all(r.ok for r in results if r.fatal)


def format_report(results: Iterable[CheckResult]) -> str:
    rows = list(results)
    head = "ENV GATE: PASS" if passed(rows) else "ENV GATE: BLOCKED"
    return "\n".join([head] + [r.line() for r in rows])
