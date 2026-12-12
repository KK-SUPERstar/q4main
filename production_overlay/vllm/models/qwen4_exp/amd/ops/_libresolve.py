"""_libresolve — 自研内核库的唯一解析入口（安装态优先，禁止静默回退）。

解析顺序（首次命中即用，并记录来源标签供 L4「加载」级证据取证）：
  ENV       Q4_<NAME>_LIB 环境变量显式指定
  INSTALLED <site-packages>/vllm/models/qwen4_exp/amd/lib/<lib>（install_overlay 安装态）
  REPO      <repo>/release/lib_gfx936/<lib>（研发仓库；真机生产不允许依赖此路径）
  CWD       相对路径兜底（仅为兼容旧启动方式）

每次解析结果写入 native_lib_resolution()，供 tools/audit/native_probe.py 与
安装态门禁读取。禁止用 SONAME 软链伪造满足依赖。
"""
from __future__ import annotations

import os

__all__ = ["candidates", "note", "note_fail", "native_lib_resolution", "reset"]

_STATE: dict = {"resolved": {}, "failures": {}}


def _pkg_lib_dir() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib")


def _repo_root() -> str:
    # .../production_overlay/vllm/models/qwen4_exp/amd/ops -> repo root
    p = os.path.dirname(os.path.abspath(__file__))
    for _ in range(7):
        p = os.path.dirname(p)
    return p


def candidates(lib_name: str, env_var: str):
    env = os.environ.get(env_var, "")
    if env:
        yield ("ENV", env)
    yield ("INSTALLED", os.path.normpath(os.path.join(_pkg_lib_dir(), lib_name)))
    yield ("REPO", os.path.join(_repo_root(), "release", "lib_gfx936", lib_name))
    yield ("CWD", os.path.join("release", "lib_gfx936", lib_name))
    yield ("CWD", lib_name)


def note(lib_name: str, source: str, path: str) -> None:
    _STATE["resolved"][lib_name] = {"source": source, "path": os.path.abspath(path)}


def note_fail(lib_name: str, reason: str) -> None:
    _STATE["failures"][lib_name] = reason


def native_lib_resolution() -> dict:
    return {"resolved": dict(_STATE["resolved"]), "failures": dict(_STATE["failures"])}


def reset() -> None:
    _STATE["resolved"].clear()
    _STATE["failures"].clear()
