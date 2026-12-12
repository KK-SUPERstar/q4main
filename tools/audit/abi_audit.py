#!/usr/bin/env python3
"""abi_audit — 原生库 ABI/依赖静态审计（禁止 SONAME 伪造）。

判据（每一条都对应本轮真机缺陷）：
  D1 DT_NEEDED 是否全部可解析（libglog.so.1 / libtorch*.so / libc10.so 缺失类问题）
  D2 版本化符号需求是否有提供方满足（GLIBC_2.32 / GLIBCXX_3.4.32 类问题）
  D3 RUNPATH/RPATH 是否覆盖 torch/lib（避免靠外部 LD_LIBRARY_PATH 兜底）
  D4 依赖解析到的实体是否为**同名 SONAME 真实库**——软链/改名桩一律 FORBIDDEN_SHIM

只读，不改系统库，不创建任何别名。
用法：
  python3 tools/audit/abi_audit.py --lib release/lib_gfx936/libq4moe_bf16.so \
      --lib <venv>/vllm_fl/_C.cpython-310-x86_64-linux-gnu.so \
      --path libs/gcc13 --json out/abi.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from typing import Dict, List, Optional

VER_RE = re.compile(r"Name: (\S+)\s+Flags:.*?Version: (\S+)", re.S)


def _readelf(args: List[str]) -> str:
    try:
        return subprocess.run(["readelf"] + args, capture_output=True, text=True, timeout=60).stdout
    except Exception:
        return ""


def elf_facts(path: str) -> Dict:
    dyn = _readelf(["-dW", path])
    needed = re.findall(r"\(NEEDED\)\s+Shared library: \[(.+?)\]", dyn)
    soname = re.findall(r"\(SONAME\)\s+Library soname: \[(.+?)\]", dyn)
    runpath = re.findall(r"\((?:RUNPATH|RPATH)\)\s+Library r(?:un)?path: \[(.+?)\]", dyn)
    verneed_block = _readelf(["-VW", path])
    # 依赖库版本需求：File: libc.so.6  Name: GLIBC_2.32
    reqs: Dict[str, List[str]] = {}
    cur = None
    for line in verneed_block.splitlines():
        m = re.search(r"File: (\S+)", line)
        if m:
            cur = m.group(1)
            reqs.setdefault(cur, [])
            continue
        m = re.search(r"Name: (\S+)", line)
        if m and cur:
            reqs[cur].append(m.group(1))
    # 未定义符号（用于判定 glog/torch 是否真的需要）
    syms = _readelf(["--dyn-syms", "-W", path])
    undefined = [m.group(1) for m in re.finditer(r"UND\s+(\S+)\s*$", syms, re.M)]
    return {
        "path": path,
        "realpath": os.path.realpath(path),
        "needed": needed,
        "soname": soname[0] if soname else None,
        "runpath": runpath,
        "version_needs": reqs,
        "undefined_sample": sorted(set(undefined))[:40],
        "undefined_count": len(set(undefined)),
    }


def find_lib(name: str, paths: List[str]) -> Optional[str]:
    for p in paths:
        cand = os.path.join(p, name)
        if os.path.exists(cand):
            return cand
    return None


def provider_versions(path: str) -> List[str]:
    out = _readelf(["-VW", path])
    return sorted(set(re.findall(r"Name: (GLIBC(?:XX)?_[\d.]+)", out)))


def audit_one(path: str, search: List[str]) -> Dict:
    facts = elf_facts(path)
    missing, shims, ver_ok, ver_bad = [], [], [], []
    for n in facts["needed"]:
        hit = find_lib(n, search)
        if not hit:
            missing.append(n)
            continue
        real = os.path.realpath(hit)
        prov = provider_versions(real)
        base = os.path.basename(real)
        # SONAME 伪造检测：文件名与实体名不一致，且实体自身 SONAME 不等于请求名
        if base != n:
            prov_soname = (elf_facts(real)["soname"] or "")
            if prov_soname != n:
                shims.append({"requested": n, "resolved": hit, "real": real, "real_soname": prov_soname})
    for dep, versions in facts["version_needs"].items():
        prov_path = find_lib(dep, search)
        if not prov_path:
            continue
        have = set(provider_versions(os.path.realpath(prov_path)))
        for v in versions:
            (ver_ok if v in have else ver_bad).append(f"{dep}:{v}")
    status = "PASS"
    if missing:
        status = "FAIL_MISSING"
    if shims:
        status = "FAIL_FORBIDDEN_SHIM"
    if ver_bad:
        status = "FAIL_VERSION"
    return {
        **facts,
        "missing": missing,
        "forbidden_shims": shims,
        "version_bad": sorted(set(ver_bad)),
        "version_ok": sorted(set(ver_ok)),
        "runpath_ok": any("torch/lib" in p for p in facts["runpath"]),
        "status": status,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", action="append", default=[])
    ap.add_argument("--path", action="append", default=[])
    ap.add_argument("--json")
    a = ap.parse_args()
    search = [p for p in a.path if os.path.isdir(p)]
    search += ["/lib64", "/usr/lib64", "/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu",
               "/usr/lib", "/usr/local/lib"]
    rows = [audit_one(p, search) for p in a.lib if os.path.exists(p)]
    for r in rows:
        print(f"[{r['status']:>18}] {os.path.basename(r['path'])}")
        if r["missing"]:
            print(f"    missing: {r['missing']}")
        if r["forbidden_shims"]:
            print(f"    FORBIDDEN_SHIM: {r['forbidden_shims']}")
        if r["version_bad"]:
            print(f"    version unmet: {r['version_bad']}")
        if r["needed"] and not r["runpath_ok"]:
            print(f"    runpath: {r['runpath'] or '(none)'} (未含 torch/lib)")
    if a.json:
        os.makedirs(os.path.dirname(a.json), exist_ok=True)
        json.dump(rows, open(a.json, "w"), indent=2, ensure_ascii=False)
    return 0 if all(r["status"] == "PASS" for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
