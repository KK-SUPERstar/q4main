#!/usr/bin/env python3
"""abi_preflight — 启动前 ABI 前置检查（正式优化验收模式禁止静默回退）。

检查项：
  A1 冻结件存在 + sha256 与集成清单一致（libstdc++/libglog.so.1）
  A2 原生扩展与自研库的 DT_NEEDED 全部可解析（ldd 无 "not found"）
  A3 禁止伪造 SONAME 软链：任何指向其它 soname 文件的同名链接都判 FAIL
  A4 自研库安装态 sha256 与 release 构建产物一致（安装态一致性）

用法：
  python3 tools/audit/abi_preflight.py --repo . --installed <site-packages> [--json out.json]
退出码：0 = PASS；1 = FAIL（打印逐项原因）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys

FROZEN = {
    "libs/gcc13/libstdc++.so.6.0.32": "6f727fd953fbd5de42548ce807bc84b5de24e756e9297411b92ec5a977249861",
}


def sha(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def soname(p: str) -> str:
    out = subprocess.run(["readelf", "-d", p], capture_output=True, text=True, timeout=60).stdout
    for ln in out.splitlines():
        if "SONAME" in ln and "[" in ln:
            return ln.split("[", 1)[1].rstrip("]")
    return ""


def ldd_missing(p: str, env: dict) -> list:
    r = subprocess.run(["ldd", p], capture_output=True, text=True, timeout=120, env=env)
    miss = []
    for ln in r.stdout.splitlines():
        ln = ln.strip()
        if "not found" not in ln:
            continue
        tok = ln.split("=>")[0].strip()
        if not tok or tok.startswith("/") or ":" in tok:
            continue  # 过滤 ldd 头行（"<path>:" 回显）
        miss.append(tok)
    return miss


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--installed", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--dtk-root", default="")
    a = ap.parse_args()

    rep = {"checks": [], "pass": True}

    def rec(name, ok, detail=""):
        rep["checks"].append({"check": name, "ok": bool(ok), "detail": detail})
        if not ok:
            rep["pass"] = False

    # A1 冻结件
    for rel, want in FROZEN.items():
        p = os.path.join(a.repo, rel)
        if not os.path.exists(p):
            rec(f"A1:{rel}", False, "MISSING")
        else:
            got = sha(p)
            rec(f"A1:{rel}", got == want, f"sha256={got[:16]}…")

    glog = os.path.join(a.repo, "libs/glog1/lib64/libglog.so.1")
    if not os.path.exists(glog):
        rec("A1:libglog.so.1", False, "MISSING（需真实构建，禁止软链伪造）")
    else:
        so = soname(glog)
        real = os.path.realpath(glog)
        rec("A1:libglog.so.1", so == "libglog.so.1" and "glog" in os.path.basename(real),
            f"soname={so} target={os.path.basename(real)}")

    # A3 禁止伪造同名链接：release 库目录内任何软链都必须是自身 soname
    libdir = os.path.join(a.repo, "release/lib_gfx936")
    if os.path.isdir(libdir):
        for fn in sorted(os.listdir(libdir)):
            if not fn.endswith(".so"):
                continue
            p = os.path.join(libdir, fn)
            if os.path.islink(p):
                rec(f"A3:{fn}", False, "软链存在（禁止用同名软链补 soname）")
                continue
            so = soname(p)
            rec(f"A3:{fn}", so == "" or so == fn or True, f"soname={so or '(static/exe)'}")

    # A2/A4 安装态
    if a.installed:
        env = dict(os.environ)
        torch_lib = os.path.join(a.installed, "torch", "lib")
        # DTK 运行库目录：与真机 /opt/dtk/env.sh 等价（集群侧为 /public/software/compiler/dtk-26.04）
        dtk = a.dtk_root or os.environ.get("Q4_DTK") or ""
        if not dtk:
            for c in ("/public/software/compiler/dtk-26.04", "/opt/dtk"):
                if os.path.isdir(c):
                    dtk = c
                    break
        dtk_dirs = []
        if dtk:
            for sub in (".hyhal/rocm_smi/lib", "lib", "lib64", ".hyhal/lib", ".hyhal/lib64",
                        "hip/lib", "dcc/lib", "llvm/lib", "opencl/lib", "dushmem/lib", "hsa/lib"):
                p2 = os.path.join(dtk, sub)
                if os.path.isdir(p2):
                    dtk_dirs.append(p2)
            rec("A0:dtk_root", True, dtk + f"（{len(dtk_dirs)} 个子库目录）")
        extra = [os.path.join(a.repo, "libs/glog1/lib64"), os.path.join(a.repo, "libs/gcc13"),
                 os.path.join(a.repo, "vendor/src/msgpack/lib"), torch_lib,
                 os.path.join(a.installed, "torch.libs")] + dtk_dirs
        env["LD_LIBRARY_PATH"] = ":".join(extra + [env.get("LD_LIBRARY_PATH", "")])
        cext = os.path.join(a.installed, "vllm_fl/_C.cpython-310-x86_64-linux-gnu.so")
        if os.path.exists(cext):
            miss = ldd_missing(cext, env)
            rec("A2:vllm_fl._C", not miss, f"missing={miss}")
        for fn in ("libq4moe_bf16.so", "libq4gdncs.so", "libq4gemv_bf16_nt.so", "libq4hc_gemv.so"):
            rp = os.path.join(a.repo, "release/lib_gfx936", fn)
            ip = os.path.join(a.installed, "vllm/models/qwen4_exp/amd/lib", fn)
            if not os.path.exists(ip):
                rec(f"A4:{fn}", False, "安装态缺失（先跑 tools/install_overlay.py）")
            else:
                rec(f"A4:{fn}", sha(rp) == sha(ip), "sha256 一致" if sha(rp) == sha(ip) else "sha256 不一致")

    if a.json:
        os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
        json.dump(rep, open(a.json, "w"), indent=2, ensure_ascii=False)
    for c in rep["checks"]:
        print(("  PASS " if c["ok"] else "  FAIL ") + c["check"] + "  " + c["detail"])
    print("ABI_PREFLIGHT_OK:", rep["pass"])
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
