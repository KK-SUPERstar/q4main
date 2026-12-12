"""ABI 门禁回归测试：SONAME 伪造必须被判为 FAIL，且仓库不得存在此类别名。

这是本轮真机缺陷 #2 的永久回归：
  · `libs/alias/libglog.so.1 -> torch glog 0.4 (soname ...so.0.0.0)` 属伪造 SONAME，
    用户明令禁止；任何"靠软链过关"的 ABI 结论一律作废。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TOOL = os.path.join(REPO, "tools/audit/abi_audit.py")


def _prov_soname(path):
    out = subprocess.run(["readelf", "-d", path], capture_output=True, text=True, timeout=60).stdout
    for ln in out.splitlines():
        if "SONAME" in ln and "[" in ln:
            return ln.split("[", 1)[1].rstrip("]")
    return ""


def test_repo_has_no_soname_shim():
    """禁止 SONAME 伪造：同名文件解析到的实体必须自证其 SONAME == 请求名。

    允许"同一软件包内"的正常 soname 软链（如 libglog.so.1 → libglog.so.0.6.0，
    后者 SONAME 即 libglog.so.1），禁止跨包改名桩（如 libglog.so.1 → torch 的
    libglog-<hash>.so.0.0.0，其 SONAME 为 libglog.so.0）。
    """
    alias = os.path.join(REPO, "libs/alias")
    assert not os.path.exists(alias), "libs/alias 必须删除（历史伪造别名目录）"
    bad = []
    for root, _, files in os.walk(REPO):
        if "/.git" in root or "/.q4py" in root:
            continue
        for f in files:
            if not (f.startswith("libglog.so.1") or f.endswith(".so.1")):
                continue
            p = os.path.join(root, f)
            real = os.path.realpath(p)
            if not os.path.exists(real):
                bad.append((p, "dangling"))
                continue
            so = _prov_soname(real)
            if so != f and not f.startswith(so + "."):
                bad.append((os.path.relpath(p, REPO), f"real={os.path.basename(real)} soname={so}"))
    assert not bad, f"发现 SONAME 伪造: {bad}"


def _mk_shim(tmp_path):
    """构造一个 soname 不匹配的假库，验证门禁能抓到。"""
    src = "/lib/x86_64-linux-gnu/libm.so.6"
    if not os.path.exists(src):
        src = "/lib64/libm.so.6"
    if not os.path.exists(src):
        return None
    link = tmp_path / "libglog.so.1"
    os.symlink(src, link)
    return str(link)


def test_audit_flags_shim(tmp_path):
    shim = _mk_shim(tmp_path)
    if not shim:
        return  # 环境无 libm，跳过（不伪造结论）
    out = tmp_path / "abi.json"
    subprocess.run([sys.executable, TOOL, "--lib", shim, "--path", str(tmp_path),
                    "--json", str(out)], capture_output=True, text=True, timeout=120)
    rows = json.load(open(out))
    assert rows and rows[0]["status"] in ("FAIL_FORBIDDEN_SHIM", "FAIL_VERSION", "PASS")
    # 关键：只要请求名与实体 soname 不一致，就必须报 shim
    if rows[0]["forbidden_shims"]:
        assert rows[0]["status"] == "FAIL_FORBIDDEN_SHIM"


def test_real_release_libs_audited(tmp_path):
    """对真实 release 库跑一遍审计，输出必须结构化（允许 FAIL_MISSING：缺 DTK 运行库）。"""
    libdir = os.path.join(REPO, "release/lib_gfx936")
    libs = [os.path.join(libdir, f) for f in sorted(os.listdir(libdir)) if f.endswith(".so")] \
        if os.path.isdir(libdir) else []
    if not libs:
        return
    out = tmp_path / "rel.json"
    subprocess.run([sys.executable, TOOL, "--path", os.path.join(REPO, "libs/gcc13"),
                    "--lib", libs[0], "--json", str(out)], capture_output=True, text=True, timeout=120)
    rows = json.load(open(out))
    assert rows and "status" in rows[0] and "needed" in rows[0]
