"""ABI 前置门禁：冻结件真实性、禁止 SONAME 软链、安装态与 release 一致。

CPU 可完成部分（真机 ABI 实测另见 acceptance/reports/abiload2-*）。
"""
from __future__ import annotations

import hashlib
import json
import os

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CFG = os.path.join(REPO, "release/prod_config/qwen4_bw_bf16_tp2.json")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def test_frozen_libstdcxx_sha_matches():
    cfg = json.load(open(CFG))
    ent = cfg["abi"]["frozen"]["libstdc++.so.6"]
    p = os.path.join(REPO, ent["path"])
    assert os.path.exists(p), p
    assert sha(p) == ent["sha256"]


def test_glog_is_real_library_not_symlink_shim():
    cfg = json.load(open(CFG))
    ent = cfg["abi"]["frozen"]["libglog.so.1"]
    p = os.path.join(REPO, ent["path"])
    assert os.path.exists(p), p
    real = os.path.realpath(p)
    # 软链必须指向同名 soname 的真实件（libglog.so.0.6.0），不允许指向 torch 的 hashed soname
    assert os.path.basename(real).startswith("libglog.so.0.6.0"), real
    assert "torch" not in real and "libtorch" not in real


def test_no_soname_shim_in_release_libs():
    d = os.path.join(REPO, "release/lib_gfx936")
    assert os.path.isdir(d), d
    links = [f for f in os.listdir(d) if os.path.islink(os.path.join(d, f))]
    assert links == [], f"release 库目录出现软链（禁止伪造 SONAME）: {links}"


def test_prod_config_libs_exist_and_hash():
    cfg = json.load(open(CFG))
    libs = cfg["native_libs"]["libs"]
    assert len(libs) >= 4
    for fn, ent in libs.items():
        p = os.path.join(REPO, "release/lib_gfx936", fn)
        assert os.path.exists(p), fn
        assert sha(p) == ent["sha256"], fn


def test_prod_config_libs_gfx928_exist_and_hash():
    """gfx928 架构算子集同样必须真实存在且哈希与登记一致（真机为 gfx928）。"""
    cfg = json.load(open(CFG))
    libs = cfg["native_libs_gfx928"]["libs"]
    assert len(libs) >= 10
    for fn, ent in libs.items():
        p = os.path.join(REPO, "release/lib_gfx928", fn)
        assert os.path.exists(p), fn
        assert sha(p) == ent["sha256"], fn
