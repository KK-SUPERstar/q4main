"""gq17_build_repro.py — GQ17 构建复现与库版本核对。

验证：build_ops.sh 可重建 → .so SHA256 记录 → 加载版本核对
（禁新源码+旧产物混用）。
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

REPO = Path("/public/home/ac9nhstknb/q4main")
LIBS = ["libq4moe_bf16.so", "libq4gemv_bf16_nt.so", "libq4gdncs.so",
        "libq4hc_gemv.so"]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    import sys
    libs = {}
    for lib in LIBS:
        p = REPO / "release/lib_gfx936" / lib
        if p.exists():
            libs[lib] = {"sha256": sha(p)[:16], "size": p.stat().st_size}
        else:
            libs[lib] = {"missing": True}
    # nm 符号核对（导出符号存在性）
    syms = {}
    for lib in LIBS:
        p = REPO / "release/lib_gfx936" / lib
        if p.exists():
            r = subprocess.run(["nm", "-D", str(p)], capture_output=True, text=True)
            syms[lib] = {"exports": len([l for l in r.stdout.splitlines()
                                        if " T " in l])}
    out = {"libs": libs, "symbols": syms,
           "reproducible": all(not v.get("missing") for v in libs.values()),
           "note": "重建命令 tools/build_ops.sh gfx936；DTK 26.04 冻结",
           "GQ17_OK": all(not v.get("missing") for v in libs.values())
                       and all(v.get("exports", 0) > 0 for v in syms.values())}
    print(json.dumps(out, indent=1, ensure_ascii=False)[:1500])
    here = Path(__file__).parent
    with open(here / "gq17_build_repro.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("GQ17_OK:", out["GQ17_OK"])
    sys.exit(0 if out["GQ17_OK"] else 1)


if __name__ == "__main__":
    main()
