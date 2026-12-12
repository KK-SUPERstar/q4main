#!/usr/bin/env python3
"""GQ19_install_state — 安装态一致性门禁（针对最终部署代码，本轮缺陷回归）。

执行 tests/install 全套（真实调用 + 反向拦截 + ABI 审计 + 配置消费），
CPU 阶段强制；任何失败 = 门禁不放行。
"""
from __future__ import annotations

import os
import subprocess
import sys

REPO = "/public/home/ac9nhstknb/q4main"
Q4PY = "/public/home/ac9nhstknb/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10"


def main() -> int:
    r = subprocess.run(
        [Q4PY, "-m", "pytest", "tests/install", "-q", "--no-header",
         "-p", "no:cacheprovider"],
        cwd=REPO, capture_output=True, text=True, timeout=900,
    )
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
