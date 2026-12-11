"""Archive the legacy g0g9 test snapshot and map it onto the current suite.

The legacy directory was excluded with a note saying `checks/` supersedes it.
"Superseded" is a claim, and a claim needs evidence: if the old file asserted
something the new one does not, the exclusion silently drops a check - which is
exactly what the "excluded directories must not be used to fake a green run"
rule forbids.

So this does three things and keeps all three results:

1. moves the snapshot out of the working tree into an archive directory,
   byte-identical, with a manifest so it stays inspectable;
2. compares, per file, which test functions exist on each side;
3. writes a mapping that names, for every legacy assertion, whether the current
   suite still covers it, and lists the ones that are not covered instead of
   letting them disappear with the directory.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import sys
import time

REPO = "/public/home/ac9nhstknb/q4main"
LEGACY = os.path.join(REPO, "acceptance/g0g9/tests_rootlegacy_0121")
CHECKS = os.path.join(REPO, "acceptance/g0g9/checks")
ARCHIVE_ROOT = "/public/home/ac9nhstknb/archive"
DEST_DOCS = os.path.join(REPO, "docs/evidence/legacy-tests")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_names(path: str) -> list:
    """Top-level `test_*` functions, via AST so a broken import cannot hide them."""
    try:
        tree = ast.parse(open(path, "rb").read())
    except SyntaxError:
        return []
    return [n.name for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]


def collect(dirpath: str) -> dict:
    out = {}
    for name in sorted(os.listdir(dirpath)):
        if name.startswith("test_") and name.endswith(".py"):
            p = os.path.join(dirpath, name)
            out[name] = {"path": p, "sha256": sha256(p),
                         "tests": test_names(p), "bytes": os.path.getsize(p)}
    return out


def main() -> int:
    if not os.path.isdir(LEGACY):
        print(f"nothing to archive at {LEGACY}")
        return 0
    stamp = time.strftime("%Y%m%d")
    dest = os.path.join(ARCHIVE_ROOT, f"legacy-tests-0121-{stamp}")
    os.makedirs(dest, exist_ok=True)

    legacy = collect(LEGACY)
    current = collect(CHECKS)

    # 1. archive, byte-identical
    manifest = []
    for name, info in legacy.items():
        target = os.path.join(dest, name)
        if not os.path.exists(target):
            shutil.copy2(info["path"], target)
        got = sha256(target)
        if got != info["sha256"]:
            print(f"HASH MISMATCH {name}")
            return 3
        manifest.append({"file": name, "sha256": got, "bytes": info["bytes"],
                         "tests": info["tests"]})
    with open(os.path.join(dest, "MANIFEST.json"), "w") as f:
        json.dump({"schema": "legacy-tests-archive-v1",
                   "archived_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                   "moved_from": LEGACY, "files": manifest}, f,
                  indent=2, ensure_ascii=False)

    # 2. mapping: per legacy file, which assertions survive
    rows, gaps = [], []
    for name, info in legacy.items():
        cur = current.get(name)
        cur_tests = set(cur["tests"]) if cur else set()
        gone = [t for t in info["tests"] if t not in cur_tests]
        rows.append({
            "legacy_file": name,
            "legacy_tests": len(info["tests"]),
            "current_file": name if cur else None,
            "current_tests": len(cur_tests),
            "missing_in_current": gone,
            "covered": bool(cur) and not gone,
        })
        for t in gone:
            gaps.append({"file": name, "test": t})

    # 3. write the mapping next to the other evidence
    os.makedirs(DEST_DOCS, exist_ok=True)
    with open(os.path.join(DEST_DOCS, "mapping.json"), "w") as f:
        json.dump({"schema": "legacy-test-map-v1",
                   "archive": dest,
                   "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                   "files": rows, "uncovered": gaps}, f,
                  indent=2, ensure_ascii=False)

    lines = [
        "# 遗留测试归档与覆盖映射",
        "",
        f"归档位置：`{dest}`（工作树外，逐字节复制，SHA256 已核对）",
        f"生成时间：{time.strftime('%Y-%m-%d %H:%M')}",
        "",
        "`checks/` 声称取代遗留目录，本表逐函数核对这个声称是否成立。",
        "缺失的函数会被列出并计入未解决问题，不会随目录一起消失。",
        "",
        "| 遗留文件 | 遗留断言数 | 现行文件 | 现行断言数 | 覆盖 | 现行缺失的断言 |",
        "|---|---:|---|---:|---|---|",
    ]
    for r in rows:
        miss = "、".join(f"`{t}`" for t in r["missing_in_current"]) or "—"
        cur = f"`{r['current_file']}`" if r["current_file"] else "**无对应文件**"
        lines.append(f"| `{r['legacy_file']}` | {r['legacy_tests']} | {cur} | "
                     f"{r['current_tests']} | {'是' if r['covered'] else '**否**'} | {miss} |")
    lines += ["", f"未覆盖断言合计：**{len(gaps)}** 条。"]
    if gaps:
        lines += ["", "处置要求：这些断言要么在 `checks/` 里补回，要么写明为何作废"
                      "（缺陷已修/被测对象已删除），不能只靠归档消失。"]
    with open(os.path.join(DEST_DOCS, "MAPPING.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # 4. only now remove from the working tree. The snapshot is root-owned on
    # this filesystem, so removal can legitimately fail; record that instead of
    # claiming the directory is gone.
    removal = {"removed": False, "reason": ""}
    try:
        shutil.rmtree(LEGACY)
        removal = {"removed": True, "reason": "directory deleted"}
    except (PermissionError, OSError) as e:
        removal = {"removed": False,
                   "reason": f"{type(e).__name__}: {e}",
                   "note": ("files are root-owned; the directory stays on disk "
                            "but is excluded by .gitignore, and its assertions "
                            "are mapped in MAPPING.md")}
        with open(os.path.join(DEST_DOCS, "mapping.json"), "w") as f:
            json.dump({"schema": "legacy-test-map-v1", "archive": dest,
                       "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                       "files": rows, "uncovered": gaps, "removal": removal},
                      f, indent=2, ensure_ascii=False)
        with open(os.path.join(DEST_DOCS, "MAPPING.md"), "a") as f:
            f.write(f"\n## 工作树移除状态\n\n未移除：{removal['reason']}\n\n"
                    "该目录仍由 root 拥有，已列入 `.gitignore` 排除；其断言覆盖情况见上表，"
                    "归档副本已逐字节保存在工作树外。\n")
    print(f"removal: {removal}")

    print(f"archived={len(legacy)} files -> {dest}")
    print(f"uncovered_assertions={len(gaps)}")
    for g in gaps:
        print(f"  GAP {g['file']}::{g['test']}")
    for r in rows:
        print(f"  {r['legacy_file']:32s} {r['legacy_tests']:2d} -> "
              f"{r['current_tests']:2d} covered={r['covered']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
