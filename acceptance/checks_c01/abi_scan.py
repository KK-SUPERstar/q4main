#!/usr/bin/env python3
"""C01/C03 ABI scanner: per-.so hard version requirements (Verneed).

Emits:
  - summary: max required version per group, compared to bare-node baseline
  - per-file TSV with max GLIBC / GLIBCXX / CXXABI and over-baseline flags
  - offender lists per category (files whose requirement exceeds baseline)
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

BASELINE = {"GLIBC": (2, 28), "GLIBCXX": (3, 4, 25), "CXXABI": (1, 3, 11)}
RE_TAG = re.compile(r"(GLIBC|GLIBCXX|CXXABI)_([0-9][0-9.]*)")


def vtuple(v: str):
    return tuple(int(x) for x in v.strip(".").split("."))


def needed_versions(path: Path) -> dict[str, tuple[int, ...]]:
    try:
        out = subprocess.run(
            ["readelf", "-V", str(path)], capture_output=True, text=True, timeout=30
        ).stdout
    except subprocess.TimeoutExpired:
        return {}
    res: dict[str, tuple[int, ...]] = {}
    for tag, ver in RE_TAG.findall(out):
        t = vtuple(ver)
        if tag not in res or t > res[tag]:
            res[tag] = t
    return res


def fmt(t: tuple[int, ...]) -> str:
    return ".".join(str(x) for x in t)


def scan_dir(root: Path, group: str):
    rows = []
    for dirpath, _dirs, files in os.walk(root):
        for fn in files:
            p = Path(dirpath) / fn
            if not (fn.endswith(".so") or ".so." in fn):
                continue
            ver = needed_versions(p)
            if not ver:
                continue
            row = {"group": group, "file": str(p), "ver": ver}
            rows.append(row)
    return rows


def main():
    q4sp = Path(os.environ["Q4SP"])
    q4dtk = Path(os.environ.get("Q4DTK", "/public/software/compiler/dtk-26.04"))
    q4ops = Path(os.environ.get("Q4OPS",
                  "/public/home/ac9nhstknb/q4main/release/lib_gfx936"))
    groups = [
        ("venv", q4sp),
        ("dtk", q4dtk),
        ("q4ops", q4ops),
    ]
    rows = []
    for g, d in groups:
        if d.exists():
            rows += scan_dir(d, g)

    # summary
    agg: dict[str, dict[str, tuple[int, ...]]] = {}
    for r in rows:
        g = r["group"]
        agg.setdefault(g, {})
        for tag, t in r["ver"].items():
            if tag not in agg[g] or t > agg[g][tag]:
                agg[g][tag] = t

    print("== SUMMARY (max hard requirement per group) ==")
    print(f"baseline: GLIBC {fmt(BASELINE['GLIBC'])} / "
          f"GLIBCXX {fmt(BASELINE['GLIBCXX'])} / CXXABI {fmt(BASELINE['CXXABI'])}")
    for g, tags in agg.items():
        parts = []
        for tag in ("GLIBC", "GLIBCXX", "CXXABI"):
            if tag in tags:
                ok = tags[tag] <= BASELINE[tag]
                parts.append(f"{tag} {fmt(tags[tag])}({'OK' if ok else 'OVER'})")
        print(f"  {g}: " + ", ".join(parts))

    # offenders per category
    print("\n== OFFENDERS (requirement > baseline) ==")
    offenders: dict[str, list[str]] = {"GLIBC": [], "GLIBCXX": [], "CXXABI": []}
    for r in rows:
        for tag, t in r["ver"].items():
            if t > BASELINE[tag]:
                offenders[tag].append(
                    f"{fmt(t)}\t{r['file']}")
    for tag in ("GLIBC", "GLIBCXX", "CXXABI"):
        print(f"\n-- {tag} > {fmt(BASELINE[tag])} ({len(offenders[tag])}) --")
        for line in sorted(offenders[tag]):
            print(line)

    # per-file TSV
    print("\n== PER-FILE TSV ==")
    print("group\tfile\tGLIBC\tGLIBCXX\tCXXABI\tOVER")
    for r in sorted(rows, key=lambda x: (x["group"], x["file"])):
        v = r["ver"]
        over = []
        for tag in ("GLIBC", "GLIBCXX", "CXXABI"):
            if tag in v and v[tag] > BASELINE[tag]:
                over.append(tag)
        print("\t".join([
            r["group"], r["file"],
            fmt(v.get("GLIBC", ())),
            fmt(v.get("GLIBCXX", ())),
            fmt(v.get("CXXABI", ())),
            ",".join(over),
        ]))


if __name__ == "__main__":
    sys.exit(main())
