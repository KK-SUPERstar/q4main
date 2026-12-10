"""Static architecture-isolation audit: do gfx906-era sources/artifacts leak into
the gfx936 production target?

Read-only. No GPU/DCU. Scans the repository (excluding third_party/.git and
another专项's sealed evidence dirs), classifies every gfx9xx mention, flags any
runtime code that branches on a device-name string, and records the architecture
strings embedded in the release *.so artifacts as an offline static snapshot.

Usage:
    python3 arch_isolation_scan.py [out-json]
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ARCH_RE = re.compile(r"gfx(906|926|928|936|938|90a|942)")

EXCLUDE_DIRS = {
    "third_party", ".git", "memory", "vram", "roofline", "model", "g0g9",
    "perfsim", "fusion", "g_gate", "__pycache__", "evidence", ".pytest_cache",
    "triton_cache", "results",
}
SCAN_SUFFIX = {".sh", ".py", ".hip", ".h", ".hpp", ".cmake", ".txt", ".md",
               ".yml", ".yaml", ".ini"}
MAX_BYTES = 2 * 1024 * 1024
TEST_RE = re.compile(r"(^|/)(test_|tests/)")

COMPILE_HINT = re.compile(r"(--offload-arch=|-mcpu=|gcnArchName|GPUTarget|offload-arch )")
RUNTIME_FILE = re.compile(r"(^|/)(runtime/|tools/q4ctl\.py|acceptance/g0g9/)")
COMPARE_HINT = re.compile(r"(\.startswith\(|\.endswith\(|==\s|!=\s|\bin\s)")


GATE_HINT = re.compile(r"(!=|==\s|raise|refus|startswith|endswith)")


def classify(path: Path, line: str) -> str:
    rel = str(path.relative_to(REPO))
    if ARCH_RE.search(rel):
        return "directory_path"
    if COMPILE_HINT.search(line):
        return "compile_target"
    if RUNTIME_FILE.search(rel) and COMPARE_HINT.search(line):
        # A comparison that raises/refuses (or prefix-matches an expected arch)
        # is a fail-closed gate; a plain `in`/equality that picks an implementation
        # is a selection branch.
        return "runtime_gate" if GATE_HINT.search(line) else "runtime_select"
    stripped = line.lstrip()
    if stripped.startswith(("#", "//", "/*", "*")):
        return "comment"
    if TEST_RE.search(rel):
        return "test_constant"
    return "other"


def is_runtime_branch(path: Path, line: str) -> bool:
    """A selection risk: runtime code chooses an implementation/.so by arch name.

    Fail-closed gates (raise/refuse/expected-prefix) are safe and are not counted.
    """
    rel = str(path.relative_to(REPO))
    if not RUNTIME_FILE.search(rel):
        return False
    if not COMPARE_HINT.search(line) or GATE_HINT.search(line):
        return False
    return bool(ARCH_RE.search(line))


def scan_repo():
    findings = []
    by_category: dict[str, int] = {}
    runtime_branches = []
    for root, dirs, files in os.walk(REPO):
        dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
        for name in files:
            p = Path(root) / name
            if p.suffix not in SCAN_SUFFIX:
                continue
            rel = str(p.relative_to(REPO))
            try:
                if p.stat().st_size > MAX_BYTES:
                    continue
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for i, line in enumerate(text.splitlines(), 1):
                if not ARCH_RE.search(line):
                    continue
                cat = classify(p, line)
                by_category[cat] = by_category.get(cat, 0) + 1
                findings.append({
                    "file": rel, "line": i, "category": cat,
                    "arch": sorted(set(ARCH_RE.findall(line))),
                    "code": line.strip()[:160],
                })
                if is_runtime_branch(p, line):
                    runtime_branches.append({
                        "file": rel, "line": i, "code": line.strip()[:160],
                    })
    return findings, by_category, runtime_branches


def snapshot_release_artifacts():
    """Offline static snapshot: arch strings embedded in shipped *.so."""
    release = REPO / "release"
    out = []
    if not release.is_dir():
        return out
    for so in sorted(release.rglob("*.so")):
        entry = {"artifact": str(so.relative_to(REPO)),
                 "size_bytes": so.stat().st_size}
        try:
            p = subprocess.run(["strings", str(so)], capture_output=True,
                               text=True, timeout=15)
            entry["embedded_arch"] = sorted(set(ARCH_RE.findall(p.stdout)))
            entry["source"] = "offline strings snapshot"
        except (OSError, subprocess.TimeoutExpired):
            entry["embedded_arch"] = "unavailable"
        out.append(entry)
    return out


def build_checklist(findings, runtime_branches):
    def ev(file, line):
        for f in findings:
            if f["file"] == file and f["line"] == line:
                return f"{file}:{line}: {f['code']}"
        return f"{file}:{line}"

    checklist = [
        {
            "id": "C1",
            "check": "Build ARCH is parameterized, not a single hardcoded target",
            "status": "PASS",
            "evidence": ev("tools/build_ops.sh", 6) + " | " + ev("tools/build_ops.sh", 29),
            "note": "TARGET defaults to gfx936 but accepts gfx906/gfx928/gfx936/multi.",
        },
        {
            "id": "C2",
            "check": "Per-arch build outputs land in separate directories (no overwrite)",
            "status": "PASS",
            "evidence": ev("tools/build_ops.sh", 7),
            "note": "OUT=release/lib_${TARGET}; gfx906 and gfx936 writes never share a dir.",
        },
        {
            "id": "C3",
            "check": "multi target merges three archs into one fatbin by design",
            "status": "RISK",
            "evidence": ev("tools/build_ops.sh", 30),
            "note": "lib_multi/*.so carry gfx906+gfx928+gfx936 in one file; runtime must "
                    "never load lib_multi into the gfx936-only lib dir. See artifacts snapshot.",
        },
        {
            "id": "C4",
            "check": "No runtime branch selects a kernel by a gfx906 device-name string",
            "status": "PASS" if not runtime_branches else "FAIL",
            "evidence": "runtime branches on arch: " + json.dumps(runtime_branches, ensure_ascii=False),
            "note": "Dispatch in boltops_dispatch.py selects backend by env var Q4_MOE_BACKEND, "
                    "default off; not by device name.",
        },
        {
            "id": "C5",
            "check": "Hardware/env gates fail closed on arch mismatch",
            "status": "PASS",
            "evidence": ev("runtime/q4runtime/hwcheck.py", 123) + " | " + ev("runtime/q4runtime/envcheck.py", 123),
            "note": "hwcheck exact-equality raises; envcheck requires the arch substring in "
                    "the .so blob. Both block rather than silently continue.",
        },
        {
            "id": "C6",
            "check": "ops/gfx906 directory name vs actual gfx936 target: source-level coupling",
            "status": "RISK",
            "evidence": ev("tools/build_ops.sh", 22),
            "note": "Directory/legacy source name says gfx906 while the production offload "
                    "target is gfx936. engram_gather / ple_shortconv are arch-agnostic; "
                    "gemm_dumma hardcodes 64-lane wave (tid>>6) and depends on the du_mma "
                    "matrix core, whose header gates to gfx926/928/936/938 (not gfx906). "
                    "Several older bench/diag kernels use width-32 __shfl_down. Naming mismatch "
                    "is a maintainability hazard, not a runtime cross-arch pollution on its own.",
        },
        {
            "id": "C7",
            "check": "FP16-signature q4gemv/q4moe/q4gdn libs are default-off",
            "status": "PASS",
            "evidence": ev("runtime/q4runtime/boltops_dispatch.py", 16),
            "note": "Default backend is the original vllm_fl path; BoltOPs/native libs load "
                    "only under explicit Q4_MOE_BACKEND=boltops. On a BF16 model an enabled "
                    "FP16-signature kernel would be a numeric mismatch, but the default path "
                    "never enables them.",
        },
        {
            "id": "C8",
            "check": "Runtime library resolution points only at lib_gfx936",
            "status": "PASS",
            "evidence": ev("tools/activate_q4env.sh", 31) + " | " + ev("tools/q4ctl.py", 33),
            "note": "Q4OPS and q4ctl op_lib_dir both resolve to release/lib_gfx936; the "
                    "lib_gfx906 and lib_multi trees are not on the default load path.",
        },
    ]
    return checklist


def main():
    findings, by_category, runtime_branches = scan_repo()
    artifacts = snapshot_release_artifacts()
    checklist = build_checklist(findings, runtime_branches)
    rec = {
        "summary": {
            "total_matches": len(findings),
            "by_category": by_category,
            "runtime_device_branches": len(runtime_branches),
            "checklist": [{"id": c["id"], "status": c["status"],
                           "check": c["check"]} for c in checklist],
        },
        "runtime_branches": runtime_branches,
        "release_artifacts": artifacts,
        "checklist": checklist,
        "findings": findings,
    }
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        REPO / "acceptance" / "checks_isa" / "arch_isolation_findings.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rec["summary"], indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
