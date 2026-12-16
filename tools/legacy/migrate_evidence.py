"""Migrate historical evidence from the read-only repo into q4main/docs/evidence.

Rules this enforces, because the point of migrating evidence is that it stays
checkable after the move:

* the copy is byte-identical (sha256 compared on both sides, mismatch aborts),
* every file records where it came from: source repo, source path, the commit
  that last touched it, that commit's date, and the hash,
* nothing already present in the destination is overwritten - a second run with
  different content stops and says which file disagrees.

The destination is intentionally a plain tree plus one machine-readable index;
a reader should be able to verify any number in the reports against the file the
report cited without cloning the old repository.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

SRC_REPO = "/public/home/scnlt6gwid/qwen4_vllm"
DST_ROOT = "/public/home/scnlt6gwid/q4main/docs/evidence"

# category -> files, relative to SRC_REPO. Curated: these are the documents that
# carry conclusions the current work still depends on.
MANIFEST = {
    "handover": ["HANDOVER.md", "REVIEW_TAKEOVER.md"],
    "plans": [
        "docs/V3_master_plan.md",
        "docs/V3_review_instruction.md",
        "docs/PROF_EVIDENCE_STATUS.md",
        "docs/WEIGHTS_MANIFEST.md",
        "docs/n1_capability_matrix.md",
    ],
    "reviews": [
        "REVIEW.md",
        "REVIEW_integration.md",
        "docs/REVIEW_independent_20261208.md",
    ],
    "flagos": ["docs/flagos_mapping.md"],
    "hardware": [
        "ops/gfx936/FREEZE_20261210_GFX936_RUNTIME.md",
        "ops/gfx936/HW_VERIFIED.md",
        "ops/gfx936/BOARDING_TP2.md",
        "ops/gfx936/README.md",
    ],
}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args: str) -> str:
    try:
        out = subprocess.run(["git", "-C", SRC_REPO, *args],
                             capture_output=True, text=True, timeout=60)
        return out.stdout.strip()
    except Exception:
        return ""


def last_commit(rel: str) -> dict:
    line = git("log", "-1", "--format=%H|%h|%ad|%s", "--date=iso-strict", "--", rel)
    if not line:
        return {"commit": "", "short": "", "date": "", "subject": ""}
    full, short, date, subject = (line.split("|", 3) + ["", "", ""])[:4]
    return {"commit": full, "short": short, "date": date, "subject": subject}


def main() -> int:
    if not os.path.isdir(SRC_REPO):
        print(f"source repo missing: {SRC_REPO}")
        return 2
    head = git("rev-parse", "HEAD")
    head_short = git("rev-parse", "--short", "HEAD")

    entries, missing, conflicts = [], [], []
    for category, files in MANIFEST.items():
        for rel in files:
            src = os.path.join(SRC_REPO, rel)
            if not os.path.isfile(src):
                missing.append({"category": category, "source_path": rel})
                continue
            dst_dir = os.path.join(DST_ROOT, category)
            os.makedirs(dst_dir, exist_ok=True)
            dst = os.path.join(dst_dir, os.path.basename(rel))
            src_hash = sha256(src)
            if os.path.exists(dst):
                if sha256(dst) != src_hash:
                    conflicts.append({"file": dst, "reason": "content differs",
                                      "existing": sha256(dst), "incoming": src_hash})
                    continue
            else:
                shutil.copy2(src, dst)
            dst_hash = sha256(dst)
            if dst_hash != src_hash:
                print(f"HASH MISMATCH after copy: {rel}")
                return 3
            meta = last_commit(rel)
            entries.append({
                "category": category,
                "source_repo": SRC_REPO,
                "source_path": rel,
                "migrated_path": os.path.relpath(dst, os.path.dirname(DST_ROOT)),
                "sha256": src_hash,
                "bytes": os.path.getsize(dst),
                "source_commit": meta["commit"],
                "source_commit_short": meta["short"],
                "source_commit_date": meta["date"],
                "source_commit_subject": meta["subject"],
            })

    index = {
        "schema": "q4-evidence-index-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source_repo": SRC_REPO,
        "source_repo_head": head,
        "source_repo_head_short": head_short,
        "note": ("Copied byte-identically from the read-only baseline repo. "
                 "Hashes are of the source file and verified after copy; a "
                 "modified copy would be a defect, not an update."),
        "files": entries,
        "missing_at_source": missing,
        "conflicts": conflicts,
    }
    os.makedirs(DST_ROOT, exist_ok=True)
    with open(os.path.join(DST_ROOT, "PROVENANCE.json"), "w") as f:
        json.dump(index, f, indent=2, ensure_ascii=False)

    # human index
    lines = [
        "# 历史证据索引",
        "",
        f"来源仓：`{SRC_REPO}`，HEAD `{head_short}`（{head[:12]}）",
        f"生成时间：{index['generated_at']}",
        "",
        "每个文件逐字节复制并双向校验 SHA256；来源 Commit 是最后一次改动该文件的提交。",
        "如需核对任何历史结论，按本表的哈希定位原文即可，不必克隆旧仓。",
        "",
        "| 类别 | 文件 | 来源路径 | 来源 Commit | 日期 | SHA256(前16) |",
        "|---|---|---|---|---|---|",
    ]
    for e in sorted(entries, key=lambda x: (x["category"], x["migrated_path"])):
        lines.append(
            f"| {e['category']} | `{os.path.basename(e['migrated_path'])}` | "
            f"`{e['source_path']}` | `{e['source_commit_short']}` | "
            f"{e['source_commit_date'][:10]} | `{e['sha256'][:16]}` |")
    if missing:
        lines += ["", "## 源仓中不存在的条目", ""]
        lines += [f"- `{m['source_path']}`（{m['category']}）" for m in missing]
    if conflicts:
        lines += ["", "## 未覆盖的冲突", ""]
        lines += [f"- `{c['file']}`：现有 {c['existing'][:16]} ≠ 迁入 {c['incoming'][:16]}"
                  for c in conflicts]
    with open(os.path.join(DST_ROOT, "README.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"migrated={len(entries)} missing={len(missing)} conflicts={len(conflicts)}")
    for e in entries:
        print(f"  {e['category']:9s} {os.path.basename(e['migrated_path']):45s} "
              f"{e['source_commit_short']:8s} {e['sha256'][:16]}")
    for m in missing:
        print(f"  MISSING {m['source_path']}")
    return 0 if not conflicts else 4


if __name__ == "__main__":
    sys.exit(main())
