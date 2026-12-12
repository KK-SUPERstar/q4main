"""install_identity.py — 安装态唯一性断言：site-packages 的生产文件必须等于仓库 HEAD 的 blob。

背景（2026-12-12 真机复盘）：真机 `amd/model.py` 的 sha256 在仓库全部提交中都不存在，
即真机跑过一份无法从仓库复现的文件。静态门禁只比对"仓库源码 vs CPU 桩"，
从不校验"真机安装态 vs 仓库 HEAD"，因此该漂移未被拦截。

两种用法：
  1) 有 git：install_identity.py --repo . --installed <sp>
  2) 真机无 git：先在本仓 `tools/audit/gen_install_manifest.py` 生成
     `release/install_manifest_head.json`，真机上 `--manifest <json>` 直接对照。
退出码：0 全一致；2 存在漂移/缺失（正式验收禁止通过）。
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def head_blob_hash(repo, path):
    try:
        out = subprocess.run(
            ["git", "-C", repo, "show", "HEAD:production_overlay/%s" % path],
            capture_output=True, check=True,
        ).stdout
    except subprocess.CalledProcessError:
        return None
    return hashlib.sha256(out).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo")
    ap.add_argument("--installed", required=True)
    ap.add_argument("--manifest", help="release/install_manifest_head.json（真机无 git 时使用）")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if not a.repo and not a.manifest:
        ap.error("--repo 或 --manifest 至少给一个")

    expect = {}
    if a.manifest:
        doc = json.load(open(a.manifest, encoding="utf-8"))
        expect.update(doc.get("py", {}))
        expect.update(doc.get("so", {}))
        head = doc.get("head")
    else:
        root = os.path.join(a.repo, "production_overlay")
        for dirpath, _, names in os.walk(root):
            for n in names:
                if n.endswith((".py", ".so")):
                    rel = os.path.relpath(os.path.join(dirpath, n), root)
                    expect[rel] = head_blob_hash(a.repo, rel)
        head = None

    rows, drift = [], []
    for rel in sorted(expect):
        inst = os.path.join(a.installed, rel)
        want = expect[rel]
        if want is None:
            rows.append({"file": rel, "state": "NOT_IN_HEAD"})
            drift.append(rel)
            continue
        if not os.path.exists(inst):
            rows.append({"file": rel, "state": "MISSING"})
            drift.append(rel)
            continue
        cur = sha(inst)
        if cur != want:
            rows.append({"file": rel, "state": "DRIFT", "installed": cur, "head": want})
            drift.append(rel)
        else:
            rows.append({"file": rel, "state": "SAME", "sha256": cur})

    out = {
        "installed": a.installed,
        "head": head,
        "files": len(rows),
        "drift": len(drift),
        "drift_files": drift,
        "detail": rows,
    }
    if a.json:
        print(json.dumps(out, ensure_ascii=False, indent=1))
    else:
        for r in rows:
            print("%-9s %s" % (r["state"], r["file"]))
        print("INSTALL_IDENTITY: %s (%d files, %d drift)%s" % (
            "OK" if not drift else "DRIFT", len(rows), len(drift),
            "" if not head else " head=%s" % head[:8]))
    return 0 if not drift else 2


if __name__ == "__main__":
    sys.exit(main())
