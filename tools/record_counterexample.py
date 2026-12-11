#!/usr/bin/env python3
"""record_counterexample.py — 反例数据库工具：列出现状 / 生成新条目模板。"""
import json
import os
import sys

DB = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                  "..", "acceptance", "math", "counterexamples")


def next_id():
    n = 0
    for f in sorted(os.listdir(DB)) if os.path.isdir(DB) else []:
        if f[:4].isdigit():
            n = max(n, int(f[:4]))
    return f"{n + 1:04d}"


def main():
    if not os.path.isdir(DB):
        print(f"{DB} 不存在")
        return 1
    if len(sys.argv) > 1 and sys.argv[1] == "list":
        for f in sorted(os.listdir(DB)):
            if f.endswith(".json"):
                d = json.load(open(os.path.join(DB, f)))
                print(f"{d['id']} {d['topic']:40s} [{d['status']}]")
        return 0
    tid = next_id()
    tpl = {"id": tid, "topic": "<主题>", "discovered": "", "input": "",
           "wrong_behavior": "", "root_cause": "", "fix_commit": "", "fix": "",
           "affected_files": [], "regression_test": "", "status": "open"}
    out = os.path.join(DB, f"{tid}_template.json")
    json.dump(tpl, open(out, "w"), indent=1, ensure_ascii=False)
    print(f"模板已生成: {out}（请改文件名主题并填全字段）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
