"""ledger_count.py — 30 项台账唯一计数（只认主表 30 行）。

历史问题：`grep -c 😁|🔄|📅` 会把后续"整改更新/第二轮"证据表一并计入，
导致 30 项被统计成 48 行。本脚本按 `| <n> |` 归并同编号，取主表状态。
"""
import json
import re
import sys

PATH = sys.argv[1] if len(sys.argv) > 1 else "docs/RECTIFICATION_LEDGER.md"
row = re.compile(r"^\|\s*(\d+)\s*\|(.*?)\|\s*(✅|🔄|📅)(?![^|]*🔄)")
first = {}
lines = open(PATH, encoding="utf-8").read().split("\n")
in_main = False
for ln in lines:
    if ln.startswith("| # |") and not in_main:
        in_main = True
        continue
    if in_main and not ln.startswith("|"):
        break
    if not in_main:
        continue
    m = row.match(ln)
    if not m:
        continue
    n = int(m.group(1))
    if n not in first:
        first[n] = m.group(3)

counts = {"✅": 0, "🔄": 0, "📅": 0}
for n in sorted(first):
    counts[first[n]] += 1
missing = [n for n in range(1, 31) if n not in first]
out = {"items": len(first), "counts": counts, "missing": missing,
       "pending": [n for n in sorted(first) if first[n] != "✅"]}
print(json.dumps(out, ensure_ascii=False))
sys.exit(0 if not missing else 2)
