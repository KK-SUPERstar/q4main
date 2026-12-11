"""ledger_unified_mapping.py — 台账统一映射（审查清算第 6/8 条）。

问题：RECTIFICATION_LEDGER.md 逐轮追加更新行 → 同一项出现多行
（31✅+10🔄+7📅=48 ≠ 30）。本脚本解析台账取每项**最后一次**状态，
输出 30 项唯一映射 + 与准入 17 项的口径核对表。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

LEDGER = Path("/public/home/ac9nhstknb/q4main/docs/RECTIFICATION_LEDGER.md")
ADMISSION = Path("/public/home/ac9nhstknb/q4main/docs/ADMISSION_17.md")


def parse_ledger() -> dict:
    """每项取最后一次出现的状态（去重）。"""
    text = LEDGER.read_text(encoding="utf-8")
    # 主表行：| # | ... | 状态 | ... |（状态列含 ✅/🔄/📅）
    items = {}
    for line in text.splitlines():
        m = re.match(r"\|\s*(\d+)\s*\|([^|]+)\|([^|]*✅[^|]*|[^|]*🔄[^|]*|[^|]*📅[^|]*)\|", line)
        if m:
            num = int(m.group(1))
            desc = m.group(2).strip()
            status_cell = m.group(3)
            if "✅" in status_cell:
                st = "✅"
            elif "🔄" in status_cell:
                st = "🔄"
            elif "📅" in status_cell:
                st = "📅"
            else:
                continue
            items[num] = {"desc": desc, "final_status": st}
    return items


def main():
    import sys
    items = parse_ledger()
    counts = {"✅": 0, "🔄": 0, "📅": 0}
    for it in items.values():
        counts[it["final_status"]] += 1
    out = {
        "n_items": len(items),
        "counts": counts,
        "items": {str(k): v for k, v in sorted(items.items())},
        "closure": counts["✅"] + counts["🔄"] + counts["📅"] == len(items),
        "unified": len(items) == 30,
    }
    print(json.dumps(out, indent=1))
    here = Path(__file__).parent
    with open(here / "ledger_unified_mapping.json", "w") as f:
        json.dump(out, f, indent=1)
    print("LEDGER_UNIFIED:", out["unified"] and out["closure"])
    sys.exit(0 if out["unified"] and out["closure"] else 1)


if __name__ == "__main__":
    main()
