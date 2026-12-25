"""Summarize Runner V2 execute host timing by rank and batch shape."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import median
import sys


def interval_union_ns(intervals, begin, end):
    """Account for elapsed time only once, even if stage calls are nested."""
    stop = begin
    duration = 0
    for start, finish in sorted(intervals):
        if finish <= start or finish <= begin or start >= end:
            continue
        start = max(begin, start, stop)
        finish = min(end, finish)
        if finish > start:
            duration += finish - start
        stop = max(stop, finish)
    return duration


def attribute(row):
    """Return None when the record cannot support per-step host attribution."""
    elapsed_us = row.get("exec_host_us")
    intervals = row.get("exec_host_intervals_ns")
    if not isinstance(elapsed_us, (int, float)) or elapsed_us <= 0 or not intervals:
        return None
    end = round(elapsed_us * 1000)
    by_stage = defaultdict(list)
    for stage, start, stop in intervals:
        by_stage[stage].append((start, stop))
    phases = [span for stage, spans in by_stage.items() if stage != "target" for span in spans]
    if not phases:
        return None
    target = by_stage.get("target", [])
    covered = interval_union_ns(phases + target, 0, end)
    target_total = interval_union_ns(target, 0, end)
    before_ms = after_ms = None
    if len(target) == 1:
        start, stop = target[0]
        before_ms = min(end, max(0, start)) / 1e6
        after_ms = (end - min(end, max(0, stop))) / 1e6
    return {
        "execute_ms": end / 1e6,
        "target_call_ms": target_total / 1e6 if target else None,
        "outside_target_ms": (end - target_total) / 1e6 if target else None,
        "before_target_ms": before_ms,
        "after_target_ms": after_ms,
        "covered_outside_target_ms": (covered - target_total) / 1e6 if target else None,
        "unattributed_ms": (end - covered) / 1e6,
        "stages": {s: interval_union_ns(v, 0, end) / 1e6 for s, v in by_stage.items()},
    }


def read_rows(root):
    groups = defaultdict(list)
    for path in sorted(root.glob("step_*_pid*.jsonl")):
        match = re.fullmatch(r"step_((?:tp|rank)\d+|p)_pid\d+\.jsonl", path.name)
        if not match:
            continue
        role = match.group(1)
        with path.open(encoding="utf-8") as source:
            for lineno, line in enumerate(source, 1):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    print(f"{path.name}:{lineno}: incomplete or invalid JSON", file=sys.stderr)
                    continue
                if row.get("phase") == "step":
                    groups[(role, row.get("m"), row.get("m_sched"), row.get("full_cg"))].append(row)
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger_dir", type=Path)
    args = parser.parse_args()
    groups = read_rows(args.ledger_dir)
    if not groups:
        print("No step records found.")
        return 2

    covered_groups = 0
    for (role, m, sched, full), group in sorted(groups.items(), key=lambda item: str(item[0])):
        valid = [totals for row in group if (totals := attribute(row)) is not None]
        print(f"{role} m={m} sched={sched} full={full} coverage={len(valid)}/{len(group)}")
        if not valid:
            print("  Host attribution unavailable. Capture with the updated ledger.")
            continue
        covered_groups += 1
        for field in ("execute_ms", "target_call_ms", "outside_target_ms",
                      "before_target_ms", "after_target_ms",
                      "covered_outside_target_ms", "unattributed_ms"):
            values = [row[field] for row in valid if row[field] is not None]
            if values:
                print(f"  {field:28s} p50={median(values):8.3f} n={len(values)}")
        print("  Stage times are inclusive. Coverage uses the union of intervals.")
        per_stage = defaultdict(list)
        for row in valid:
            for name, value in row["stages"].items():
                per_stage[name].append(value)
        for name, values in sorted(per_stage.items(), key=lambda item: -median(item[1])):
            print(f"    {name:26s} p50={median(values):8.3f} ms n={len(values)}")
    return 0 if covered_groups else 2


if __name__ == "__main__":
    raise SystemExit(main())
