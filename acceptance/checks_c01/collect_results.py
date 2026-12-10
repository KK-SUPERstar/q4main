#!/usr/bin/env python3
"""Parse pytest JUnit XMLs into a summary JSON for C01/C02 reporting.

Usage:
  python3 collect_results.py <xml_dir> <out.json> [--label LABEL]
"""
from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

OUTCOMES = ("passed", "failed", "error", "skipped")


def parse_xml(path: Path):
    records = []
    tree = ET.parse(path)
    for tc in tree.iter("testcase"):
        cls = tc.get("classname", "")
        name = tc.get("name", "")
        t = float(tc.get("time", 0) or 0)
        failure = tc.find("failure")
        error = tc.find("error")
        skipped = tc.find("skipped")
        if failure is not None:
            outcome = "failed"
            detail = (failure.text or "")
            msg = failure.get("message", "")
        elif error is not None:
            outcome = "error"
            detail = (error.text or "")
            msg = error.get("message", "")
        elif skipped is not None:
            outcome = "skipped"
            detail = (skipped.text or "")
            msg = skipped.get("message", "")
        else:
            outcome = "passed"
            detail = ""
            msg = ""
        records.append({
            "classname": cls,
            "name": name,
            "time": round(t, 4),
            "outcome": outcome,
            "message": msg,
            "detail": detail[-4000:],
            "file": str(path),
        })
    return records


def main():
    xml_dir = Path(sys.argv[1])
    out_json = Path(sys.argv[2])
    label = sys.argv[3] if len(sys.argv) > 3 else "run"
    records = []
    for xml in sorted(xml_dir.glob("*.xml")):
        records += parse_xml(xml)

    totals = {o: 0 for o in OUTCOMES}
    for r in records:
        totals[r["outcome"]] += 1
    summary = {
        "label": label,
        "xml_dir": str(xml_dir),
        "collected": len(records),
        "totals": totals,
        "records": records,
        "failures": [r for r in records if r["outcome"] in ("failed", "error")],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"[{label}] collected={len(records)} "
          f"passed={totals['passed']} failed={totals['failed']} "
          f"error={totals['error']} skipped={totals['skipped']}")


if __name__ == "__main__":
    main()
