#!/usr/bin/env python3
"""B11 能力回归数据集打分器（judge）。

三类可自动判定：
  * ``exact_match``      归一化后字符串完全一致；
  * ``contains_key``     所有关键线索作为子串出现；
  * ``structured_check`` 正则 / JSON 对象键 / 列表长度 / 重复模板校验。

``judge_required`` 条目进入待人工判定清单，**不得伪造通过**。

纯标准库；可在 CPU 上直接运行自测：``python3 judge.py --self-test``。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

NA_TOKEN = "judge_required"


# ---------------------------------------------------------------------------
# 归一化与基础判定
# ---------------------------------------------------------------------------

def normalize(text: str) -> str:
    """折叠连续空白并去首尾空白；用于精确匹配。"""
    return re.sub(r"\s+", " ", text or "").strip()


def _score_exact(expected: str, output: str) -> bool:
    return normalize(expected) == normalize(output)


def _score_contains_key(expected: List[str], output: str) -> bool:
    low = output or ""
    return all(key in low for key in expected)


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


def _extract_json_list(text: str) -> Optional[List[Any]]:
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


def _score_structured(expected: Dict[str, Any], output: str) -> bool:
    kind = expected.get("type")
    out = output or ""

    if kind == "regex":
        return re.search(expected["pattern"], out, re.MULTILINE) is not None

    if kind == "json_object":
        obj = _extract_json_object(out)
        if not isinstance(obj, dict):
            return False
        return all(k in obj for k in expected.get("required_keys", []))

    if kind == "list_len":
        lst = _extract_json_list(out)
        if not isinstance(lst, list):
            return False
        return len(lst) == expected["length"]

    if kind == "repeat":
        pattern = expected["pattern"]
        count = expected["count"]
        sep = expected.get("separator", "\n")
        ordered = expected.get("ordered", False)
        pieces = [p.strip() for p in out.split(sep) if p.strip()]
        if ordered:
            expected_pieces = [f"{pattern}{i}" for i in range(1, count + 1)]
            return pieces == expected_pieces
        if len(pieces) != count:
            return False
        return all(pattern in p for p in pieces)

    raise ValueError(f"unknown structured_check type: {kind!r}")


# ---------------------------------------------------------------------------
# 单条判定
# ---------------------------------------------------------------------------

def judge_record(rec: Dict[str, Any], output: Optional[str]) -> Dict[str, Any]:
    scoring = rec.get("scoring")
    expected = rec.get("expected")
    result: Dict[str, Any] = {
        "id": rec["id"],
        "category": rec["category"],
        "scoring": scoring,
        "passed": None,
        "pending": False,
        "reason": "",
    }

    if scoring == NA_TOKEN or expected == NA_TOKEN:
        result["pending"] = True
        result["reason"] = "judge_required：待人工 / LLM-judge 判定"
        return result

    if output is None:
        result["reason"] = "无输出；无法判定"
        return result

    try:
        if scoring == "exact_match":
            result["passed"] = _score_exact(expected, output)
        elif scoring == "contains_key":
            result["passed"] = _score_contains_key(expected, output)
        elif scoring == "structured_check":
            result["passed"] = _score_structured(expected, output)
        else:
            result["reason"] = f"未知打分方式：{scoring!r}"
            return result
    except (ValueError, KeyError, json.JSONDecodeError) as exc:
        result["reason"] = f"判定异常：{exc}"
        return result

    result["reason"] = "通过" if result["passed"] else "未通过"
    return result


def score_dataset(records: List[Dict[str, Any]],
                  results: Dict[str, Optional[str]]) -> Dict[str, Any]:
    """对整份数据集打分。

    ``results`` 映射 ``record_id -> 模型输出文本``；缺失条目记为无输出。
    """
    judged: List[Dict[str, Any]] = []
    passed = failed = pending = 0
    for rec in records:
        res = judge_record(rec, results.get(rec["id"]))
        judged.append(res)
        if res["pending"]:
            pending += 1
        elif res["passed"] is True:
            passed += 1
        elif res["passed"] is False:
            failed += 1
        else:
            pending += 1  # 无法判定归入待处理
    return {
        "total": len(records),
        "passed": passed,
        "failed": failed,
        "pending": pending,
        "results": judged,
    }


# ---------------------------------------------------------------------------
# 数据集加载与校验
# ---------------------------------------------------------------------------

REQUIRED_FIELDS = ("id", "category", "prompt", "scoring", "expected")


def load_dataset(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            missing = [k for k in REQUIRED_FIELDS if k not in obj]
            if missing:
                raise ValueError(f"{path}:{ln} 缺字段 {missing}")
            records.append(obj)
    if not (40 <= len(records) <= 80):
        raise ValueError(f"数据集条数须在 40–80，实际 {len(records)}")
    cats = {r["category"] for r in records}
    if len(cats) != 9:
        raise ValueError(f"须覆盖 9 个类别，实际 {len(cats)}：{sorted(cats)}")
    return records


# ---------------------------------------------------------------------------
# 自测（CPU 可跑）
# ---------------------------------------------------------------------------

def _self_test() -> int:
    records = [
        {"id": "ZH-001", "category": "zh_qa", "prompt": "首都？",
         "scoring": "exact_match", "expected": "北京"},
        {"id": "EN-001", "category": "en_qa", "prompt": "capital?",
         "scoring": "exact_match", "expected": "Paris"},
        {"id": "ZH-002", "category": "zh_qa", "prompt": "注入哪个海？",
         "scoring": "contains_key", "expected": ["东海"]},
        {"id": "CD-001", "category": "code_generation", "prompt": "is_even",
         "scoring": "structured_check",
         "expected": {"type": "regex", "pattern": "def is_even\\("}},
        {"id": "RP-001", "category": "mtp_repeat_pattern", "prompt": "repeat",
         "scoring": "structured_check",
         "expected": {"type": "repeat", "pattern": "Q4-OK", "count": 8}},
        {"id": "CD-005", "category": "code_generation", "prompt": "words",
         "scoring": "judge_required", "expected": "judge_required"},
    ]
    outputs = {
        "ZH-001": "北京",
        "EN-001": "London",
        "ZH-002": "它最终注入东海。",
        "CD-001": "def is_even(n):\n    return n % 2 == 0",
        "RP-001": "\n".join(["Q4-OK"] * 8),
        "CD-005": "def count_words(text):\n    return len(text.split())",
    }
    summary = score_dataset(records, outputs)
    print(f"[judge self-test] total={summary['total']} "
          f"passed={summary['passed']} failed={summary['failed']} "
          f"pending={summary['pending']}")
    for r in summary["results"]:
        print(f"  - {r['id']}: passed={r['passed']} pending={r['pending']} "
              f"({r['reason']})")

    expectations = {"passed": 4, "failed": 1, "pending": 1}
    ok = (summary["passed"] == expectations["passed"]
          and summary["failed"] == expectations["failed"]
          and summary["pending"] == expectations["pending"])
    print("[judge self-test]", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="judge", description="B11 capability judge")
    ap.add_argument("--dataset", type=Path)
    ap.add_argument("--results", type=Path,
                    help="JSON: {record_id: output_text}")
    ap.add_argument("--report", type=Path, help="判定结果 JSON 输出路径")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        return _self_test()

    if not args.dataset or not args.results:
        ap.error("非自测模式需要 --dataset 与 --results")

    records = load_dataset(args.dataset)
    results = json.loads(args.results.read_text(encoding="utf-8"))
    summary = score_dataset(records, results)

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[judge] total={summary['total']} passed={summary['passed']} "
          f"failed={summary['failed']} pending={summary['pending']}")
    pending = [r["id"] for r in summary["results"] if r["pending"]]
    if pending:
        print(f"[judge] 待人工判定：{', '.join(pending)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
