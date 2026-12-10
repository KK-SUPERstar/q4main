"""Report writers: both formats must come from one summary and stay parseable."""
from __future__ import annotations

import json

from acceptance.g0g9 import report


def _summary(**over):
    base = {
        "stamp": "20261210-120000",
        "repo": "/public/home/x/q4main",
        "commit": "abc1234",
        "branch": "main",
        "python": "/public/home/x/.q4py/bin/python3.10",
        "dtk": "/public/software/compiler/dtk-26.04",
        "device_count": 2,
        "devices": [
            {"index": 0, "name": "gfx936", "arch": "gfx936:xnack-",
             "cu": 80, "vram_gib": 64.0},
            {"index": 1, "name": "gfx936", "arch": "gfx936:xnack-",
             "cu": 80, "vram_gib": 64.0},
        ],
        "selected": ["G0", "G1"],
        "results": [
            {"stage": "G0", "status": "pass", "duration_s": 12.3,
             "detail": "toolchain ok", "metrics": {"model_gib": 105.87},
             "evidence": "/tmp/ev/G0"},
            {"stage": "G1", "status": "pass", "duration_s": 4.1,
             "detail": "gfx936 x2", "metrics": {"cu": 80},
             "evidence": "/tmp/ev/G1"},
        ],
        "passed": ["G0", "G1"],
        "skipped": [],
        "failed": [],
    }
    base.update(over)
    return base


def test_json_is_parseable_and_complete(tmp_path):
    p = report.write_json(_summary(), tmp_path / "r.json")
    data = json.loads(p.read_text())
    assert data["commit"] == "abc1234"
    assert [r["stage"] for r in data["results"]] == ["G0", "G1"]


def test_markdown_has_verdict_and_table(tmp_path):
    p = report.write_markdown(_summary(), tmp_path / "r.md")
    text = p.read_text()
    assert "# gfx936 双卡验收报告" in text
    assert "## 结论" in text
    assert "**全部通过**" in text
    assert "| 阶段 | 状态 | 耗时(s) | 说明 |" in text
    assert "gfx936" in text
    assert "80 CU" in text


def test_markdown_reports_failure_prominently(tmp_path):
    s = _summary(failed=["G3"], passed=["G0", "G1"])
    p = report.write_markdown(s, tmp_path / "r.md")
    text = p.read_text()
    assert "**未通过**" in text
    assert "G3" in text


def test_markdown_lists_skips_with_reason(tmp_path):
    s = _summary(passed=[], skipped=["G1", "G2"],
                 results=[
                     {"stage": "G1", "status": "skip", "duration_s": 0.0,
                      "detail": "no accelerator", "metrics": {}, "evidence": None},
                     {"stage": "G2", "status": "skip", "duration_s": 0.0,
                      "detail": "no accelerator", "metrics": {}, "evidence": None},
                 ])
    text = report.write_markdown(s, tmp_path / "r.md").read_text()
    assert "**未验证**" in text
    assert "## 跳过说明" in text
    assert "按设计跳过而非判失败" in text


def test_empty_run_is_not_reported_as_pass(tmp_path):
    s = _summary(results=[], passed=[], skipped=[], failed=[])
    text = report.write_markdown(s, tmp_path / "r.md").read_text()
    assert "**未执行**" in text


def test_markdown_survives_pipes_in_detail(tmp_path):
    s = _summary(results=[
        {"stage": "G0", "status": "fail", "duration_s": 1.0,
         "detail": "a | b | c", "metrics": {}, "evidence": None},
    ], passed=[], failed=["G0"])
    text = report.write_markdown(s, tmp_path / "r.md").read_text()
    row = [ln for ln in text.splitlines() if ln.startswith("| G0 ")][0]
    assert row.count("|") == 5, "a pipe inside detail broke the table"
