"""Report writers: machine-readable JSON and a Chinese acceptance report.

Both formats are produced from the same summary so they cannot drift. The
markdown version leads with the verdict, because a reader wants to know
whether the target passed before reading any numbers.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def write_json(summary: Dict[str, Any], path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return p


_STATUS_ZH = {
    "pass": "通过",
    "fail": "失败",
    "skip": "跳过",
    "error": "异常",
}


def _fmt_metrics(metrics: Dict[str, Any], limit: int = 3) -> str:
    if not metrics:
        return ""
    keys = [k for k in metrics
            if not isinstance(metrics[k], (dict, list))][:limit]
    parts = []
    for k in keys:
        v = metrics[k]
        if isinstance(v, float):
            parts.append(f"{k}={v:.4g}")
        else:
            parts.append(f"{k}={v}")
    return "，".join(parts)


def write_markdown(summary: Dict[str, Any], path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    results = summary.get("results") or []
    passed = summary.get("passed") or []
    skipped = summary.get("skipped") or []
    failed = summary.get("failed") or []
    devices = summary.get("devices") or []

    lines = []
    lines.append("# gfx936 双卡验收报告")
    lines.append("")
    lines.append(f"- 时间：{summary.get('stamp')}")
    lines.append(f"- 仓库：`{summary.get('repo')}`")
    lines.append(f"- 提交：`{summary.get('commit')}`（分支 `{summary.get('branch')}`）")
    lines.append(f"- 解释器：`{summary.get('python')}`")
    lines.append(f"- DTK：`{summary.get('dtk')}`")
    lines.append(f"- 可见设备数：{summary.get('device_count')}")
    for d in devices:
        lines.append(
            f"  - 卡 {d.get('index')}：{d.get('name')}，{d.get('arch')}，"
            f"{d.get('cu')} CU，{d.get('vram_gib')} GiB")
    lines.append("")

    if failed:
        verdict = f"**未通过**：{', '.join(failed)} 失败"
    elif not results:
        verdict = "**未执行**：本次未运行任何阶段"
    elif skipped and not passed:
        verdict = "**未验证**：所有阶段均被跳过（无卡）"
    elif skipped:
        verdict = f"**部分通过**：已通过 {', '.join(passed)}，跳过 {', '.join(skipped)}"
    else:
        verdict = f"**全部通过**：{', '.join(passed)}"
    lines.append(f"## 结论")
    lines.append("")
    lines.append(verdict)
    lines.append("")

    lines.append("## 阶段明细")
    lines.append("")
    lines.append("| 阶段 | 状态 | 耗时(s) | 说明 |")
    lines.append("|---|---|---|---|")
    for r in results:
        st = _STATUS_ZH.get(r.get("status"), r.get("status"))
        detail = (r.get("detail") or "").replace("\n", " ").replace("|", "/")
        if len(detail) > 260:
            detail = detail[:260] + "…"
        lines.append(f"| {r.get('stage')} | {st} | "
                     f"{r.get('duration_s', 0):.1f} | {detail} |")
    lines.append("")

    lines.append("## 关键指标")
    lines.append("")
    for r in results:
        m = r.get("metrics") or {}
        if not m:
            continue
        lines.append(f"### {r.get('stage')}")
        lines.append("")
        brief = _fmt_metrics(m)
        if brief:
            lines.append(f"摘要：{brief}")
            lines.append("")
        if r.get("evidence"):
            lines.append(f"证据目录：`{r.get('evidence')}`")
            lines.append("")
        blob = json.dumps(m, indent=2, ensure_ascii=False)
        if len(blob) > 4000:
            blob = blob[:4000] + "\n… (完整内容见 JSON 报告)"
        lines.append("```json")
        lines.append(blob)
        lines.append("```")
        lines.append("")

    if skipped:
        lines.append("## 跳过说明")
        lines.append("")
        lines.append("以下阶段需要真实加速器，本次运行节点无可见设备，"
                     "按设计跳过而非判失败：")
        lines.append("")
        for sid in skipped:
            lines.append(f"- {sid}")
        lines.append("")

    p.write_text("\n".join(lines))
    return p
