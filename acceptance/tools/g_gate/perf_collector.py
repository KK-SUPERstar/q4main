"""C07 - performance collection framework and fixed calibration spec.

Collected dimensions
--------------------
* GPU utilization, VRAM used/total, per-op kernel latency, collectives
  bandwidth;
* TTFT p50/p95, decode tok/s, prefill throughput per input length;
* concurrency sweep 1/2/4/8/16: throughput + e2e latency + TTFT;
* MTP acceptance rate and draft speedup;
* long-run stability: OOM count, worker restarts, orphans, deadlock, errors;
* service health: OpenAI ``/v1/models`` 200, SSE stream ok.

Calibration is fixed here so every report compares like-for-like: BF16, TP2,
same weights, fixed input/output lengths, cold start recorded separately from
the steady-state window. Anything measured outside this spec must be tagged
as non-comparable in the report.

Targets are goals, not commitments: decode tok/s tiers minimum 5.5 /
target 10 / challenge 15. A missing measurement is reported ``N/A`` - the
framework must never fill a placeholder number.

Real-card client wiring is a follow-up item (see runbook 待真机项);
``--dry-run`` exercises the framework, schema, spec and report only.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Fixed calibration spec
# ---------------------------------------------------------------------------

CALIBRATION: Dict[str, Any] = {
    "dtype": "bfloat16",
    "tensor_parallel_size": 2,
    "model_weights": None,  # filled from ctx.model_dir
    "input_token_lengths": [128, 512, 1024],
    "output_tokens": 64,
    "sampling": {
        "warmup_runs": 3,
        "cold_start": "首请求计入冷启动，TTFT/加载耗时单独记录，不并入稳态窗口",
        "steady_window": "warmup 之后的稳态 decode 段；延迟取窗口内样本分位数",
        "repeats": 5,
    },
    "concurrency_levels": [1, 2, 4, 8, 16],
    "stability_duration_s": 7200,  # ~2h
    "comparability_note": "BF16 / TP2 / 相同权重 / 固定输入输出长度；"
                          "冷启动与预热后分开统计。口径外数据不得并入同一张对比表。",
}

#: decode tok/s tiers (single-user, steady-state, BF16 TP2).
TARGETS: Dict[str, Dict[str, float]] = {
    "decode_tok_s": {"minimum": 5.5, "target": 10.0, "challenge": 15.0},
}

METRIC_SCHEMA: List[Dict[str, str]] = [
    # device / sampling
    {"id": "gpu_utilization_pct", "name": "GPU 利用率", "unit": "%",
     "source": "device sampler / rocprof", "phase": "steady"},
    {"id": "vram_used_gib", "name": "已用显存", "unit": "GiB",
     "source": "device sampler", "phase": "steady"},
    {"id": "vram_total_gib", "name": "显存总量", "unit": "GiB",
     "source": "device sampler", "phase": "setup"},
    {"id": "kernel_latency_ms", "name": "单算子耗时", "unit": "ms",
     "source": "device events per op", "phase": "steady"},
    {"id": "comm_bus_gbps", "name": "集合通信带宽", "unit": "GB/s",
     "source": "RCCL probe (all_reduce/all_gather per size)", "phase": "steady"},
    # single-stream latency
    {"id": "ttft_ms_p50", "name": "TTFT P50", "unit": "ms",
     "source": "client SSE stream", "phase": "steady"},
    {"id": "ttft_ms_p95", "name": "TTFT P95", "unit": "ms",
     "source": "client SSE stream", "phase": "steady"},
    {"id": "decode_tok_s_p50", "name": "Decode 吞吐 P50", "unit": "tok/s",
     "source": "client SSE stream", "phase": "steady"},
    {"id": "decode_tok_s_p95", "name": "Decode 吞吐 P95", "unit": "tok/s",
     "source": "client SSE stream", "phase": "steady"},
    {"id": "prefill_tps", "name": "Prefill 吞吐（按输入长度）", "unit": "tok/s",
     "source": "client SSE stream", "phase": "steady"},
    # concurrency sweep
    {"id": "concurrency_throughput_tok_s", "name": "并发吞吐", "unit": "tok/s",
     "source": "concurrent client pool", "phase": "sweep"},
    {"id": "concurrency_e2e_latency_ms_p50", "name": "并发 e2e 延迟 P50",
     "unit": "ms", "source": "concurrent client pool", "phase": "sweep"},
    {"id": "concurrency_e2e_latency_ms_p95", "name": "并发 e2e 延迟 P95",
     "unit": "ms", "source": "concurrent client pool", "phase": "sweep"},
    # MTP
    {"id": "mtp_accept_rate", "name": "MTP 接受率", "unit": "ratio",
     "source": "draft/accept tokens", "phase": "steady"},
    {"id": "mtp_speedup", "name": "MTP 加速比", "unit": "x",
     "source": "draft path vs non-draft", "phase": "steady"},
    # stability
    {"id": "stability_duration_s", "name": "连续运行时长", "unit": "s",
     "source": "watchdog loop", "phase": "stability"},
    {"id": "oom_count", "name": "OOM 次数", "unit": "count",
     "source": "watchdog loop", "phase": "stability"},
    {"id": "worker_restarts", "name": "Worker 重启次数", "unit": "count",
     "source": "process registry", "phase": "stability"},
    {"id": "orphan_workers", "name": "孤儿进程数", "unit": "count",
     "source": "process registry", "phase": "stability"},
    {"id": "deadlock_flag", "name": "死锁标记", "unit": "bool",
     "source": "watchdog loop", "phase": "stability"},
    {"id": "error_count", "name": "错误计数", "unit": "count",
     "source": "server log + client", "phase": "stability"},
    # service
    {"id": "models_endpoint_200", "name": "/v1/models 返回 200", "unit": "bool",
     "source": "HTTP client", "phase": "service"},
    {"id": "sse_ok", "name": "SSE 流式正常", "unit": "bool",
     "source": "streaming client", "phase": "service"},
]


def build_spec(model_dir: Optional[Path] = None) -> Dict[str, Any]:
    spec = json.loads(json.dumps(CALIBRATION))  # deep copy
    spec["model_weights"] = str(model_dir) if model_dir else "N/A（dry-run）"
    spec["targets"] = TARGETS
    spec["metrics"] = METRIC_SCHEMA
    return spec


# ---------------------------------------------------------------------------
# Collection
# ---------------------------------------------------------------------------

def _empty_metrics(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Build the metrics skeleton; every measured value is None (N/A)."""
    metrics: Dict[str, Any] = {
        "device": {"cards": [], "vram_total_gib": None},
        "single_stream": {},
        "prefill": {},
        "concurrency": {str(c): {} for c in spec["concurrency_levels"]},
        "mtp": {"accept_rate": None, "speedup": None},
        "stability": {
            "duration_s": None, "oom_count": None, "worker_restarts": None,
            "orphan_workers": None, "deadlock_flag": None, "error_count": None,
        },
        "service": {"models_endpoint_200": None, "sse_ok": None},
    }
    for mid in ("ttft_ms_p50", "ttft_ms_p95", "decode_tok_s_p50",
                "decode_tok_s_p95"):
        metrics["single_stream"][mid] = None
    for ln in spec["input_token_lengths"]:
        metrics["prefill"][str(ln)] = None
    return metrics


def collect(server_url: Optional[str], spec: Dict[str, Any],
            dry_run: bool = True) -> Dict[str, Any]:
    """Collect metrics.

    Real-card path: attach to the OpenAI-compatible server, run the warmup +
    steady window, the concurrency pool, and the stability watchdog. This
    wiring is the real-card follow-up; in dry-run the skeleton with None
    values is returned so the report pipeline is exercised end to end.
    """
    metrics = _empty_metrics(spec)
    metrics["_dry_run"] = dry_run
    metrics["_server_url"] = server_url or "N/A（dry-run）"
    return metrics


# ---------------------------------------------------------------------------
# Target evaluation
# ---------------------------------------------------------------------------

def _tier(value: Optional[float], tiers: Dict[str, float]) -> str:
    if value is None:
        return "N/A"
    if value >= tiers["challenge"]:
        return "challenge 达标"
    if value >= tiers["target"]:
        return "target 达标"
    if value >= tiers["minimum"]:
        return "minimum 达标"
    return "未达 minimum"


def evaluate_targets(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Judge decode tok/s against the three tiers. None -> N/A, never a guess."""
    raw = metrics.get("single_stream", {}).get("decode_tok_s_p50")
    value: Optional[float] = raw if isinstance(raw, (int, float)) else None
    tiers = TARGETS["decode_tok_s"]
    return {
        "metric": "decode_tok_s",
        "value": value,
        "unit": "tok/s",
        "tiers": tiers,
        "verdict": _tier(value, tiers),
        "note": "未实测则为 N/A；口径见 calibration",
    }


# ---------------------------------------------------------------------------
# Outputs: JSON, CSV (long table), MD summary
# ---------------------------------------------------------------------------

def _rows(spec: Dict[str, Any], metrics: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    ss = metrics.get("single_stream", {})
    for mid in ("ttft_ms_p50", "ttft_ms_p95", "decode_tok_s_p50",
                "decode_tok_s_p95"):
        rows.append({
            "section": "single_stream", "metric": mid, "concurrency": 1,
            "value": ss.get(mid), "unit": next(
                x["unit"] for x in METRIC_SCHEMA if x["id"] == mid),
            "target_tier": "", "verdict": "N/A" if ss.get(mid) is None else "",
            "note": "",
        })
    for ln, v in metrics.get("prefill", {}).items():
        rows.append({
            "section": "prefill", "metric": "prefill_tps", "concurrency": ln,
            "value": v, "unit": "tok/s", "target_tier": "",
            "verdict": "N/A" if v is None else "", "note": "",
        })
    for c, data in metrics.get("concurrency", {}).items():
        for mid, unit in (("concurrency_throughput_tok_s", "tok/s"),
                          ("concurrency_e2e_latency_ms_p50", "ms"),
                          ("concurrency_e2e_latency_ms_p95", "ms")):
            v = data.get(mid)
            rows.append({
                "section": "concurrency", "metric": mid, "concurrency": c,
                "value": v, "unit": unit, "target_tier": "",
                "verdict": "N/A" if v is None else "", "note": "",
            })
    mtp = metrics.get("mtp", {})
    rows.append({"section": "mtp", "metric": "mtp_accept_rate", "concurrency": 1,
                 "value": mtp.get("accept_rate"), "unit": "ratio",
                 "target_tier": "", "verdict": "N/A" if mtp.get("accept_rate") is None else "",
                 "note": ""})
    rows.append({"section": "mtp", "metric": "mtp_speedup", "concurrency": 1,
                 "value": mtp.get("speedup"), "unit": "x",
                 "target_tier": "", "verdict": "N/A" if mtp.get("speedup") is None else "",
                 "note": ""})
    stab = metrics.get("stability", {})
    for mid, unit in (("stability_duration_s", "s"), ("oom_count", "count"),
                      ("worker_restarts", "count"), ("orphan_workers", "count"),
                      ("deadlock_flag", "bool"), ("error_count", "count")):
        v = stab.get(mid)
        rows.append({"section": "stability", "metric": mid, "concurrency": 1,
                     "value": v, "unit": unit, "target_tier": "",
                     "verdict": "N/A" if v is None else "", "note": ""})
    svc = metrics.get("service", {})
    for mid in ("models_endpoint_200", "sse_ok"):
        v = svc.get(mid)
        rows.append({"section": "service", "metric": mid, "concurrency": 1,
                     "value": v, "unit": "bool", "target_tier": "",
                     "verdict": "N/A" if v is None else "", "note": ""})
    return rows


def write_outputs(spec: Dict[str, Any], metrics: Dict[str, Any],
                  report_dir: Path, stamp: str) -> Dict[str, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    targets = evaluate_targets(metrics)

    payload = {"spec": spec, "targets": targets, "metrics": metrics}
    json_path = report_dir / f"perf-{stamp}.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    rows = _rows(spec, metrics)
    csv_path = report_dir / f"perf-{stamp}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["section", "metric", "concurrency",
                                          "value", "unit", "target_tier",
                                          "verdict", "note"])
        w.writeheader()
        w.writerows(rows)

    md_path = report_dir / f"perf-{stamp}.md"
    lines: List[str] = []
    lines.append("# 性能采集报告")
    lines.append("")
    lines.append("## 固定口径")
    lines.append("")
    cal = spec
    lines.append(f"- 精度：`{cal['dtype']}`；TP=`{cal['tensor_parallel_size']}`；"
                 f"权重：`{cal['model_weights']}`")
    lines.append(f"- 输入长度：{cal['input_token_lengths']}；输出 tokens："
                 f"{cal['output_tokens']}")
    lines.append(f"- 预热：{cal['sampling']['warmup_runs']} 次；"
                 f"冷启动单独记录；稳态窗口：{cal['sampling']['steady_window']}")
    lines.append(f"- 并发档位：{cal['concurrency_levels']}；"
                 f"稳定性时长：{cal['stability_duration_s']}s")
    lines.append(f"- 可比性：{cal['comparability_note']}")
    lines.append("")

    lines.append("## 三档目标判定（Decode tok/s，单用户稳态）")
    lines.append("")
    lines.append("| 指标 | 实测 | minimum | target | challenge | 判定 |")
    lines.append("|---|---|---|---|---|---|")
    t = targets
    val = "N/A" if t["value"] is None else f"{t['value']:.2f}"
    lines.append(f"| decode_tok_s | {val} | {t['tiers']['minimum']} | "
                 f"{t['tiers']['target']} | {t['tiers']['challenge']} | "
                 f"{t['verdict']} |")
    lines.append("")

    lines.append("## 指标清单")
    lines.append("")
    lines.append("| 指标 | 单位 | 来源 | 阶段 | 结果 | 判定 |")
    lines.append("|---|---|---|---|---|---|")
    for row in rows:
        v = "N/A" if row["value"] is None else row["value"]
        lines.append(f"| {row['metric']} | {row['unit']} | - | "
                     f"{row['section']} | {v} | {row['verdict']} |")
    lines.append("")
    lines.append("> 未实测指标一律 N/A；dry-run 不产生任何性能数值。")
    md_path.write_text("\n".join(lines))

    return {"json": json_path, "csv": csv_path, "md": md_path}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="perf_collector",
                                 description="C07 performance collection")
    ap.add_argument("--repo", default=None)
    ap.add_argument("--reports-dir", default=None)
    ap.add_argument("--server-url", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    repo = Path(args.repo or os.environ.get("Q4MAIN", Path.home() / "q4main"))
    report_dir = Path(args.reports_dir) if args.reports_dir else \
        repo / "acceptance" / "reports" / "perf"
    model_dir = repo / "qwen4_vllm" / "model_qwen4_exp"
    spec = build_spec(model_dir if model_dir.is_dir() else None)
    metrics = collect(args.server_url, spec, dry_run=args.dry_run)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    paths = write_outputs(spec, metrics, report_dir, stamp)

    targets = evaluate_targets(metrics)
    print(f"[perf] verdict={targets['verdict']} value={targets['value']}")
    for k, p in paths.items():
        print(f"[perf] {k} {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
