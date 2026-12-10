#!/usr/bin/env python3
"""B11 固定口径 benchmark 编排器。

本轮只写不跑（无卡、无权重）：``--dry-run`` 在 CPU 上跑通完整编排逻辑
（打印将要发出的请求、将采集的指标、将写出的报告字段），**不发真实请求**。

四项判据（Decode tok/s、TTFT P50/P95、Prefill 吞吐、显存峰值）在未实测时
一律写 ``N/A（未实测）``；内置反造假断言：指标缺失必须是 N/A，禁止填 0、
估算值或历史参考值。

真实卡片路径为待接入项；本脚本不加载权重、不申请 GPU/DCU。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# 允许直接作为脚本运行：把同目录加入导入路径
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from judge import load_dataset, score_dataset  # noqa: E402

NA_TOKEN_DEFAULT = "N/A（未实测）"


# ---------------------------------------------------------------------------
# 配置校验：缺项即非法
# ---------------------------------------------------------------------------

class ConfigError(ValueError):
    pass


REQUIRED_MODEL_KEYS = ("name", "layers", "hidden_size", "num_experts", "top_k",
                       "kv_heads", "head_dim", "vocab_size")
REQUIRED_CALIB_KEYS = ("dtype", "tensor_parallel_size", "input_token_lengths",
                       "output_tokens", "warmup_runs", "concurrency_levels",
                       "stability_duration_s", "sampling")
REQUIRED_SAMPLING_KEYS = ("temperature", "top_p", "max_new_tokens")


def _get(d: Dict[str, Any], path: List[str]) -> Any:
    cur: Any = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def validate_config(cfg: Dict[str, Any]) -> None:
    missing: List[str] = []
    for k in REQUIRED_MODEL_KEYS:
        if _get(cfg, ["model", k]) is None:
            missing.append(f"model.{k}")
    for k in REQUIRED_CALIB_KEYS:
        if _get(cfg, ["calibration", k]) is None:
            missing.append(f"calibration.{k}")
    for k in REQUIRED_SAMPLING_KEYS:
        if _get(cfg, ["calibration", "sampling", k]) is None:
            missing.append(f"calibration.sampling.{k}")
    if _get(cfg, ["targets", "decode_tok_s", "minimum"]) is None:
        missing.append("targets.decode_tok_s.minimum")
    if not cfg.get("criteria"):
        missing.append("criteria")
    calib = cfg.get("calibration", {})
    if calib.get("input_token_lengths") != [128, 512, 1024]:
        missing.append("calibration.input_token_lengths 口径须为 [128,512,1024]")
    if calib.get("concurrency_levels") != [1, 2, 4, 8, 16]:
        missing.append("calibration.concurrency_levels 口径须为 [1,2,4,8,16]")
    if missing:
        raise ConfigError(f"bench 配置非法，缺项/口径不符：{missing}")


def load_config(path: Path) -> Dict[str, Any]:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    validate_config(cfg)
    return cfg


# ---------------------------------------------------------------------------
# 编排计划
# ---------------------------------------------------------------------------

def build_capability_plan(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    plan: List[Dict[str, Any]] = []
    for rec in records:
        item: Dict[str, Any] = {
            "id": rec["id"],
            "category": rec["category"],
            "scoring": rec["scoring"],
            "max_new_tokens": rec.get("max_new_tokens", 64),
            "messages": rec.get("messages", [{"role": "user",
                                              "content": rec["prompt"]}]),
        }
        plan.append(item)
    return plan


def build_perf_plan(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    calib = cfg["calibration"]
    plan: List[Dict[str, Any]] = []
    for length in calib["input_token_lengths"]:
        for conc in calib["concurrency_levels"]:
            plan.append({
                "input_length": length,
                "concurrency": conc,
                "warmup_runs": calib["warmup_runs"],
                "cold_start_recorded_separately": True,
                "output_tokens": calib["output_tokens"],
                "sampling": calib["sampling"],
                "metrics_collected": ["ttft_p50", "ttft_p95", "decode_tok_s",
                                      "prefill_tps"],
            })
    plan.append({
        "phase": "stability",
        "duration_s": calib["stability_duration_s"],
        "metrics_collected": ["oom_count", "worker_restarts", "orphan_workers",
                              "deadlock_flag", "error_count", "vram_peak"],
    })
    return plan


def empty_metrics(cfg: Dict[str, Any]) -> Dict[str, Any]:
    lengths = cfg["calibration"]["input_token_lengths"]
    return {
        "decode_tok_s": None,
        "ttft_p50_p95": {"p50": None, "p95": None},
        "prefill_throughput": {str(ln): None for ln in lengths},
        "vram_peak": None,
        "_dry_run": True,
    }


# ---------------------------------------------------------------------------
# 反造假：缺失指标必须 N/A，禁止 0 / 估算 / 历史值占位
# ---------------------------------------------------------------------------

def na_or_value(value: Any, na_token: str) -> Any:
    # 合法指标值只能是 None（未实测）或数值；其余类型视为非法占位
    assert value is None or isinstance(value, (int, float)), \
        f"非法指标占位值：{value!r}（必须是数值或 None）"
    return na_token if value is None else value


def enforce_na(metrics: Dict[str, Any], na_token: str) -> Dict[str, Any]:
    """报告渲染前的强制断言：未实测项必须渲染为 N/A。"""
    rendered: Dict[str, Any] = {}
    for key, raw in metrics.items():
        if key.startswith("_"):
            continue
        if isinstance(raw, dict):
            rendered[key] = {k: na_or_value(v, na_token) for k, v in raw.items()}
            for k, v in raw.items():
                if v is None:
                    assert rendered[key][k] == na_token, \
                        f"{key}.{k} 缺失必须为 N/A"
        else:
            rendered[key] = na_or_value(raw, na_token)
            if raw is None:
                assert rendered[key] == na_token, f"{key} 缺失必须为 N/A"
    return rendered


# ---------------------------------------------------------------------------
# 报告输出（JSON + MD）
# ---------------------------------------------------------------------------

def _render_md(cfg: Dict[str, Any], records: List[Dict[str, Any]],
               metrics: Dict[str, Any], na_token: str) -> str:
    calib = cfg["calibration"]
    lines: List[str] = []
    lines.append("# B11 能力回归 + 固定口径 Benchmark 报告（dry-run 占位）")
    lines.append("")
    lines.append("> 本轮无卡、无权重；以下四项判据全部为 "
                 f"`{na_token}`，不产生任何性能数值。")
    lines.append("")

    # 数据集构成
    cats: Dict[str, int] = {}
    for r in records:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
    lines.append("## 1. 能力数据集构成")
    lines.append("")
    lines.append("| 类别 | 条目数 |")
    lines.append("|---|---|")
    for cat, n in sorted(cats.items()):
        lines.append(f"| `{cat}` | {n} |")
    lines.append(f"| **合计** | **{len(records)}** |")
    lines.append("")

    # 固定口径
    lines.append("## 2. 固定口径（已硬编码于 bench_config.json）")
    lines.append("")
    lines.append("| 口径项 | 值 | 状态 |")
    lines.append("|---|---|---|")
    lines.append(f"| 精度 dtype | `{calib['dtype']}` | 已硬编码 |")
    lines.append(f"| 张量并行 TP | `{calib['tensor_parallel_size']}` | 已硬编码 |")
    lines.append(f"| 输入长度 | {calib['input_token_lengths']} | 已硬编码 |")
    lines.append(f"| 输出 tokens | {calib['output_tokens']} | 已硬编码 |")
    lines.append(f"| 预热次数 | {calib['warmup_runs']} | 已硬编码 |")
    lines.append(f"| 冷启动策略 | {calib['cold_start_policy']} | 已硬编码 |")
    lines.append(f"| 并发档位 | {calib['concurrency_levels']} | 已硬编码 |")
    lines.append(f"| 稳定性时长 | {calib['stability_duration_s']} s | 已硬编码 |")
    lines.append(f"| 采样 temperature | {calib['sampling']['temperature']} | 已硬编码 |")
    lines.append("")

    # 四项判据
    lines.append("## 3. 四项判据当前状态")
    lines.append("")
    lines.append("| 判据 | 单位 | 实测值 | 状态 |")
    lines.append("|---|---|---|---|")
    crit_units = {c["id"]: c["unit"] for c in cfg["criteria"]}
    rendered = enforce_na(metrics, na_token)
    rows = [
        ("decode_tok_s", "Decode 吞吐", crit_units.get("decode_tok_s", "tok/s"),
         rendered["decode_tok_s"]),
        ("ttft_p50_p95", "TTFT P50 / P95", "ms",
         f"{rendered['ttft_p50_p95']['p50']} / {rendered['ttft_p50_p95']['p95']}"),
        ("prefill_throughput", "Prefill 吞吐（按输入长度）", "tok/s",
         "；".join(f"{k}={v}" for k, v in rendered["prefill_throughput"].items())),
        ("vram_peak", "显存峰值", crit_units.get("vram_peak", "GiB"),
         rendered["vram_peak"]),
    ]
    for cid, name, unit, val in rows:
        lines.append(f"| {name} | {unit} | {val} | {na_token} |")
    lines.append("")

    # 目标档位
    tiers = cfg["targets"]["decode_tok_s"]
    lines.append("## 4. Decode 目标档位（目标不是承诺）")
    lines.append("")
    lines.append("| minimum | target | challenge | 当前判定 |")
    lines.append("|---|---|---|---|")
    lines.append(f"| {tiers['minimum']} | {tiers['target']} | {tiers['challenge']} "
                 f"| {na_token} |")
    lines.append("")

    # 历史参考（条件不同，禁止并入同口径）
    hist = cfg["historical_reference"]
    lines.append("## 5. 历史参考（测试条件不同，禁止并入同口径对比）")
    lines.append("")
    lines.append(f"- vLLM：{hist['vllm_tok_s']} tok/s；"
                 f"Transformers：{hist['transformers_tok_s']} tok/s。")
    lines.append(f"- 说明：{hist['note']}")
    lines.append("")
    return "\n".join(lines)


def write_outputs(cfg: Dict[str, Any], records: List[Dict[str, Any]],
                  metrics: Dict[str, Any], report_dir: Path,
                  stamp: str) -> Dict[str, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    na_token = cfg["anti_fraud"]["na_token"]
    rendered = enforce_na(metrics, na_token)

    payload = {
        "schema_version": cfg["schema_version"],
        "dry_run": True,
        "config": cfg,
        "dataset": {"total": len(records),
                    "categories": sorted({r["category"] for r in records})},
        "metrics": rendered,
        "criteria": cfg["criteria"],
        "note": "未实测指标一律 N/A（未实测）；dry-run 不产生性能数值。",
    }
    json_path = report_dir / f"capability-benchmark-{stamp}.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                         encoding="utf-8")

    md_path = report_dir / f"capability-benchmark-{stamp}.md"
    md_path.write_text(_render_md(cfg, records, metrics, na_token),
                       encoding="utf-8")
    return {"json": json_path, "md": md_path}


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="run_bench",
                                 description="B11 fixed-calibration benchmark")
    ap.add_argument("--config", type=Path, default=SCRIPT_DIR / "bench_config.json")
    ap.add_argument("--dataset", type=Path)
    ap.add_argument("--reports-dir", type=Path)
    ap.add_argument("--server-url", default=None)
    ap.add_argument("--dry-run", action="store_true",
                    help="只跑编排与报告骨架，不发真实请求")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    na_token = cfg["anti_fraud"]["na_token"]

    repo_root = SCRIPT_DIR.parent.parent
    dataset_path = args.dataset or repo_root / cfg["dataset_path"]
    records = load_dataset(dataset_path)

    capability_plan = build_capability_plan(records)
    perf_plan = build_perf_plan(cfg)

    if args.dry_run:
        metrics = empty_metrics(cfg)
        print("[run_bench] dry-run：编排计划如下，不发送真实请求")
        print(f"[run_bench] 能力条目 {len(capability_plan)} 条；"
              f"性能扫描 {len(perf_plan)} 个计划单元")
        print("[run_bench] 将采集的判据：decode_tok_s / ttft_p50_p95 / "
              "prefill_throughput / vram_peak")
        for item in perf_plan:
            print(f"  - {item}")
    else:
        # 真机接入为待办项：本轮不实现真实客户端与采样器接线。
        raise NotImplementedError(
            "真机客户端 / 采样器接线为待接入项；当前仅支持 --dry-run。"
            "本轮不加载权重、不申请 GPU/DCU。")

    reports_dir = args.reports_dir or repo_root / cfg["report"]["dir"]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    paths = write_outputs(cfg, records, metrics, reports_dir, stamp)

    # 反造假复核：四项判据在 dry-run 下必须全部 N/A
    rendered = enforce_na(metrics, na_token)
    assert rendered["decode_tok_s"] == na_token
    assert rendered["ttft_p50_p95"]["p50"] == na_token
    assert rendered["ttft_p50_p95"]["p95"] == na_token
    assert all(v == na_token for v in rendered["prefill_throughput"].values())
    assert rendered["vram_peak"] == na_token

    # 能力打分占位：真机窗口填入输出后调用 judge.py
    summary = score_dataset(records, {})
    print(f"[run_bench] 能力集：total={summary['total']} "
          f"passed={summary['passed']} failed={summary['failed']} "
          f"pending={summary['pending']}（dry-run 无输出，全部待判定）")
    for k, p in paths.items():
        print(f"[run_bench] {k} {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
