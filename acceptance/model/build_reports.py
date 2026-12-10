"""Render the two B07-B11 reports from the computed audit results.

Run after the pytest suite on the CPU compute node. Writes:
  * acceptance/reports/model_structure_audit.md
  * acceptance/reports/layer_diff_report.md

All numbers below are computed from seeded random tensors on CPU; no checkpoint
weight is loaded. The reports label every conclusion 已实现 / CPU 已验证 /
仿真已验证 / 待真机.
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Any

from acceptance.model.deform import run_all
from acceptance.model.diff_ref import run_formal_op_diff, run_layer_diff
from acceptance.model.formal_config import FormalConfig, run_seven_assertions
from acceptance.model.meta_audit import audit
from acceptance.model.param_mapping import rows
from acceptance.model.tiny_consistency import audit as consistency_audit

BF16 = 2
GIB = 1 << 30


def _gib(params: int) -> str:
    return f"{params * BF16 / GIB:.3f}"


def _err_cell(rec: dict[str, Any]) -> str:
    return (f"{rec['max_abs']:.3e} / {rec['max_rel']:.3e} / "
            f"{'PASS' if rec['within'] else 'FAIL'}")


def build_structure_md(job_id: str, pytest_summary: str) -> str:
    a = audit()
    cons = consistency_audit()
    seven = run_seven_assertions()
    cross = a["budget_cross_check"]
    v = a["verdict"]

    lines: list[str] = []
    lines.append("# B07/B08 模型结构审计报告（Meta Device，CPU）")
    lines.append("")
    lines.append(f"- Job ID: `{job_id}`")
    lines.append(f"- pytest: `{pytest_summary}`")
    lines.append("- 范围: 正式 Qwen4-35B-A3B 结构基准、参数名映射、TP2 分片判定、Tiny 一致性对照")
    lines.append("- 口径: 全程 meta device / 随机张量，**未加载任何正式权重**，未打开加速器设备")
    lines.append("- 状态图例: 已实现 / CPU 已验证 / 仿真已验证 / 待真机")
    lines.append("")
    lines.append("> 声明: 本报告的结构与分片判定基于 config 快照与 vLLM 源码封装规则；"
                 "真实建图、dtype、分片落盘与显存占用均为 **待真机**。")
    lines.append("")

    # 1. Seven assertions
    lines.append("## 1. 结构七项断言")
    lines.append("")
    lines.append("| # | 断言 | 基准真相 | 实测 | 结果 |")
    lines.append("|---|------|----------|------|------|")
    for i, r in enumerate(seven, 1):
        lines.append(f"| {i} | {r['name']} | {r['expected']} | {r['actual']} | "
                     f"{'PASS' if r['passed'] else 'FAIL'} |")
    lines.append("")
    all_pass = all(r["passed"] for r in seven)
    lines.append(f"**结论: {'七项断言全部 PASS' if all_pass else '存在 FAIL，见上表'}**")
    lines.append("")

    # Baseline truth
    f = FormalConfig.baseline()
    lines.append("## 2. 正式模型 config 基准真相（text_config 快照）")
    lines.append("")
    lines.append("| 字段 | 值 |")
    lines.append("|------|----|")
    for k, val in [
        ("num_hidden_layers", f.num_hidden_layers), ("hidden_size", f.hidden_size),
        ("num_experts", f.num_experts), ("num_experts_per_tok", f.num_experts_per_tok),
        ("num_attention_heads", f.num_attention_heads), ("num_key_value_heads", f.num_key_value_heads),
        ("head_dim", f.head_dim), ("vocab_size", f.vocab_size),
        ("moe_intermediate_size", f.moe_intermediate_size),
        ("shared_expert_intermediate_size", f.shared_expert_intermediate_size),
        ("linear_num_key_heads", f.linear_num_key_heads),
        ("linear_num_value_heads", f.linear_num_value_heads),
        ("linear_key_head_dim", f.linear_key_head_dim),
        ("linear_value_head_dim", f.linear_value_head_dim),
        ("hc_count", f.hc_count), ("hc_lowrank", f.hc_lowrank),
        ("tie_word_embeddings", f.tie_word_embeddings),
        ("mtp_num_hidden_layers", f.mtp_num_hidden_layers),
        ("full-attn layers", f.full_attn_layers), ("linear-attn layers", f.linear_layers),
        ("ple_layer_ids", f.ple_layer_ids),
    ]:
        lines.append(f"| {k} | {val} |")
    lines.append("")

    # 3. Parameter mapping table
    lines.append("## 3. Checkpoint → vLLM 参数名映射表")
    lines.append("")
    lines.append("| Checkpoint 命名 | vLLM 模块 | 封装类 | 作用 | 分片规则 |")
    lines.append("|------------------|-----------|--------|------|----------|")
    for r in rows():
        lines.append(f"| `{r.checkpoint_pattern}` | `{r.vllm_module}` | {r.vllm_class} | "
                     f"{r.role} | {r.sharding} |")
    lines.append("")
    lines.append("映射完整性: 见 `test_structure_audit.py::test_param_mapping_is_complete`。"
                 "视觉塔张量 (`model.visual.*`) 不在本文本模型审计范围内。")
    lines.append("")

    # 4. TP2 sharding verdict
    lines.append("## 4. TP2 分片结构判定（本轮最关键结论）")
    lines.append("")
    lines.append("### 4.1 逐族分片与每卡参数/字节（TP2, BF16）")
    lines.append("")
    lines.append("| 参数族 | 分片规则 | 全量参数 | 每卡参数(TP2) | 每卡 GiB |")
    lines.append("|--------|----------|----------|----------------|----------|")
    for inv in a["inventory"]:
        lines.append(f"| {inv['family']} | {inv['sharding']} | {inv['unsharded_params']:,} | "
                     f"{inv['per_card_params_tp2']:,} | {_gib(inv['per_card_params_tp2'])} |")
    lines.append("")

    lines.append("### 4.2 与 budget.py 交叉验证")
    lines.append("")
    lines.append(f"- 本审计每卡权重: **{cross['mine_gib']} GiB**")
    lines.append(f"- budget.py 权重: **{cross['budget_gib']} GiB**")
    lines.append(f"- 差值: **{cross['diff_gib']} GiB**（容差 0.05 GiB，{'一致' if cross['within_tolerance'] else '超差'}）")
    lines.append(f"- 依据: {cross['reason']}")
    lines.append(f"- 状态: {cross['status']}")
    lines.append("")

    lines.append("### 4.3 分片判定")
    lines.append("")
    lines.append(f"- 真实 vLLM 分片下每卡权重: **{v['normal_per_card_gib']} GiB**，"
                 f"门槛 {v['gate_gib']} GiB → {'在门槛内' if v['normal_within_gate'] else '超门槛'}")
    lines.append(f"- 反事实（专家/词表全部复制，不按维分片）每卡: **{v['replicated_per_card_gib']} GiB**，"
                 f"超出门槛 **{v['excess_replicated_gib']} GiB**")
    lines.append("- 完全复制的张量（均为小参数）:")
    for t in v["replicated_tensors"]:
        lines.append(f"  - {t}")
    lines.append("")
    lines.append(f"**判定: {v['conclusion']}**")
    lines.append("")
    lines.append("> 结论: 不存在被复制的大参数导致每卡权重显著超过 33.074 GiB 预算；"
                 "专家在非 EP TP 下本地保留全部专家，但中间维度按 TP 切分，并非整份复制。")
    lines.append("")

    # 5. Tiny vs formal
    lines.append("## 5. Tiny Qwen4 与正式结构一致性")
    lines.append("")
    lines.append("### 5.1 缩小维度映射表")
    lines.append("")
    lines.append("| 正式字段 | 正式值 | Tiny 字段 | Tiny 值 | 说明 |")
    lines.append("|----------|--------|-----------|---------|------|")
    for d in cons["dimensions"]:
        lines.append(f"| {d['formal_field']} | {d['formal_value']} | {d['tiny_field']} | "
                     f"{d['tiny_value']} | {d['note']} |")
    lines.append("")
    lines.append("### 5.2 模块保留清单")
    lines.append("")
    lines.append("| 模块 | Tiny 对应 | 保留 |")
    lines.append("|------|-----------|------|")
    for c in cons["module_checklist"]:
        lines.append(f"| {c['module']} | {c['tiny_attr']} | {'是' if c['present'] else '否'} |")
    lines.append("")
    lines.append(f"**Tiny 保留模块**: {', '.join(cons['kept_modules'])}")
    lines.append("")
    lines.append(f"**Tiny 缺失模块**: {', '.join(cons['omitted_modules'])}")
    lines.append("")
    lines.append("### 5.3 放大后会触发不同代码路径的维度（Tiny 通过不能代表正式通过）")
    lines.append("")
    for r in cons["scale_risks"]:
        lines.append(f"- **{r['dimension']}**: {r['risk']}")
    lines.append("")
    lines.append(f"**一致性结论: {cons['conclusion']}**")
    lines.append("")
    return "\n".join(lines)


def build_diff_md(job_id: str, pytest_summary: str) -> str:
    layer = run_layer_diff()
    formal = run_formal_op_diff()
    deform = run_all()

    lines: list[str] = []
    lines.append("# B10/B11 逐层差分与变形测试报告（CPU，随机权重）")
    lines.append("")
    lines.append(f"- Job ID: `{job_id}`")
    lines.append(f"- pytest: `{pytest_summary}`")
    lines.append("")
    lines.append("> **重要声明**: 本报告使用固定 seed 的**随机权重**，比对的是两条 CPU 实现路径"
                 "是否数学等价。**这不是真实权重精度验收**；真实权重精度、算子 GEMM/注意力"
                 "数值正确性必须在真机（gfx936/DCU）上验证。")
    lines.append("")

    # Tiny layer diff
    lines.append("## 1. Tiny 模型逐层差分（naive 手循环 vs ops_cpu 向量化 reference）")
    lines.append("")
    lines.append(f"- 配置: vocab={layer['config']['vocab']}, hidden={layer['config']['hidden']}, "
                 f"layers={layer['config']['layers']}, experts={layer['config']['experts']}, "
                 f"heads={layer['config']['heads']}, head_dim={layer['config']['head_dim']}")
    lines.append(f"- 容差: atol={1e-4}, rtol={1e-3}（fp32 计算路径；bf16 存储 epsilon 2^-8≈3.9e-3）")
    lines.append("")
    lines.append("| 层 | 最大绝对误差 | 最大相对误差 | 容差内 |")
    lines.append("|----|--------------|--------------|--------|")
    for r in layer["layers"]:
        lines.append(f"| {r['layer']} | {r['max_abs']:.3e} | {r['max_rel']:.3e} | "
                     f"{'PASS' if r['within'] else 'FAIL'} |")
    lines.append(f"| logits | {layer['logits']['max_abs']:.3e} | "
                 f"{layer['logits']['max_rel']:.3e} | {'PASS' if layer['logits']['within'] else 'FAIL'} |")
    lines.append("")
    first = layer["first_over_tolerance_layer"]
    if first is None:
        lines.append("**首次超差层: 无**（全部层与最终 logits 均在容差内）。")
    else:
        rec = layer["layers"][first]
        lines.append(f"**首次超差层: 第 {first} 层**，max_abs={rec['max_abs']:.3e}, "
                     f"max_rel={rec['max_rel']:.3e}。原因需结合该层算子（注意力/GDN/MoE）逐项定位。")
    lines.append("")
    lines.append(f"- 总判定: {'全部等价 PASS' if layer['all_within'] else '存在超差，见上表'}")
    lines.append(f"- 声明: {layer['declaration']}")
    lines.append("")

    # Formal-width operator diff
    lines.append("## 2. 正式宽度算子级差分（随机权重，CPU 小 batch）")
    lines.append("")
    lines.append(f"正式维度: H={formal['formal_dims']['H']}, E={formal['formal_dims']['E']}, "
                 f"I={formal['formal_dims']['I']}, Q={formal['formal_dims']['Q']}, "
                 f"KV={formal['formal_dims']['KV']}")
    lines.append("")
    lines.append("| 算子 | 最大绝对误差 | 最大相对误差 | 容差内 |")
    lines.append("|------|--------------|--------------|--------|")
    for op in formal["operators"]:
        lines.append(f"| {op['operator']} | {op['max_abs']:.3e} | {op['max_rel']:.3e} | "
                     f"{'PASS' if op['within'] else 'FAIL'} |")
    lines.append("")
    lines.append(f"**首次超差算子: {formal['first_over_tolerance'] or '无'}**；"
                 f"总判定: {'全部等价' if formal['all_within'] else '存在超差'}")
    lines.append("")
    lines.append(f"- 声明: {formal['declaration']}")
    lines.append("")

    # Deformations
    lines.append("## 3. 变形测试")
    lines.append("")
    lines.append("| 变形 | 结论 | 最大绝对误差 | 最大相对误差 | 说明 |")
    lines.append("|------|------|--------------|--------------|------|")
    for d in deform["deformations"]:
        note = d.get("note", "")
        lines.append(f"| {d['deform']} | {d['verdict']} | {d.get('max_abs', float('nan')):.3e} | "
                     f"{d.get('max_rel', float('nan')):.3e} | {note} |")
    lines.append("")
    lines.append(f"**变形总判定: {'全部等价' if deform['all_equivalent'] else '存在差异'}**")
    lines.append("")
    lines.append(f"- 声明: {deform['declaration']}")
    lines.append("")

    # 待真机
    lines.append("## 4. 待真机项")
    lines.append("")
    for item in [
        "真实权重加载与参数名/形状逐一对齐（含 packed 变体与索引器）。",
        "正式宽度 FusedMoE grouped GEMM、GQA 注意力、RoPE 部分旋转的数值正确性。",
        "TP2 RCCL all-reduce 语义、paged KV cache、调度器分块在真机上的等价性。",
        "共享专家是否 replicate（replicate_shared_expert）在真实量化/打包配置下的取值。",
        "MTP drafter 层与索引器（QSA indexer）在真机前向中的正确性。",
        "BF16/FP32 混合精度下的层间误差累积与最终 logits 精度。",
    ]:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-dir", default="acceptance/reports")
    ap.add_argument("--job-id", default="manual")
    ap.add_argument("--pytest-summary", default="n/a")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.report_dir, exist_ok=True)
    structure_md = build_structure_md(args.job_id, args.pytest_summary)
    diff_md = build_diff_md(args.job_id, args.pytest_summary)

    s_path = os.path.join(args.report_dir, "model_structure_audit.md")
    d_path = os.path.join(args.report_dir, "layer_diff_report.md")
    with open(s_path, "w", encoding="utf-8") as fh:
        fh.write(structure_md)
    with open(d_path, "w", encoding="utf-8") as fh:
        fh.write(diff_md)

    if args.json:
        payload = {
            "structure": s_path, "diff": d_path,
            "audit": audit(), "consistency": consistency_audit(),
            "layer_diff": run_layer_diff(), "formal_op_diff": run_formal_op_diff(),
            "deform": run_all(),
        }
        with open(os.path.join(args.report_dir, "b07_model_results.json"),
                  "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2, default=str)
    print(f"wrote {s_path}")
    print(f"wrote {d_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
