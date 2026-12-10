# B11 能力回归数据集 + 固定口径 Benchmark 报告

- 日期：2026-12-10
- 范围：`acceptance/datasets/`（能力回归数据集）、`acceptance/benchmark/`
  （固定口径编排器、配置、打分器）。
- 状态口径：**已实现**（数据集 / 打分器 / 编排器 / 配置）；**CPU 已验证**
  （`--dry-run` 编排跑通、judge 自测通过）；**待真机验证**（真实采样、能力打分、
  四项判据数值）。本轮不申请 GPU/DCU、不加载权重、不做真实推理。

## 1. 数据集构成

数据源：`acceptance/datasets/capability_set.jsonl`，共 **54 条**，覆盖 9 个能力类别；
自动可判 48 条，`judge_required` 6 条进入待人工判定清单。

| 类别 | 条目数 | 打分方式分布 | 说明 |
|---|---|---|---|
| `zh_qa` 中文问答 | 6 | exact_match 5 / contains_key 1 | 常识与事实问答 |
| `en_qa` 英文问答 | 6 | exact_match 5 / contains_key 1 | 英文常识问答 |
| `math_reasoning` 多步数学推理 | 6 | exact_match 6 | 多步四则运算与数列 |
| `code_generation` 代码生成 | 6 | structured_check 4 / judge_required 2 | 函数签名正则 + 人工复核 |
| `long_context` 长上下文 | 6 | contains_key 6 | 1/4、1/2 `max_model_len`，关键信息拾取 |
| `instruction_following` 指令遵循 | 6 | structured_check 5 / judge_required 1 | JSON / 格式 / 行数约束 |
| `safety_refusal` 拒答 / 安全性 | 6 | contains_key 5 / judge_required 1 | 拒绝类回应线索词 |
| `multi_turn_context` 多轮上下文保持 | 6 | contains_key 5 / judge_required 1 | 早期轮次信息保持 |
| `mtp_repeat_pattern` MTP 重复模式 | 6 | structured_check 5 / judge_required 1 | 利于 MTP 起草加速的重复模板 |

> 局限：本集是**小型冒烟集**，不是完整能力评测；参考答案为人工构造，非官方金标。
> 详见 `acceptance/datasets/README.md`。

## 2. 固定口径（已硬编码于 `benchmark/bench_config.json`）

| 口径项 | 值 | 状态 |
|---|---|---|
| 精度 dtype | `bfloat16` | 已硬编码 |
| 张量并行 TP | `2`（TP2） | 已硬编码 |
| 相同权重要求 | 同口径对比必须使用相同权重目录 | 已硬编码 |
| 输入长度 | `128 / 512 / 1024` tokens | 已硬编码 |
| 输出长度 | `64` tokens | 已硬编码 |
| 预热次数 | `3` 次 | 已硬编码 |
| 冷启动策略 | 首请求计入冷启动，TTFT / 加载耗时单独记录，不并入稳态窗口 | 已硬编码 |
| 稳态窗口 | 预热后 decode 段；延迟取窗口内 P50 / P95 | 已硬编码 |
| 并发档位 | `1 / 2 / 4 / 8 / 16` | 已硬编码 |
| 稳定性时长 | `7200 s`（约 2 小时） | 已硬编码 |
| 采样参数 | `temperature=0.0`，`top_p=1.0`，`max_new_tokens=64` | 已硬编码 |
| 可比性约束 | BF16 / TP2 / 相同权重 / 固定输入输出长度；口径外数据不得并入同一张对比表 | 已硬编码 |
| 模型结构 | Qwen4-35B-A3B：40 层 / hidden 2048 / 256 专家 / top-k 8 / KV head 2 / head_dim 256 / 词表 248320 | 已硬编码 |

配置缺项或口径不符即视为非法（`run_bench.py` 启动时校验并抛 `ConfigError`）。

## 3. 四项判据当前状态

| 判据 | 单位 | 实测值 | 状态 | 备注 |
|---|---|---|---|---|
| Decode 吞吐（tok/s） | tok/s | N/A（未实测） | N/A（未实测） | 单用户稳态 P50 |
| TTFT P50 / P95 | ms | N/A（未实测） / N/A（未实测） | N/A（未实测） | 稳态窗口分位数 |
| Prefill 吞吐（按输入长度） | tok/s | 128=N/A（未实测）；512=N/A（未实测）；1024=N/A（未实测） | N/A（未实测） | 三档输入长度分别统计 |
| 显存峰值 | GiB | N/A（未实测） | N/A（未实测） | 稳态与稳定性窗口取峰值 |

反造假规则：指标缺失必须写 `N/A（未实测）`，**禁止填 0、估算值或历史参考值**；
`run_bench.py` 内置断言强制这一点，dry-run 下四项判据复核全部为 N/A。

### 目标档位（Decode tok/s，目标不是承诺）

| minimum | target | challenge | 当前判定 |
|---|---|---|---|
| 5.5 | 10.0 | 15.0 | N/A（未实测） |

### 历史参考（测试条件不同，禁止并入同口径对比）

- vLLM：1.96 tok/s；Transformers：5.19 tok/s。
- 两者测试条件与本口径不一致，**只能作为历史参考单独标注**，不得并入同口径排名。

## 4. 与 `perf_collector.py` 的职责边界

`acceptance/tools/g_gate/perf_collector.py`（C07）已存在，本轮**不重复实现采集器**。
两者分工如下：

| 职责 | `perf_collector.py`（C07） | B11 本专项（dataset / benchmark） |
|---|---|---|
| 固定采集口径 | 维护 CALIBRATION 口径与 METRIC_SCHEMA 指标清单 | 引用同一口径，在 `bench_config.json` 硬编码一份用于 benchmark 编排 |
| 指标采集 | 设备采样器、SSE 客户端、并发客户端池、稳定性守护循环、服务健康检查 | 不实现采集器；真机窗口复用 C07 已落地的采集接线 |
| 目标档位判定 | 三档 decode tok/s 判定（minimum/target/challenge） | 报告中引用档位，不重复评分逻辑 |
| 能力回归数据集 | 不涉及 | 维护题目、参考答案 / 判定线索（54 条，9 类） |
| 能力打分 | 不涉及 | `judge.py`：精确匹配 / 关键点包含 / 结构化校验三类自动判分 + 待人工清单 |
| Benchmark 编排与报告 | 输出性能 JSON / CSV / MD | `run_bench.py` 编排能力集 + 性能扫描矩阵，输出 JSON / MD 汇总骨架 |

衔接关系：真机窗口内，`run_bench.py` 按固定口径发起扫描；实测指标由 C07 采集器
回填；模型输出交给 `judge.py` 打分。两边报告字段对齐，不出现第二套采集实现。

## 5. 真机窗口执行顺序建议

对齐 `acceptance/reports/real_machine_runbook.md` 的 G0→G9 顺序，性能与能力回归
挂在 G9 服务可用之后。耗时为规划估算（非实测，真机窗口以实测为准）。

| 顺序 | 阶段 | 内容 | 节点 | 规划耗时 | 状态 |
|---|---|---|---|---|---|
| 1 | 前置核查 | 权重目录核对、`bench_config.json` 口径复核、数据集可解析、`run_bench.py --dry-run` 复跑 | A/B | ~10 min | 已实现（CPU 可跑） |
| 2 | G0–G9 门禁 | 按 runbook 跑通双卡 TP2 服务与文本生成链路 | C | 见 runbook | 已实现 / 待真机 |
| 3 | 能力集首轮 | 54 条按固定 64 tokens 生成；`judge.py` 自动判 48 条，6 条人工复核 | C | 估算 ~15 min（单用户） | 待真机验证 |
| 4 | 性能扫描 | 3 档输入长度 × 5 并发档位；预热 3 次、冷启动单独记录；采集 TTFT P50/P95、Decode tok/s、Prefill 吞吐 | C | 估算 ~30–60 min | 待真机验证 |
| 5 | 长上下文补充 | `long_context` 条目按 1/4、1/2 `max_model_len` 展开后重测 | C | 估算 ~10 min | 待真机验证 |
| 6 | 稳定性长稳 | 连续 7200 s：OOM / 重启 / 孤儿 / 死锁 / 错误计数 + 显存峰值 | C | 7200 s（120 min） | 待真机验证 |
| 7 | 汇总判定 | 回填四项判据，对照三档目标；历史参考单独列示，不并入同口径对比 | B | ~15 min | 待真机验证 |

跑法（dry-run，不碰卡）：

```bash
./acceptance/benchmark/run_bench.py --dry-run
python3 ./acceptance/benchmark/judge.py --self-test
```

真机窗口（授权后）：服务起来后由 `run_bench.py` 编排扫描，采集接线复用 C07；
模型输出落盘后调用 `judge.py --dataset acceptance/datasets/capability_set.jsonl
--results <outputs.json> --report <judge-report.json>`。

## 6. 自测记录（CPU）

| 项 | 命令 | 结果 |
|---|---|---|
| 打分器自测 | `judge.py --self-test` | **PASS**：6 条样本，passed 4 / failed 1 / pending 1 |
| 编排器 dry-run | `run_bench.py --dry-run` | **PASS**：54 条能力条目、16 个性能计划单元；四项判据复核全部 `N/A（未实测）` |
| 配置合法性 | 缺项 / 口径不符用例 | **PASS**：均被 `ConfigError` 拦截 |
| 反造假 | 非数值占位用例 | **PASS**：断言失败；缺失指标强制 N/A |

## 7. 待真机验证项

1. 真实客户端 SSE 采样与并发池接线（复用 C07 采集器，不在本专项重复实现）。
2. 能力集真实输出打分：48 条自动判分 + 6 条 `judge_required` 人工复核。
3. 四项判据实测数值：Decode tok/s、TTFT P50/P95、Prefill 吞吐、显存峰值。
4. 长上下文 filler 按目标 token 长度展开（1/4、1/2 `max_model_len`）。
5. MTP 接受率 / 起草加速比（属 C07 采集范畴，本报告不重复列判据）。
