# BENCHMARK — 统一性能基线、统计协议与证据索引

> 本文件是全仓性能数字的**唯一权威口径入口**（Single Source of Truth）。其他历史报告、分支 README 若与本文件不一致，以本文件为准并查看其历史快照标注。所有数据均为真实硬件实测；本次文档修订**未重新运行性能测试**，而是核对了仓库内脚本源码与原始 JSON。

## 1. 统一口径速览（截至 2026-12-26）

| 项目 | 数值 | 性质 |
| --- | --- | --- |
| 正式生产基线 | **127.683 TPS** · TPOT **7.832 ms/token** | 正式对外基线（BF16, TP2, MTP K=2, decode-only） |
| 窗口 5 同机基线 A1 / A2 | **127.381 / 127.377 TPS**（TPOT 7.850 / 7.851 ms） | A/B/A 同窗口对照基线（重启/测试窗口漂移约 ±0.3%，候选收益须与同窗 A1/A2 比） |
| 已验证候选 GEMV `mode=4` | **132.179 (B1) / 132.148 (B2) TPS**（TPOT 7.565 / 7.567 ms） | 已验证候选，未默认开启；较同窗基线 +4.798 / +4.771 TPS（均值 +4.787 TPS，+3.758%） |
| 含 TTFT 的端到端速度 `e2e_tps` | 基线约 **101.4–113.7 TPS**，候选约 **104.9–116.7 TPS**（逐行值，见第 3 节） | `n / (end - t0)`，含首 token 延迟；严禁与 decode-only `tps` 混用 |
| 研发目标 | **200 TPS**（5.000 ms/token） | **未达成**，当前不能作为交付承诺 |

## 2. 测试硬件、软件与负载配置

- **硬件**：2× 海光 HCU gfx936（各 65,520 MiB），TP2，双 NUMA 节点（HCU0↔NUMA0，HCU1↔NUMA1，NUMA 绑核开启）。
- **软件栈**：DTK 26.04（HIP 6.3.26113）、Python 3.10.22、PyTorch 2.10.0、vLLM `0.32.0+flagos`、vllm-plugin-FL `0.5.0.dev0+g4856534`、FlagGems `5.4.0`。
- **模型与精度**：Qwen4-35B-A3B BF16 权重（105.84 GiB，33 个 safetensors），FP32 GDN 状态，不使用 INT8/FP8 量化。
- **负载参数**：`n=256`（max_tokens=256）、`ignore_eos=true`、`temperature=0`、`seed=123`（Greedy）、单并发、`max_model_len=8192`。MTP K=2（生产快照配置）。

## 3. 精确统计协议（源码级核对）

压测脚本为 `bench_tpot_dist.py`：在仓库分支 `q4/tp2-single100-gdn-strided` 的 `release_snapshots/20261225/q4acc/bench_tpot_dist.py` 中留有快照；为便于直接审查，本次已将**字节一致的脚本副本**放入集成分支 `evidence/20261226_gemv_moe_p0/scripts/bench_tpot_dist.py`（可在 [此处查看](https://github.com/KK-SUPERstar/q4main/blob/q4/mono-runtime-v1-production-integration-20261226/evidence/20261226_gemv_moe_p0/scripts/bench_tpot_dist.py)）。

### 3.1 行结构：`tps_median` 为什么不是 4 个显示数的普通中位数？

脚本 `main()` 核心代码原文如下：

```python
prompts = PROMPTS  # 默认 3 个 prompt:
# ["The first ten prime numbers are", "The history of artificial intelligence began", "中国的首都是"]
# 若指定 --prompts，则为 JSON 中的 prompt 列表（窗口 5 使用默认 3 prompt）
rows = [run(p, a.n) for p in prompts]
rows.append(run(prompts[0], a.n))   # 末尾追加 1 行 prompt[0] 的重复运行，专用于 repeat_exact
...
"tps_median": round(statistics.median(r["tps"] for r in rows[:-1]), 3),
"tpot_mean_median": round(statistics.median(r["tpot_mean_ms"] for r in rows[:-1]), 3),
"repeat_exact": rows[0]["tokens"] == rows[-1]["tokens"],
```

结论（基于脚本源码与原始 JSON 双重核对）：

1. 每次测试实际产生 **4 行（`n_rows=4`）**：**Row 0–2 是 3 个正式 prompt 的测量行**，**Row 3（最后一行）是对 Row 0 同一 prompt 的复现校验行**，不参与 `tps_median` / `tpot_mean_median` 计算。
2. `tps_median` 是**前 3 行正式测量值的数学中位数**（`statistics.median`，奇数个样本取正中间值）——**既不是下中位数（lower median），也不是 4 行普通中位数**。
3. 以窗口 5 A1 为例：4 行 `tps` 为 `[145.181, 127.381, 120.622, 145.622]`。若误把这 4 个数取普通中位数会得到 **136.281**；而实际协议是对 `rows[:-1] = [145.181, 127.381, 120.622]` 取中位数，正好等于 **127.381**，与脚本输出和 summary 完全一致。
4. `w5_summary.json` 中的 `tps_rows` 字段由 `summarize_w5.py` 直接导出 `[r["tps"] for r in b["rows"]]`，因此**包含末尾第 4 行 repeat 行**（所以第 1 个数 ~150 与第 4 个数 ~151 接近、事件数都是 106——它们是同一 prompt 的首次与复现运行，**不是 4 种不同负载的周期波动**）。
5. 压测前还会先执行一次非计时 warmup：`run("The capital of France is", 8)`（可用 `--skip-warmup` 跳过）。

### 3.2 指标字段精确定义

从 `measure()` 源码核对，设首个输出 token 到达时的累计 token 数为 `cum[0]`，首 token 到达时间为 `ts[0]`，末 token 到达时间为 `ts[-1]`，请求总耗时为 `end - t0`：

- **首 token 延迟 TTFT**：`ttft_ms = 1000 * (ts[0] - t0)`。
- **decode-only 吞吐量 `tps`（本仓头条 TPS 口径）**：`tps = (n - cum[0]) / (wall_ms / 1000)`，其中 `wall_ms = 1000 * (ts[-1] - ts[0])`。**不含 TTFT**，只统计第一个 token 之后的输出 token 速率。
- **含 TTFT 端到端吞吐量 `e2e_tps`**：`e2e_tps = n / (end - t0)`。企业对外沟通若提“端到端生成速度”，应使用此指标并单独注明。
- **`tpot_mean_ms`（报告中的 `tpot_mean_median`）**：`tpot_mean_ms = wall_ms / decode_n`（`decode_n = n - cum[0]`）。这是**按输出 token 摊薄后的平均每 token decode 时间（ms/token）**，由于 MTP 每次事件产出约 2.1 个 token，它不是“单次模型 forward/step 的事件间隔”（后者约为 `wall_ms / (len(ts)-1)`，对应 16–17 ms/event）。
- **`pertok_p50_ms` / `pertok_p95_ms`**：将每个 SSE 事件间隔 `gap_ms` 除以本次新 token 数 `k` 摊到该批每个 token 上后计算的分布分位数（代码内采用最近秩插值 `pct` 而非线性插值）。`pertok_p50_worst` 取 `rows[:-1]` 中的最大值（worst across rows）。
- **`performance_pass`（纯速度门禁，不含数值正确性！）**：同时满足
  - 最慢的 128-token 窗口耗时 `slowest < 1.28 s`；
  - 端到端耗时 `e2e_s < n * 0.010`；
  - decode 窗口耗时 `wall_ms < decode_n * 10`。
  **因此 `performance_pass=true` 绝不等于 `reference_exact=true`**；反之历史测试中 `performance_pass=false` 也只是速度未达上述绝对阈值，不一定表示算错。
- **正确性门禁**：
  - `reference_exact=true`：所有行的 token 序列与 `--reference` 指定冻结参考完全一致（`--strict` 强制要求提供 `--reference` 并在失败时非零退出）。
  - `repeat_exact=true`：`rows[0]` 与末尾追加的 `rows[-1]` token 序列完全一致。

### 3.3 窗口 5 GEMV `mode=4` A/B/A 逐行明细（含原始 JSON 链接）

原始文件（均已同步至 GitHub 集成分支 `q4/mono-runtime-v1-production-integration-20261226`）：

- [A1 基线 JSON](https://github.com/KK-SUPERstar/q4main/blob/q4/mono-runtime-v1-production-integration-20261226/evidence/20261226_gemv_moe_p0/results/A1_baseline_frozen_256.json)
- [B1 候选 JSON](https://github.com/KK-SUPERstar/q4main/blob/q4/mono-runtime-v1-production-integration-20261226/evidence/20261226_gemv_moe_p0/results/full_w5/cand_B1.json)
- [B2 候选 JSON](https://github.com/KK-SUPERstar/q4main/blob/q4/mono-runtime-v1-production-integration-20261226/evidence/20261226_gemv_moe_p0/results/full_w5/cand_B2.json)
- [A2 恢复基线 JSON](https://github.com/KK-SUPERstar/q4main/blob/q4/mono-runtime-v1-production-integration-20261226/evidence/20261226_gemv_moe_p0/results/post_w5_base_A2.json)
- 对照汇总（集成分支目录 `evidence/20261226_gemv_moe_p0/results/`）：`ROW_BY_ROW_COMPARISON.json`、`w5_summary.json`、`r3_choice.json`。目录入口：[evidence/20261226_gemv_moe_p0](https://github.com/KK-SUPERstar/q4main/tree/q4/mono-runtime-v1-production-integration-20261226/evidence/20261226_gemv_moe_p0)。

| 运行 | Row 0 TPS | Row 1 TPS | Row 2 TPS | Row 3 (repeat 行) TPS | 前三行中位 `tps_median` | `tpot_mean_median` (ms/token) | `reference_exact` / `repeat_exact` |
|---|---:|---:|---:|---:|---:|---:|---|
| A1 冻结基线 | 145.181 | 127.381 | 120.622 | 145.622 | **127.381** | 7.850 | true / true |
| A_pre 窗前基线 | 144.972 | 127.343 | 120.516 | 145.415 | 127.343 | 7.853 | true / true |
| B1 候选 mode=4 | 150.602 | 132.179 | 125.193 | 150.987 | **132.179** | 7.565 | true / true |
| B2 候选 mode=4 | 150.976 | 132.148 | 125.174 | 151.071 | **132.148** | 7.567 | true / true |
| A2 恢复基线 | 144.532 | 127.377 | 120.582 | 145.525 | **127.377** | 7.851 | true / true |

逐行 decode wall 对比（`ROW_BY_ROW_COMPARISON.json` 原始值，**每行四个测试的事件数完全相等**）：

| Row | events (A1/A2/B1/B2) | decode_wall A1 / A2 (ms) | decode_wall B1 / B2 (ms) | 候选均值 − 基线均值 (ms) | 每事件净变化 (ms/event) |
|---|---|---|---|---:|---:|
| 0 | 106 / 106 / 106 / 106 | 1756.43 / 1764.31 | 1693.21 / 1689.01 | **-69.26** | -0.6534 |
| 1 | 121 / 121 / 121 / 121 | 2001.87 / 2001.93 | 1929.20 / 1929.66 | **-72.47** | -0.5989 |
| 2 | 128 / 128 / 128 / 128 | 2114.03 / 2114.75 | 2036.85 / 2037.17 | **-77.38** | -0.6045 |
| 3 (repeat) | 106 / 106 / 106 / 106 | 1751.10 / 1752.27 | 1688.89 / 1687.95 | **-63.26** | -0.5968 |

结论：收益发生在**事件数完全一致**的前提下，且不是 MTP 接受率变化换来（Row 0/2/3 每事件 token 数一致，Row 1 四行也同为 121 个事件）。候选 `mode=4` 仅改变寄存器预载批量化（`uint4` `CW=2/1` 预载），保持 `plan_split`/`kper`、FP32 累加顺序和 warp shuffle 树不变，故全形状 `M<=4` 受支持 `rs` 下 0 bit 差异，其他形状回落原内核。

### 3.4 GEMV mode=4 复现与临时开关

- 构建（在 gfx936 环境）：`runtime/gemv_opt/build_gemv_opt.sh`（`hipcc -O3 --offload-arch=gfx936 -shared -fPIC -std=c++17`），产出 `libgemv_opt_r3.so`（631,408 B，SHA256 `e19cc237cf0081aab2a7f88d6591ab9f4fa08897ba223e9d310afd08a0c702c4`；二进制不入 git）。
- 临时环境变量启用（不修改生产 `.so`）：`Q4_GEMV_SPLITK_SO=<路径>/libgemv_opt_r3.so`、`Q4_GEMV_OPT_MODE=4`、`Q4_GEMV_SPLITK_FUSED=1`、`Q4_GEMV_SPLITK_CG=1`。
- 复现窗口脚本：`evidence/20261226_gemv_moe_p0/scripts/run_window5.sh`（内置 `EXIT trap` 自动恢复基线生产服务并复测，含启动/收尾路径中的机器特定路径，跨机器复现需按环境调整路径）。
- 压测命令形式：`Q4_PORT=<端口> python evidence/20261226_gemv_moe_p0/scripts/bench_tpot_dist.py --tag <name> --n 256 --strict --reference <基线JSON> --out <输出.json>`（脚本默认请求 `http://127.0.0.1:${Q4_PORT:-8101}/v1/completions`）。

## 4. Mono Runtime 独立 Graph 测试 vs 完整模型端到端指标

- **独立 40 层 Runtime 测试**（tag `v0.1.0-rc.1` Release 正文口径）：30 GDN + 10 QSA、BF16、TP2 双卡，多 Graph 切换与 100 步 lockstep 压力通过；**40 层 Graph RCCL 12.46 ms/step → Host AR 11.68 ms/step，净回收约 0.78 ms/step（0.7775 ms）**，输出与 RCCL 参考逐位一致（`neq=0`）。
  - 该 12.46 / 11.68 ms 是**独立 Runtime 测试特定工作负载下的 Graph 步时间**（不是完整模型含 embedding/head/sampler 的生产 token TPOT），且 **0.7775 ms 是节省量**。
- **完整模型 Mono 接入候选**（截至 12-26）：
  - 完整模型 Layer Entry moe-only + Host AR：A/B/A 净收益约 **+0.8%**（有限），默认关闭。
  - Gate-1 attn HC 融合：`exact` 一致性失败，已冻结禁用。
  - Host AR：两轮成绩波动，收益稳定性未定论；超时守护需显式开启。

## 5. Target Trace 性能账本（剖析口径，非无插桩基准速度）

下表来自 Host AR 候选最新 Trace 的**剖析事件归因**（总计 **14.11 ms/event**，统计窗口为带事件的 trace 区间，**不等同于无插桩 decode TPOT 7.85 ms/token**）：

| 模块 | 耗时 (ms/event) | 占比 | 说明 |
|---|---:|---:|---|
| MoE Fused | 5.54 | 39.3% | 约 39 层 × 均 142 µs/层；小 M 访存受限为主 |
| Dense GEMV | 3.48 | 24.7% | 209 次调用，平均约 16.65 µs/次；平均减少 5 µs 理论上可省约 1.045 ms |
| HC / memcpy / 其他 | 1.87 | 13.3% | 元素/拷贝与中间处理 |
| QSA + GDN | 1.59 | 11.3% | 注意力与线性注意力主路径 |
| RCCL | 0.94 | 6.7% | 通信（部分被重叠/掩盖） |
| Host AR | 0.69 | 4.9% | 通信候选路径（存在波动） |

MoE 与 Dense GEMV 合计 **9.02 ms（63.9%）**，是冲击 200 TPS 的主战场。MoE 消融中破坏 `uint4` 合并访存以消除 shuffle 的方案使 M=3 从 148.60 µs/层退化至 182.0 µs/层，已列为明确死路（详见分支 `evidence/20261226_gemv_moe_p0/REPORT.md` 第 4 节）。

## 6. 不同性能口径的边界（单路 decode / 端到端 / 并发 / 长上下文）

- **单路 decode TPS（127.683 / 132.179）**：`max_model_len=8192`、`n=256`、Greedy、单并发、不含 TTFT、包含 MTP 接受收益。禁止乘以 TP 卡数。
- **含 TTFT 端到端 TPS（`e2e_tps`）**：同配置下约 101–117 TPS（首 token 延迟在该 n=256 测试中占明显比重；历史 12-20 报告 TTFT 首行存在长尾，中位约 562 ms）。
- **多并发吞吐**：本基线**不代表多并发吞吐**。为保证 token 级严格一致，当前生产配置强制 `--max-num-seqs 1`（多余请求排队），因此并发用户增加主要体现为排队时间增长而非线性吞吐提升。并发 near-tie 差异历史见 [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md)。
- **长上下文**：基线验证于 8192 上下文窗口内的 256-token 生成负载；超长上下文（如 32K+）的 TTFT、KV cache 压力与吞吐未在当前基线中验收。
