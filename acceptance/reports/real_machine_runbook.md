# 真机窗口操作手册（gfx936 双卡 TP2 准入验收）

- 日期：2026-12-10
- 适用：未来授权的真机 DCU 窗口；本轮（脚本编写 + dry-run）不申请卡、
  不加载权重、不提交 GPU 作业。
- 入口：`acceptance/tools/g_gate/run_g_gate.sh`（G0-G9 一键门禁）；
  性能采集：`acceptance/tools/g_gate/run_perf.sh`（C07）。
- 配套：`gem5_mgpusim_assessment.md`（模拟器适用性）、`../tools/g_gate/`
  脚本与测试。

## 1. 角色与节点类别

| 类别 | 节点 | 职责 |
|---|---|---|
| A | 登录 / 编译节点 | 代码、环境、依赖、权重核查；dry-run 与脚本语法检查 |
| B | CPU 计算节点 | 纯 CPU 阶段（G0/G7）、报告与证据落盘、watchdog 验证 |
| C | DCU 真机节点 | 可见双卡，执行 G1-G6、G8、G9 及并发/稳定性/MTP 采集 |

## 2. 前置条件清单（17 项，逐项对应节点）

| # | 前置条件 | 节点 | 核验方式 / 通过标准 |
|---|---|---|---|
| 1 | 仓库可读、HEAD 明确、工作区干净 | A | `git rev-parse --short HEAD` 记录；`git status --short` 无未预期改动；不 reset/checkout 丢改动 |
| 2 | DTK 环境可激活 | A | `source tools/activate_q4env.sh`；`Q4DTK/env.sh`、`hipcc --version` 可用 |
| 3 | 固定解释器与 venv 依赖 | A | `$Q4PY` 可执行；site-packages 含 `torch`、`vllm` |
| 4 | 算子库齐备 | A | `release/lib_gfx936/` 三个 `.so` 存在，符号可解析（G2 复核） |
| 5 | 模型权重完整 | A | `config.json` 存在、文件数与体量符合预期（~106 GiB）；**checksum/模型名人工核对** |
| 6 | RCCL 库与通信环境 | A | RCCL 库定位成功；`HSA_FORCE_FINE_GRAIN_PCIE=1` 已写入服务环境 |
| 7 | 端口与共享文件系统 | A/B | 服务端口（默认 8001）空闲；报告/证据/trace 目录可写且跨节点共享 |
| 8 | CPU 阶段可导入运行 | B | `$Q4PY -c "import acceptance.g0g9.runner"` 成功；G0/G7 可在 CPU 节点执行 |
| 9 | 磁盘空间充足 | B | 报告、证据、worker trace、server 日志有足够余量；不会写满系统盘 |
| 10 | 时间同步 | B | 节点 NTP 同步，日志时间可跨节点对齐 |
| 11 | 进程回收 / watchdog | B | spawn 出的 worker 可被清理；残留进程、死锁有检测与上报路径 |
| 12 | 双卡身份一致 | C | 双来源一致报告 `gfx936`；两卡同型号、VRAM 一致；卡数 ≥2（TP2） |
| 13 | 驱动 / HSA 运行时匹配 | C | 无其他 foreign 进程占卡；`hsa`/hip 运行时版本与 DTK 匹配 |
| 14 | 显存余量满足门槛 | C | 每卡余量支撑 `gpu_memory_utilization=0.95`；**不允许压低利用率凑数** |
| 15 | 服务环境变量齐备 | C | `VLLM_WORKER_MULTIPROC_METHOD=spawn`、`QWEN4_MOE_FAST=1`、`QWEN4_MOE_TRITON=1`、`PYTHONFAULTHANDLER=1`、`HSA_FORCE_FINE_GRAIN_PCIE=1` |
| 16 | 真机计数器可用 | C | `rocprof`/`rocprofv2`/roctracer 可运行，计数与 trace 可落盘 |
| 17 | 服务链路可达 | C | 回环 OpenAI 兼容接口 `/v1/models` 返回 200，SSE 流式正常 |

## 3. 执行顺序与预期耗时

严格按 G0→G9 顺序；任一硬门禁触发即 FAIL 并中止，后续阶段标记 NOT_RUN。
补充子阶段（并发/稳定性/MTP）挂在 G9 之后，真机客户端落地后启用。

| 顺序 | 阶段 | 内容 | 节点 | 截止耗时（stage timeout） | 状态口径 |
|---|---|---|---|---|---|
| 1 | G0 | 工具链 / 解释器 / 算子库 / 数据完整性 | A/B | 240s | 已实现 |
| 2 | G1 | 双卡身份：架构、CU、显存、HIP/HSA、DTK、RCCL | C | 180s | 已实现 |
| 3 | G2 | dlopen 三个算子库并解析符号，probe 架构 | C | 180s | 已实现 |
| 4 | G3 | 四算子数值 vs CPU 参考（容差内） | C | 300s | 已实现 |
| 5 | G4 | 算子吞吐 / 有效带宽（设备事件计时） | C | 600s | 已实现 |
| 6 | G5 | 双卡 RCCL 集合通信（all_reduce/all_gather/barrier）正确性与带宽 | C | 240s | 已实现 |
| 7 | G6 | Worker 独立初始化：分布式环境 + TP2 组建链 | C | 300s | 已实现 |
| 8 | G7 | EngineCore 入口清单与 ZMQ IPC 往返 | B | 180s | 已实现 |
| 9 | G8 | TP2 完整模型加载 + 单层前向，输出有限、BF16 | C | 2600s | 已实现 |
| 10 | G9 | TP2 OpenAI 服务、文本生成、TTFT/TPOT/吞吐 | C | 3000s | 已实现 |
| 11 | G9-CONC | 并发 1/2/4/8/16：吞吐、e2e 延迟、TTFT | C | 1800s | **待真机验证**（客户端待落地） |
| 12 | G9-STAB | 连续 ~2h：OOM/重启/孤儿/死锁/错误计数 | C | 7500s | **待真机验证**（守护循环待落地） |
| 13 | G9-MTP | MTP 接受率与起草加速比 | C | 900s | **待真机验证**（采集待落地） |

跑法：

```bash
# CPU 节点 / 登录节点：编排与报告验证（不碰卡、不加载权重）
./acceptance/tools/g_gate/run_g_gate.sh --dry-run
./acceptance/tools/g_gate/run_perf.sh --dry-run

# 真机窗口（授权后）：全量门禁
./acceptance/tools/g_gate/run_g_gate.sh
# 性能采集（服务起来后）
./acceptance/tools/g_gate/run_perf.sh --server-url http://127.0.0.1:8001
```

## 4. 固定采集口径（对标必须同口径）

- 精度：**BF16**（QSA 在非 BF16 下直接抛错）；TP=2；相同权重目录。
- 输入长度：128 / 512 / 1024 tokens；输出：64 tokens。
- 采样：预热 3 次；首请求计入冷启动单独记录；稳态窗口取预热后 decode 段，
  延迟报 P50/P95。
- 并发档位：1 / 2 / 4 / 8 / 16；稳定性连续 ~2h。
- 对比基线：历史 vLLM 1.96 tok/s、Transformers 5.19 tok/s **测试条件
  不一致**，仅作背景，不并入同口径对比表。
- 目标档位（目标不是承诺）：单用户稳态 Decode **minimum 5.5 / target 10 /
  challenge 15 tok/s**；未实测一律 N/A，不填假数。

## 5. 硬门禁（触发即 FAIL 中止，不允许“跑完就算通过”）

1. **OOM**：任何阶段出现 out-of-memory / OOM / 显存分配失败。
2. **显存预算被压低**：`gpu_memory_utilization` 低于 0.90 门槛（标称 0.95），
   说明为凑容量自动降配，掩盖脏卡或 foreign 进程。
3. **静默 fallback**：切到参考实现 / 慢速路径 / CPU 参考 / triton fallback
   （原生算子未生效；MoE 参考实现约慢两个数量级）。
4. **精度退化**：输出非有限值（NaN/Inf）、数值超容差、精度显著退化。

判定细节见 `tools/g_gate/g_gate.py::evaluate_gate`；非硬失败（如单个算子
rel_err 略超容差）记录 FAIL 并继续采集，但总评仍为 FAIL。

## 6. 失败处置（保留现场，不反复申请）

1. **先保现场**：不删日志、不杀残留前先留证；证据目录
   `acceptance/evidence/<timestamp>-<stage>/`，含探针 JSON、snapshot、
   worker trace、`server.log`、rank 日志。
2. **记录台账**：Job ID、分区、节点、HEAD、开始/结束时间、sacct 状态；
   日志头部由脚本自动写入 `git rev-parse --short HEAD`。
3. **不重复投递**：pending 时 `squeue` 轮询；失败后先在 CPU 节点对照
   错误类定位，修复后再投，不连续占卡。
4. **已知错误类对照**：
   - Worker 静默死亡：查 `PYTHONFAULTHANDLER=1` 与 worker trace；
   - MoE 走参考实现：查 `QWEN4_MOE_FAST` / `QWEN4_MOE_TRITON` 环境变量；
   - RCCL 挂起：查 `HSA_FORCE_FINE_GRAIN_PCIE=1` 与双卡可见性；
   - 层输出非有限：G3 容差与 G8 `layer_finite` 对照；
   - 端口占用：换端口或清理残留进程，不复用被占端口。
5. 结束后 `sacct` 回读作业状态；报告 JSON/MD 与证据目录一并归档。

## 7. 数据落盘位置

| 内容 | 路径 |
|---|---|
| 门禁汇总报告（JSON/MD） | `acceptance/reports/g_gate/g_gate-<stamp>.{json,md}` |
| 单阶段结果 | `acceptance/reports/g_gate/stages/<stage>-<stamp>.json` |
| 性能采集（JSON/CSV/MD） | `acceptance/reports/perf/perf-<stamp>.{json,csv,md}` |
| 阶段证据 / trace / server 日志 | `acceptance/evidence/<timestamp>-<stage>/` |
| 断点状态 | `acceptance/state/checkpoint.json` |
| Slurm 日志 | `acceptance/reports/g_gate/slurm-<jobid>.log` |

## 8. 需人工确认的点

- 权重目录与 checksum、模型名与配置一致（条件 5）。
- 双卡型号/显存/架构一致，且为 gfx936（条件 12）。
- 服务日志确认走原生算子路径，无 fallback / 参考实现（门禁 3）。
- 精度确认为 BF16；层输出有限，无 NaN/Inf（门禁 4）。
- 2h 稳定性无 OOM、无 worker 重启、无孤儿进程、无死锁（G9-STAB）。
- 三档目标判定只依据同口径真机实测；N/A 项不得在汇报中写成达标。

## 9. 待真机项（本轮未落地，不得在报告中记为通过）

- G9-CONC：1/2/4/8/16 并发压测客户端（吞吐、e2e P50/P95、TTFT）。
- G9-STAB：2h 守护循环（OOM 计数、worker 重启、孤儿进程、死锁标记、错误计数）。
- G9-MTP：起草/接受 token 统计，接受率与加速比。
- C07 接入真机 rocprof/roctracer：利用率、显存、算子耗时、通信带宽计数。
- 真机窗口复跑 G8/G9，并与固定口径表对齐；历史背景值不并入对比。
