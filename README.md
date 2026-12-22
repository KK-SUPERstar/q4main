# Qwen4-35B-A3B · 海光 DCU 推理优化（q4main）

面向海光 DCU 的 BF16 TP2 推理研发工程，覆盖 vLLM/FlagOS 生产调用链、HIP 算子、运行时控制、图捕获、数值验证、性能建模与部署验收。不是模型权重仓库，也不是通用开箱即用推理镜像。

## 项目目标与边界

- 主目标：gfx936 双卡、单请求生成 ≥100 tok/s；挑战 200 tok/s（目标而非承诺）。
- BF16 权重、FP32 GDN 状态；TP2 两卡协同同一个请求，不把单卡/双卡吞吐相乘；不将草稿 token 计入有效输出。
- gfx906/gfx928/gfx936 的源码与编译产物按架构区分，不能把某一架构的验证结论直接迁移到另一架构。
- 任务状态以 [唯一研发台账](docs/MASTER_TASK_LEDGER.md) 为准；[历史阶段实测](docs/TP2_DECODE_20261213.md) 与仿真预测分开。早期报告不是当前性能上限。未复核的外部结果不计作本仓实测。

## 文档入口

| 主题 | 文档 |
|---|---|
| 接手顺序、规则 | [交接总入口](docs/HANDOVER_MASTER.md)、[AGENTS](AGENTS.md) |
| 研发状态 | [唯一台账](docs/MASTER_TASK_LEDGER.md)、[需求追踪](docs/REQ_TRACE_MATRIX.md) |
| 技术方案 | [架构优化方案](docs/ARCH_OPT_PLAN_v2.md)、[内核映射](docs/KERNEL_MAPPING.md)、[调度研究](docs/DISPATCH_ARCH_RESEARCH.md) |
| 运行环境 | [ABI 冻结](docs/ABI_FREEZE.md)、[硬件矩阵](docs/HARDWARE_MATRIX.md) |
| 正确性与验收 | [BF16 验收](docs/BF16_ACCEPTANCE.md)、[证据边界](docs/EVIDENCE_BOUNDARY.md)、[验收说明](docs/ACCEPTANCE.md) |
| 真机部署 | [真机 Runbook](docs/REAL_MACHINE_RUNBOOK.md)、[打包说明](packaging/README.md)、[发布清单](packaging/MANIFEST.md) |
| 运行时 | [Runtime Controller](docs/RUNTIME_CONTROLLER.md) |

## 目录

- ops/：HIP/C++ 算子与不同架构的实现和记录。
- production_overlay/：生产框架接入覆盖层；runtime/：运行时控制及测试。
- tools/：环境激活、编译、预检、控制和性能验证。
- acceptance/、tests/：数学、CPU、离线及真机验收。
- packaging/、release/：发布脚本、清单和产物指纹；外部依赖按发布说明准备。
- docs/：设计、台账、历史实测和证据。

## 开发与复现

先读 AGENTS.md 和交接文档，核对当前 commit、DTK、Python/vLLM/FlagOS、驱动和目标架构。CPU-only 环境按交接说明激活：

```bash
source tools/activate_q4env.sh
source tools/activate_q4math.sh
```

真实服务启动入口为 tools/serve_tp2_decode.sh，发布入口为 packaging/scripts/start.sh。仅在获得硬件使用授权、核对权重/库指纹与环境后执行，详见 Runbook；不能假定仓库自带全部权重、依赖或二进制。

## 验收口径

记录模型、精度、架构、卡数、commit、并发、上下文、采样/MTP 配置、TTFT、TPOT、有效生成速度、错误与输出一致性。区分 CPU 通过、离线编译、仿真和硬件实测；不得用 Greedy 专项吞吐代表 Sampling，也不得以单个性能点替代完整回归。
