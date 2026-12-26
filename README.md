> **【PRIVATE R&D MAIN REPOSITORY — 私有研发主仓，严禁公开镜像】**
> 本仓库是 Q4 项目的唯一研发主仓与知识库，包含未脱敏内部原件（`private_archive/`）、未公开实验分支、NFS/运行包未入库源码归档与 Agent 内部交接文档。
> 请勿将本仓分支直接 push 到 `KK-SUPERstar/q4main`。对外发布只能按 [`docs/OPEN_CORE_WORKFLOW.md`](docs/OPEN_CORE_WORKFLOW.md) 经 `tools/publish_public.py` 白名单门禁单向发布。仓库权限请保持 **Private**。

# Qwen4-35B-A3B · 海光 DCU（gfx936）推理优化引擎（q4main）

面向海光 DCU（gfx936）的 Qwen4-35B-A3B BF16 TP2 推理工程，覆盖 vLLM / FlagOS 生产调用链适配、自研 HIP 算子（MoE / GEMV / HC / GDN / QSA / Head）、运行时控制、图捕获（FULL Graph）、MTP 投机解码、正确性门禁与独立运行时 **Mono Runtime**。

> 本仓库是源码、补丁、构建脚本、验收协议与实测证据仓库，**不是模型权重仓库，也不是开箱即用的预编译 Docker 镜像**。模型权重与部分二进制依赖需外部准备，详见 [快速部署指南](docs/QUICKSTART.md)。

## 1. 当前性能状态（2026-12-26，三个状态严格区分）

| 状态 | 单路性能 | 配置与统计口径 | 说明 |
| --- | --- | --- | --- |
| **正式生产基线** | **127.683 tok/s**（TPOT **7.832 ms/token**） | BF16 · TP2 · MTP K=2 · decode-only · 单并发 | 当前正式对外基线（窗口 5 当次基线 A1/A2 为 127.381 / 127.377 tok/s，属同基线的正常漂移） |
| **已验证候选**（未默认启用） | **132.179 tok/s**（B2 复测 **132.148**） | Dense GEMV `mode=4` · `reference_exact=true` · `repeat_exact=true` | 全模型 A/B/A 净增约 **+4.77 TPS（+3.76%）**，精度与隔离门禁全过，作为候选归档 |
| **下一阶段研发目标** | **200 tok/s**（目标 TPOT 5.000 ms/token） | 保持 BF16，不依赖 INT8/FP8 量化 | **未达成**：相对正式基线还需吞吐 **+56.64%** 或 TPOT 降低 **2.832 ms/token** |

> **口径提醒**：
> - 上表 `tok/s` 为 **decode-only TPS**（不含 TTFT，由首个输出 token 到最后一个 token 的时间窗计算）；同一测试中 **含 TTFT 的端到端 `e2e_tps` 约为 102–116 tok/s**。单路 decode 结果**不能代表并发总吞吐或长上下文吞吐**。
> - 下文历史快照中的 `111.472 tok/s` 是 2026-12-20 的旧基线，`20.5 tok/s` 是 v0.1 早期 48-token 基准；二者均**不是当前生产基线**，仅作历史留档。
> - 全部指标的精确数学定义、`tps_median` 计算协议（含为何不是 4 个显示值的普通中位数）见 [性能与测试协议 BENCHMARK.md](docs/BENCHMARK.md)。

## 2. Mono Runtime v1：预发布（Pre-release），非生产稳定版

第一代独立运行时 **Mono Runtime v1** 已建立统一包结构、构建脚本、发布包与 Pre-release：

- **Git Tag**：[`v0.1.0-rc.1`](https://github.com/KK-SUPERstar/q4main/tree/v0.1.0-rc.1)（annotated tag `a1ef5270`，指向原始提交 `99dd54bc`）
- **GitHub Release（Pre-release）**：https://github.com/KK-SUPERstar/q4main/releases/tag/v0.1.0-rc.1
- **发布包**：`q4_mono_runtime_v1_20261226.tar.gz`（351,596 字节，SHA256 `f178ff69b867ad942a11facf4519960e10fb14344030c6890fe66b749dcd04f2`）——该包是 **Mono Runtime 运行时覆盖包**，不包含模型权重或完整 vLLM 环境。
- **完整源码位置**：tag `v0.1.0-rc.1` 的 `runtime/mono_runtime/`（`runtime.py`、`graph.py`、`comm.py`、`config.py`、`accept_tp2.py` 等）。集成候选分支 tip 上另有 `hostar_guard.py` 与 [HOSTAR_GUARD.md](https://github.com/KK-SUPERstar/q4main/blob/q4/mono-runtime-v1-production-integration-20261226/runtime/mono_runtime/HOSTAR_GUARD.md)。

### 关于 `0.7775 ms` 数字的唯一正确解释

独立 40 层 Runtime（30 GDN + 10 QSA、BF16、TP2 双卡）Graph 对比实测中：

- **RCCL 参考路径：12.46 ms/step**
- **Host AR 集成路径：11.68 ms/step**
- **净回收（优化收益）：约 0.78 ms/step（实测 0.7775 ms）**，且与 RCCL 参考输出逐位一致（`neq=0`）。

**`0.7775 ms` 是这一步测试中回收的时间差（节省量），绝不是 40 层完整执行总耗时，也不能直接等同于完整生产 Step 的端到端收益。** 在完整模型上，Layer Entry moe-only + Host AR 实测净收益仅约 0.8%，Mono Runtime 与相关开关因此保持默认关闭。

## 3. 整体技术架构（示意）

```text
                 ┌──────────────────────────────────────┐
                 │        OpenAI-Compatible API         │
                 │    /v1/completions /v1/chat/...      │
                 └──────────────────┬───────────────────┘
                                    │
                 ┌──────────────────▼───────────────────┐
                 │            vLLM / FlagOS             │
                 │  Scheduler · Model Runner · MTP K=2  │
                 └──────────────────┬───────────────────┘
                                    │
          ┌─────────────────────────▼─────────────────────────┐
          │        Q4 Mono Runtime（集成候选，默认关闭）        │
          │  零拷贝权重绑定 · Graph 生命周期 · Shape Dispatch  │
          │            Host AR / RCCL 通信与超时守护            │
          └───┬──────────┬──────────┬──────────┬──────────┬──┘
              │          │          │          │          │
        ┌─────▼───┐  ┌───▼────┐ ┌───▼────┐ ┌───▼────┐ ┌───▼────┐
        │   HC    │  │  MoE   │ │ GEMV   │ │ GDN    │ │ QSA/.. │ (Head)
        └─────┬───┘  └───┬────┘ └───┬────┘ └───┬────┘ └───┬────┘
              │          │          │          │          │
        ┌─────▼──────────▼──────────▼──────────▼──────────▼───┐
        │              gfx936 · Rank 0 / Rank 1（TP2）         │
        └──────────────────────────────────────────────────────┘

目标架构示意 · BF16 · TP2 · DTK 26.04 —— 不代表全部 Mono 模块已默认接入生产。
当前生产默认路径为 vLLM/FlagOS + Q4 算子覆盖层（Mono Runtime 开关默认关闭）。
```

模块关系、生产默认路径与候选路径的详细说明（含 Mermaid 图）见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)；各开关状态见 [docs/FEATURE_MATRIX.md](docs/FEATURE_MATRIX.md)。

## 4. 已验证硬件、软件与技术路线

| 项目 | 已验证配置（截至 2026-12-26） |
| --- | --- |
| 加速硬件 | 2× 海光 HCU **gfx936**（各 **65,520 MiB** 显存），TP2 双卡服务同一请求（不可将两卡吞吐相加），双 NUMA 节点绑核 |
| 工具链 / 驱动栈 | **DTK 26.04**（HIP runtime `6.3.26113`） |
| Python / 框架 | Python **3.10.22**、PyTorch **2.10.0**（hip 6.3.26113）、vLLM **0.32.0+flagos**、vllm-plugin-FL `0.5.0.dev0+g4856534`、FlagGems `5.4.0` |
| 模型与精度 | Qwen4-35B-A3B，**BF16 权重**（105.84 GiB，33 个 safetensors）+ **FP32 GDN 状态**；技术路线**不依赖 INT8/FP8 量化** |
| 验证上下文与并发 | `max_model_len=8192`、`n=256`、`ignore_eos`、Greedy（`temperature=0, seed=123`）、`--max-num-seqs 1`（严格逐位一致性要求） |

其他架构（gfx906 / gfx928）的源码/交叉编译产物与本目标机验证结论分开，不能互相替代；详见 [docs/HARDWARE_MATRIX.md](docs/HARDWARE_MATRIX.md)。

## 5. 正确性与验收门禁

项目所有正式基线与候选晋级均以双/多重门禁为前提，而非只看速度：

- `reference_exact=true`：固定 prompt 输出 token 序列与冻结参考**逐位一致**（`first_difference_1based=[null,...]`）。
- `repeat_exact=true`：末尾重复运行的 token 序列与首次运行逐位一致。
- `gate_sweep` / 跨请求隔离：前缀一致性、跨请求 `cross_request_api`、abort / slot 复用检查（候选 `mode=4` 全过）。
- `performance_pass`：**仅为速度阈值标志**（128-token 滑窗、端到端耗时、decode 窗口耗时上限），本身**不代表数值正确**。

详细协议与原始 JSON 见 [docs/BENCHMARK.md](docs/BENCHMARK.md) 与 [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md)。

## 6. 文档导航与核心文档

| 文档 | 用途 |
| --- | --- |
| [docs/README.md](docs/README.md) | **统一文档导航**（115+ 份研发文档分类索引、当前态/历史态治理规则） |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | vLLM、Mono Runtime、HC、MoE、GEMV、GDN、QSA、MTP 完整架构与通信路径 |
| [docs/BENCHMARK.md](docs/BENCHMARK.md) | 统一性能基线、统计协议源码级解释、候选 A/B/A、Trace 账本与原始证据链接 |
| [docs/QUICKSTART.md](docs/QUICKSTART.md) | 从环境准备、外部依赖与权重、起停服务到 OpenAI API 调用的快速入门 |
| [docs/FEATURE_MATRIX.md](docs/FEATURE_MATRIX.md) | 能力矩阵：生产默认启用 / 已验证候选 / 默认关闭 / 已证伪冻结 / 未完成 |
| [docs/ROADMAP.md](docs/ROADMAP.md) | `127.683 → 132+ → 150 → 200 TPS` 研发路线与晋级门禁 |
| [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md) | 不支持场景、并发/长上下文边界、失败实验与已知风险 |
| [packaging/RELEASE_NOTES.md](packaging/RELEASE_NOTES.md) | 当前发布说明（含 `v0.1.0-rc.1` Pre-release 与历史 v0.1 归档） |
| [CHANGELOG.md](CHANGELOG.md) | 版本与重要里程碑变更日志 |
| [README.en.md](README.en.md) | English project overview |
| [AGENTS.md](AGENTS.md) / [docs/UPSTREAM_PROVENANCE.md](docs/UPSTREAM_PROVENANCE.md) | 研发纪律规范 / 上游源码与许可证溯源审计 |

## 7. 私有化部署与企业合作边界

- **部署形态**：面向国产海光 DCU 私有化离线/内网部署，提供自研 HIP 算子源码、覆盖层补丁、起停/健康检查脚本与 OpenAI 兼容接口；具备明确的回滚开关（所有候选开关默认关闭，`Q4_MONO_RUNTIME=0` 可一键回退）。
- **交付边界**：仓库不包含模型权重与商业授权；当前已验证性能为**单并发 decode** 指标，企业客户若需**多并发总吞吐、长上下文 TTFT/吞吐、多实例并发隔离或特定 SLA**，必须基于目标负载单独做验收测试（尤其注意多请求并发 near-tie 输出差异的已知限制，见 [KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md)）。
- **商业技术支持与合作**：请通过本仓库 GitHub Issues 联系项目维护者 [@KK-SUPERstar](https://github.com/KK-SUPERstar) 对接需求与部署支持（不在文档中虚构未公开邮箱或电话）。

## 8. 许可证与第三方代码

本项目自研部分以 [Apache License 2.0](LICENSE) 授权（另见 [NOTICE](NOTICE) 界定适用范围）。仓库包含移植/改造的第三方 Apache-2.0 代码（如 vLLM、vllm-plugin-FL、FlagGems 相关文件）、MIT 许可的 vendored BoltOPs（`third_party/boltops/LICENSE`）以及外部厂商 DTK SDK；各组件版权与许可以其原始声明及 [上游溯源审计](docs/UPSTREAM_PROVENANCE.md) 为准。

<details>
<summary><strong>历史快照：2026-12-20 基线实测（111.472 tok/s，非当前生产基线，点击展开）</strong></summary>

以下为 2026-12-20 的历史基线快照，原文数据保留未改动，用于追溯优化路径。**其中“生产基线”字样仅指当时（12-20）的阶段基线，当前正式基线见本文件第 1 节（127.683 TPS）。**

### 当时环境（2026-12-20）

2×HCU gfx936（各 65520 MiB）、128 核物理机、BF16、TP2、MTP K=2、8192 上下文、单并发、权重 105.84 GiB（33 个 safetensors）。当时口径：`n=256`、四轮取中位（后续协议已演进为 `bench_tpot_dist.py` 的 `rows[:-1]` 中位数协议，详见 [BENCHMARK.md](docs/BENCHMARK.md)）。

| 基线 | decode tok/s | TPOT ms | 说明 |
|---|---:|---:|---|
| Greedy（final1，当时基线） | **111.472** | **8.971** | 四轮 120.507 / 111.472 / 105.408 / 127.296，逐 token 与冻结基线一致 |
| Greedy（final2 复测） | 110.860 | 9.020 | 与 final1 同配置，波动 ±1% |
| Sampling（T=0.7 / top_p=0.8 / top_k=20） | median 110.668 | 9.040 | 8 条中英混合 prompt，8/8 破 100 |
| Sampling 高熵（T=1.0 / top_p=0.95） | median 107.474 | — | 3/8 低于 100（87.89–93.66），如实记录 |
| 发布包实跑（pkg20261220） | 110.153 | 9.078 | 四轮 117.685 / 110.153 / 104.610 / 124.295 |

### 历史优化路径（每级为同口径 A/B，不是累加）

| 阶段 | decode tok/s | 主导改动 |
|---|---:|---|
| 整链跑通 | 19.5 | 512-token 早期口径 |
| 原生算子接线 | 35.2 | 无 MTP |
| MTP-1 | 48.1 | 草稿接受率 81.1% |
| 图捕获 + 分块调度 | 53–54 | — |
| runC | 60.96 | 采样参数按需上传、块数 dirty 上传、QSA 原地元数据 |
| runD | 64.86 | H2D 内容缓存 |
| runI | 67.13 | NUMA 绑核（attn_build 17.2→9.55 ms，rank 偏斜 3.77→2.08 ms） |
| hostfast1 | 99.04 | prepare_inputs / VocabParallelEmbedding 快路径 |
| nocopy1 | 107.75 | flag_gems `copy_/to_copy` 黑名单 → 原生元素拷贝 |
| gemp1 | 109.93 | GDN `core_attn_out` zeros→empty，消 30 个 per-layer fill |
| hcfg1 | 111.32 | lm_head 直调 Triton（563→419 µs）+ draft GEMV split-K |

历史证据：`evidence/20261220/README.md`、`tools/cluster_shim/`、`docs/TP2_DECODE_20261213.md`。

</details>
