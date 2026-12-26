# Qwen4-35B-A3B · 海光 DCU 推理优化（q4main）

面向海光 DCU 的 BF16 TP2 推理研发工程，覆盖 vLLM/FlagOS 生产调用链、HIP 算子、运行时控制、图捕获、数值验证、性能建模与部署验收。不是模型权重仓库，也不是通用开箱即用推理镜像。

## 最新发布与验收状态（2026-12-26，优先阅读）

> 本节为 2026-12-26 收尾口径；下方「实测结果（2026-12-20）」为历史基线记录，保留用于追溯。

### 1. 正式基线与 200 TPS 目标

- **当前正式对外生产基线：127.683 TPS（TPOT 7.832 ms/token）**，配置为 BF16、TP2、MTP K=2。200 TPS（5.000 ms/token）目标**尚未达成**：仍需吞吐提升 **56.64%** 或 TPOT 降低 **2.832 ms**。
- 本节所述 Mono Runtime v1 为**集成候选**，不是正式生产稳定版；局部 Graph/算子实测净收益不能直接等同于完整生产 Step 收益。

### 2. Mono Runtime v1 预发布 `v0.1.0-rc.1`（Pre-release）

- **Git Tag**：[`v0.1.0-rc.1`](https://github.com/KK-SUPERstar/q4main/tree/v0.1.0-rc.1)（原生 annotated tag 对象 `a1ef5270`，指向原始提交 `99dd54bc`）。
- **Pre-release**：https://github.com/KK-SUPERstar/q4main/releases/tag/v0.1.0-rc.1 （已勾选 Pre-release，非 Draft、非稳定版），附件 `q4_mono_runtime_v1_20261226.tar.gz`（351,596 B，SHA256 `f178ff69b867ad942a11facf4519960e10fb14344030c6890fe66b749dcd04f2`）。
- **已验证能力**：第一代独立 Mono Runtime 源码、构建脚本与发布包；双卡 40 层连续执行、多 Graph 切换、100 步通信压力测试；独立 Runtime Graph 回放（40 层 Mono Runtime Graph 实测 **0.7775 ms**）；真实权重零拷贝绑定、Host All-Reduce、vLLM 生产桥接与真实完整模型 Layer 执行入口接入。
- **未完成与默认关闭项**：
  - 完整模型生产统一验收与端到端稳定收益尚未转正；不能将 40 层 Graph 0.7775 ms 当作生产已回收收益。
  - **Host AR 通信异常处理**：Guard 见 [HOSTAR_GUARD.md](https://github.com/KK-SUPERstar/q4main/blob/q4/mono-runtime-v1-production-integration-20261226/runtime/mono_runtime/HOSTAR_GUARD.md)（`Q4_MONO_COMM_GUARD=1` 开启，默认关闭）。核心原则：超时/错误后由守护线程置毒通信器、全 Rank 共享错误状态并 fail-closed，**严禁单个 Rank 擅自切回 RCCL** 导致另一 Rank 继续空等；Host AR 两轮实测存在波动，收益未认定稳定。
  - **QSA HC Prep 跨模块融合**：已证明净收益很小，保持默认关闭，不再投入微调。
- **源码路径与 Git 溯源说明**：
  - 完整 Mono Runtime v1 包（`runtime.py`、`graph.py`、`comm.py`、`accept_tp2.py` 等）位于 tag `v0.1.0-rc.1`（提交 `99dd54bc`）的 `runtime/mono_runtime/` 目录及上述 Pre-release 附件。
  - 集成分支 `q4/mono-runtime-v1-production-integration-20261226` 远端部分提交（如 tip `9eb0c6b5`）是早期容器无外网 git 凭据时经 OAuth 文件 API 同步的文件快照，与本地原始提交 `9cd0683` / 前置 `d2f0d43` 的文件 SHA256 映射见 [GIT_PROVENANCE.json](https://github.com/KK-SUPERstar/q4main/blob/q4/mono-runtime-v1-production-integration-20261226/evidence/20261226_gemv_moe_p0/GIT_PROVENANCE.json)。该 JSON 中“tag 未推送”字段为当时快照状态；此后 `v0.1.0-rc.1` 已通过原生 `git push` 推送，原始 SHA 完整保留。编译出的 `.so` 二进制不入 git，按构建脚本从源码编译。

### 3. 最新全模型候选：P0 Dense GEMV `mode=4`（尚未并入默认生产）

来源：[evidence/20261226_gemv_moe_p0/REPORT.md](https://github.com/KK-SUPERstar/q4main/blob/q4/mono-runtime-v1-production-integration-20261226/evidence/20261226_gemv_moe_p0/REPORT.md)（窗口 5，2026-12-26 19:07:47 前完成并恢复基线；口径 256 tokens、BF16、TP2、MTP K=2、`--strict`）。

| 测试 | tps_median | TPOT mean (ms) | reference_exact / repeat_exact | performance_pass |
|---|---:|---:|---|---|
| A1 冻结基线 | 127.381 | 7.850 | true / true | true |
| B1 候选 `mode=4` | **132.179** | 7.565 | true / true | true |
| B2 候选 `mode=4` | **132.148** | 7.567 | true / true | true |
| A2 恢复基线复测 | 127.377 | 7.851 | true / true | true |

- 候选相对恢复基线净收益约 **+4.77 ~ +4.80 TPS（约 +3.76%）**，TPOT 净降约 **0.285 ms**；同事件数 decode wall 净减 63–77 ms/次，非 MTP 接受率差异所致。
- 精度与安全门禁全过：4 行逐位精确、`gate_sweep ok=true`、跨请求隔离与 abort/slot 复用通过；`libgemv_opt_r3.so` 命中条件 `M<=4` 且受支持 `rs`，其他形状回落原生产内核，不改变 split/累加顺序。
- 临时启用（不改生产 `.so` 文件）：`Q4_GEMV_SPLITK_SO=<libgemv_opt_r3.so 路径>`、`Q4_GEMV_OPT_MODE=4`、`Q4_GEMV_SPLITK_FUSED=1`、`Q4_GEMV_SPLITK_CG=1`；构建：`runtime/gemv_opt/build_gemv_opt.sh`（`hipcc -O3 --offload-arch=gfx936 -shared -fPIC -std=c++17`）。**当前仍属候选留档，正式基线维持 127.683 TPS。**

### 4. Target 耗时账本与下一阶段优先级

- **Target 性能分布（Host AR 候选最新 Trace，14.11 ms/event）**：MoE Fused **5.54 ms（39.3%）**、Dense GEMV **3.48 ms（24.7%**，约 209 次调用、均约 16.65 µs/次）、HC/memcpy/其他 1.87 ms（13.3%）、QSA+GDN 1.59 ms（11.3%）、RCCL 0.94 ms（6.7%）、Host AR 0.69 ms（4.9%，波动未定性）。MoE 与 Dense GEMV 合计 **9.02 ms（63.9%）**。
- **MoE Fused 消融死路记录**：打散 `uint4` 合并访存换取少 shuffle 的方案使 M=3 从约 148.6 µs/层退化至约 182 µs/层，严禁再走此路；唯一微正的小融合净收益过小未入全模型。
- **后续优先顺序（停止横向扩展零散开关）**：
  1. **P0 Dense GEMV**：按 shape/M/频率精确 Dispatch，优先推进已通过门禁的 `mode=4` 并入统一生产验收。
  2. **P0 MoE Fused**：优化小 M 合并访存效率（保持 warp 内 `uint4` 合并读，跨行重排放到 LDS），先实测真实有效 HBM 带宽距离天花板的空间。
  3. **P1**：Attention 与 MLP 统一通信执行链；HC/GDN/QSA 跨模块融合（以全模型净收益为准）；MTP 接受率与草稿执行效率。
  4. **发布门禁**：统一做完整模型故障注入（含 Host AR 超时多 Rank 同步 fail-closed）、动态 INV、隔离门禁与稳定 A/B/A，不再分别验收单个小开关。

## 项目目标与边界

- 主目标：gfx936 双卡、单请求生成 ≥100 tok/s（2026-12-20 实测 111.472 tok/s，见下节）；挑战 200 tok/s（目标而非承诺）。
- BF16 权重、FP32 GDN 状态；TP2 两卡协同同一个请求，不把单卡/双卡吞吐相乘；不将草稿 token 计入有效输出。
- gfx906/gfx928/gfx936 的源码与编译产物按架构区分，不能把某一架构的验证结论直接迁移到另一架构。
- 任务状态以 [唯一研发台账](docs/MASTER_TASK_LEDGER.md) 为准；[历史阶段实测](docs/TP2_DECODE_20261213.md) 与仿真预测分开。早期报告不是当前性能上限。未复核的外部结果不计作本仓实测。

## 实测结果（2026-12-20，gfx936 ×2）

环境：2×HCU gfx936（各 65520 MiB）、128 核、BF16、TP2、MTP 投机解码 K=2、8192 上下文、单并发、权重 105.84 GiB（33 个 safetensors）。
口径：`n=256`、`ignore_eos`、固定 seed、单并发热态、四轮取中位、只计 decode 阶段（不含 TTFT）；每个候选须 `reference_exact=true` 且 `repeat_exact=true` 才计入基线，插桩轮只用于归因。

| 基线 | decode tok/s | TPOT ms | 说明 |
|---|---:|---:|---|
| Greedy（final1） | **111.472** | **8.971** | 四轮 120.507 / 111.472 / 105.408 / 127.296，逐 token 与冻结基线一致 |
| Greedy（final2 复测） | 110.860 | 9.020 | 与 final1 同配置，波动 ±1% |
| Sampling（T=0.7 / top_p=0.8 / top_k=20） | median **110.668** | 9.040 | 8 条中英混合 prompt，8/8 破 100 |
| Sampling 高熵（T=1.0 / top_p=0.95） | median 107.474 | — | 3/8 低于 100（87.89–93.66），如实记录 |
| 发布包实跑（pkg20261220） | 110.153 | 9.078 | 四轮 117.685 / 110.153 / 104.610 / 124.295 |

单步 31.9 → **19.1 ms**，per-token p50 6.36 ms / p95 19.0 ms，平均 2.1 token/步（MTP K=2）。

### 优化路径（每级为同口径 A/B，不是累加）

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

### NUMA 绑核与 TP rank 偏斜（runI：64.86 → 67.13 tok/s）

TP2 下两个 rank 每步都要在 all-gather 处对齐，实际步长由慢的那个 rank 决定。把 host/GPU 时间线分开看，看到的是"互相掩盖"：TP0 host 侧准备慢，TP1 的 device 就在空等，只看整步耗时会误判成两边均衡。根因是进程默认核集横跨两个 NUMA node（128 核分两组，HCU0 属 node0、HCU1 属 node1），host 侧输入准备与 `pin_memory` 拷贝大量跨 node 访问。

| 项 | 绑核前 | 绑核后 |
|---|---:|---:|
| attn_build（TP0） | 17.20 ms | **9.55 ms** |
| attn_build（TP1） | 13.43 ms | **7.47 ms** |
| 两 rank 单步偏斜 | 3.77 ms | **2.08 ms** |
| decode tok/s | 64.86 | **67.13**（+3.5%，同口径 A/B） |

做法（`tools/cluster_shim/q4_runtime_numa.py`，已内化为 runtime 能力、默认开）：

- 在 `WorkerProc.__init__`（GPU context / 权重加载 / KV cache 分配之前）按 `local_rank` 读该卡 PCI 设备的 `numa_node`，再从节点实际 CPU 列表与当前 cgroup cpuset 取交集，不硬编码核号；
- 每个 rank 只绑本卡所属 node 的核，并对该 node 做内存策略绑定（membind），使两 rank 对称、不再抢同一批核，host 侧拷贝不再跨 node 往返；
- 与 vLLM 自带 `--numa-bind` 兼容：若进程已被 numactl 绑好，只做 `compat-verify` 校验并记录，绝不二次绑定或叠加；
- 纯系统调优，不改变数值计算顺序，因此不可能影响 token 一致性；`Q4_RUNTIME_NUMA=0` 可一键关闭做干净 A/B，`DRYRUN=1` 只打印计划不落实；
- 等价性已核：能力内化进 runtime 后与手写 numactl 启动的 runK 对照，同 seed 逐 token 一致、重复一致。

证据：`evidence/20261220/README.md`（模块表与收益）、`tools/cluster_shim/q4_runtime_numa.py`、`evidence/20261220/results/` 对应 ledger 轮次。

### 关键单点与已否决项

- lm_head（N=124160, K=2048, M≤3）直调 Triton，tile `BM16/BN32/BK256/warps4/stages1`：**563 → 419 µs**，与 flag_gems linear 逐位 `neq=0`。
- MoE grouped GEMM tile 空间穷举（`BM16/BN64/BK128/GM1/W4/ST3` = 849.6 µs）已是最优，其余配置持平或更慢，diffmax=0。
- MTP 深度：K=3 为 103.197 tok/s（每步 ~23.8 ms）、K=1 为 75.495，均劣于 K=2 的 111.472。
- 否决并回退：追加点算子黑名单（107.112，无收益）、`NCCL_PROTO=LL/ALGO=Ring`（110.699，无收益）、QSA 短上下文直通（`reference_exact=false`）、HC HIP 候选（`reference_exact=false` 且 47 tps）、自写 Triton argmax（166 µs vs torch.max 65 µs）。

证据：`evidence/20261220/results/*.json`（53 份压测）、`evidence/20261220/logs/server.log`、模块源码 `tools/cluster_shim/`、说明 `evidence/20261220/README.md`。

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

