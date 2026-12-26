# ARCHITECTURE — 模型、推理框架、算子与 Mono Runtime 架构

> 当前正式生产基线：**127.683 TPS**（BF16 / TP2 / MTP K=2 / decode-only）。Mono Runtime v1 为**集成候选**（Pre-release `v0.1.0-rc.1`），**默认不开启**。历史文档见 [统一文档导航](README.md)。

## 1. 总体分层与目标架构

下图同时展示了当前生产默认链路与目标 Mono Runtime 集成链路。**实线框/默认路径**指当前生产已验证路径；**Mono Runtime 层**整体处于集成候选状态（`Q4_MONO_RUNTIME=0` 时旁路）。

```mermaid
flowchart TD
    API["OpenAI Compatible API<br/>/v1/completions · /v1/chat/completions"] --> VLLM
    subgraph S1["生产服务框架层"]
      VLLM["vLLM 0.32.0 + FlagOS (vllm-plugin-FL)<br/>Scheduler · Model Runner · FULL_DECODE_ONLY Graph"]
      MTP["MTP Speculative Decoding<br/>草稿生成与目标验证 (生产快照 K=2)"]
      VLLM <--> MTP
    end
    VLLM --> MONO{"Mono Runtime<br/>Q4_MONO_RUNTIME (默认 0)"}
    MONO -- "默认关闭：走生产算子覆盖层" --> OPS
    MONO -- "开启 (集成候选)" --> MR
    subgraph S2["Q4 Mono Runtime（集成候选）"]
      MR["统一 Runtime 编排"]
      W["零拷贝权重绑定<br/>weight_policy = reuse_by_kind"]
      G["Graph 生命周期与多 Graph 切换"]
      D["Shape Dispatch<br/>(含 Dispatch M3 / GEMV mode 选择)"]
      C["通信层：RCCL 或 Host AR<br/>+ 超时/错误守护 (fail-closed)"]
      MR --> W
      MR --> G
      MR --> D
      MR --> C
    end
    MR --> OPS["自研 HIP 算子与 vLLM 覆盖层<br/>production_overlay + release/lib_gfx936"]
    subgraph S3["核心计算模块 (gfx936)"]
      OPS --> HC["HC (HyperConnection)"]
      OPS --> MOE["MoE Fused (routed experts + shared)"]
      OPS --> GEMV["Dense GEMV (Split-K / mode dispatch)"]
      OPS --> GDN["GDN Linear Attention (conv + recurrent FP32 state)"]
      OPS --> QSA["QSA (稀疏注意力 / top-k 选择)"]
      OPS --> HEAD["Head (lm_head Triton/HIP + argmax)"]
    end
    HC --> TP["gfx936 Rank 0 (NUMA node0) ⇄ RCCL / Host AR ⇄ gfx936 Rank 1 (NUMA node1)"]
    MOE --> TP
    GEMV --> TP
    GDN --> TP
    QSA --> TP
    HEAD --> TP
```

纯文本结构（便于离线查看）：

```text
OpenAI Compatible API (/v1/completions, /v1/chat/completions)
  └─ vLLM / FlagOS: Scheduler · Model Runner · MTP 投机验证 · FULL_DECODE_ONLY Graph
      ├─ [默认生产路径] Q4 算子覆盖层与 shim（NUMA 绑核、host/head/GDN 快路径、split-K GEMV）
      └─ [候选路径，默认关闭] Q4 Mono Runtime（零拷贝权重绑定、Graph 生命周期、Shape Dispatch、Host AR/RCCL）
            └─ HC · MoE · GEMV · GDN · QSA · Head（自研 HIP 算子 / Triton 快路径）
                  └─ gfx936 Rank 0（NUMA node0） ⇄ TP2 通信 ⇄ gfx936 Rank 1（NUMA node1）
目标架构示意 · BF16 · TP2 · DTK 26.04，不代表全部 Mono 模块已默认接入生产。
```

## 2. 各层职责与源码位置

| 模块 | 职责 | 本仓库位置 | 状态与备注 |
| --- | --- | --- | --- |
| OpenAI 服务与调度 | HTTP/SSE 流式接口、`/health`、`/v1/models`、请求排队、MTP 调度 | 外部部署的 `vllm serve`（版本 `0.32.0+flagos`）+ 本仓覆盖层 | 当前为严格单并发准入（`--max-num-seqs 1`）以保证输出逐位一致 |
| 生产运行时控制 | 采样参数/元数据按需上传、H2D 内容缓存、QSA 元数据原地更新 | `tools/cluster_shim/`（`q4_host_fast.py`、`q4_meta_fast.py` 等） | NUMA 绑核 `q4_runtime_numa.py` 已内化，默认开启，`Q4_RUNTIME_NUMA=0` 可关 |
| vLLM / FlagOS 覆盖层 | 模型前向、GDN recurrent、MoE、QSA cache 与算子接线 | `production_overlay/vllm/`、`production_overlay/vllm_fl/`、`ops/gfx936/` | 上游来源与 SHA256 清单见 `release/install_manifest_head.json` 与 [UPSTREAM_PROVENANCE.md](UPSTREAM_PROVENANCE.md) |
| 自研 HIP / Triton 算子 | GEMV（split-K fused）、MoE grouped GEMM/融合核、GDN conv+scan、HC、QSA top-k、lm_head | `ops/gfx936/`、`ops/`、`runtime/gemv_opt/`（GEMV 候选源码在集成分支） | 编译产物 `.so` 不入 git，构建与安装哈希记录于清单 |
| Q4 Mono Runtime（独立包） | 统一 Runtime 编排、权重零拷贝绑定、workspace 管理、Graph 捕获/回放/切换、shape dispatch、Host AR / RCCL 通信、Layer Entry 与生产桥接 | tag `v0.1.0-rc.1` 的 `runtime/mono_runtime/`（`runtime.py`、`graph.py`、`comm.py`、`config.py`、`dispatch.py`、`weights.py`、`layer_entry.py`、`accept_tp2.py`、`native/`） | **Pre-release 集成候选**，默认关闭；Pre-release 附件提供打包件 |

> **源码溯源提示**：Mono Runtime 完整包代码位于 tag `v0.1.0-rc.1`（原始提交 `99dd54bc`）以及 Release 附件 `q4_mono_runtime_v1_20261226.tar.gz` 中。集成分支 `q4/mono-runtime-v1-production-integration-20261226` 的远端 tip 上包含 `hostar_guard.py`、`HOSTAR_GUARD.md` 与 GEMV 候选代码；早期通过 OAuth API 同步的快照提交与容器本地原始提交 `9cd0683` 之间的字节级映射记录在分支 `evidence/20261226_gemv_moe_p0/GIT_PROVENANCE.json`。本仓库不重写 Git 历史、不将 OAuth 快照冒充原始 SHA。

## 3. 计算模块说明

- **HC（HyperConnection）**：连接层混合与缩放，含 `hc_down` / `hc_up` 小矩阵乘法（GEMV 形状之一）及 HC 后处理；HC HIP 实验候选曾因 `reference_exact=false` 被否决，当前使用生产验证路径。
- **MoE Fused**：路由专家 grouped GEMM 与共享专家计算。在小 M（M=1/2/3）下高度受显存带宽限制（合成权重 Graph 微基准 M=1/2/3 约 96/119/149 µs/层，生产 Trace 均值约 142 µs/层）；低 M 访存受限 GEMV 与高密度矩阵计算在算子源码中采用不同的 kernel / 形状路径实现，具体分工以当前 `ops/` 算子源码与已验证 Dispatch 为准。
- **Dense GEMV**：占 Target Trace 约 24.7%（209 次调用/事件窗口，均约 16.65 µs）。已验证候选 `mode=4` 仅改变同线程寄存器预载批量化，不改变 split 划分和浮点累加顺序，达到逐位无损。
- **GDN（Linear Attention）**：`conv + scan + sigmoid norm`，维护 **FP32 recurrent state**。生产 decode 固定 `VLLM_GDN_DECODE_KERNEL=triton` 以保证跨模式算术一致；历史上 packed 与 generic recurrent 因 `sqrt`/`rsqrt` 差异引发并发 near-tie 分叉（详见 [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md)）。
- **QSA（稀疏注意力）**：top-k 块选择与稀疏注意力缓存，默认 `Q4_QSA_DECODE_TOPK=1`。QSA 短上下文直通曾因 `reference_exact=false` 否决；QSA HC Prep 融合已可精确运行但收益微小（默认关闭）。
- **Head / lm_head**：Triton tile `BM16/BN32/BK256` 快路径（历史记录 563→419 µs）与 draft 路径；`Q4_HEAD_ARGMAX_FUSED` 为默认关闭候选，且与 `Q4_MTP_DRAFT_WHOLE` 互斥。
- **MTP 投机解码**：草稿 token 生成与目标模型一次性并行验证。指标中 `tokens_per_event_mean`（约 2.0–2.43）反映每步接受 token 数；对外 TPS 只统计目标模型实际接受输出的 token，不把未接受草稿计入吞吐。

## 4. TP2 通信：RCCL 与 Host AR（含异常安全设计）

TP2 双卡每一步 All-Reduce 的步长由慢 Rank 决定，通信与同步偏斜直接放大到端到端 TPOT。

- **RCCL**：默认通信后端（`Q4_MONO_TP_COMM=rccl`），独立 40 层测试路径为 12.46 ms/step。
- **Host AR**：基于 CPU 共享内存的 Host All-Reduce 路径（`Q4_MONO_TP_COMM=hostar`），在独立 40 层测试中为 11.68 ms/step（净回收 0.78 ms/step）；但在完整模型测试中两轮成绩存在波动，不能认定收益已稳定。
- **Host AR 异常安全（Guard）**：由于 `FULL_DECODE_ONLY` Graph 回放绕过 Python 层 forward，Host AR 超时/错误不能仅靠 Python 调用点捕获。Guard（`hostar_guard.py`，`Q4_MONO_COMM_GUARD=1` 开启，**默认关闭**）通过守护线程每 5 ms 轮询 Host AR 共享错误页，触发 `HostArComm.check_errors()` 记录并置毒通信器，在下一 step 前后钩子抛错阻断结果采纳。
  - **硬约束**：**严禁超时后由单个 Rank 擅自切换回 RCCL**（另一 Rank 仍在原通信器等待会造成死锁）。Guard 通过共享错误状态让两个 Rank 同步 fail-closed，优雅停止或整组重启。

## 5. 配置快照一致性纪律

生产启动时会读取 `Q4_RUNTIME_CTRL` 指向的快照 JSON 文件并导出 `Q4_RUNTIME_SNAPSHOT_JSON` 及其 SHA256，两个 TP Rank 只继承启动时捕获的同一份快照，**不在运行过程中各自重读活跃控制文件**，避免双 Rank 参数不一致。
