# BRANCH_README — q4/tp2-single100-host-opt

## 1. 来源

- 父分支：`main`。
- 审计基线 tip：`96a2ff4f685164b2d0eec3c80f86f727181e9095`（2026-12-25 早间与 `main` 同步）；2026-12-25 P0 阶段在 `c2b6d2e27c42138b3ca326587b31f9a5c28a7434` 之上新增 `3f1290cc`（q4_meta_fast v2）与 `b75b31d1`（q4_input_fast），当前代码 tip `b75b31d12dffaabf8fef7b604280b5db466664c0`，详见第 12 节。
- 基线/合并：本分支承载 2026-12-20 host-opt 线；其优化提交 `47b77ee86374598792b5eff192092d89a751388d`（R37）通过 `be4c8699b837ecb8136b11c9ec96be566b52b322` 合并进 `main`；`215729d`、`b6af7a8` 的 README 实测数据随后也已在 main。
- 关联标签：无（q4main 当前无 Git tags；历史冻结标签见 main `docs/BRANCH_INDEX.md`）。

## 2. 优化目标

- 在 gfx936 双卡 BF16 TP2 单请求上突破 100 tok/s：压缩 host 输入准备、NUMA rank 偏斜、`lm_head`、GDN fill kernel 和 flag_gems copy 开销。
- 预期：从 runK 的约 67 tok/s 推到 100+；保持 BF16 权重/FP32 GDN 状态和 token 级数值一致性。
- P0（2026-12-25）：以 L15 正确性基线为约束，压缩单请求 MTP verify 的 TP0 host wall 与 metadata / input 准备开销（目标 host wall 向 10.625 ms 靠近），不修改 GPU 计算路径。

## 3. 修改内容

- `tools/cluster_shim/` 运行时注入模块：`q4_runtime_numa.py`（按 rank 绑定 NUMA node + membind，兼容官方 numa 参数）、`q4_host_fast.py`（prepare_inputs / VocabParallelEmbedding 快路径）、`q4_head_fast.py`（lm_head Triton BM16/BN32/BK256/warps4 + draft GEMV split-K）、`q4_gdn_fast.py`（core_attn_out zeros→empty，消 30 个 fill kernel）、`q4_moe_tune.py`（tile 证据）、`q4_attn_fast.py`、`sitecustomize.py`。
- 证据：`evidence/20261220/`（压测 JSON、日志、配置、模块表）；`README.md` 记录优化路径、关键单点与已否决项。
- 未修改 `src/` 主线算法源码；2026-12-25 文档审计仅新增 `BRANCH_README.md`，未改算法源码。
- P0 新增（2026-12-25）：`tools/cluster_shim/q4_meta_fast.py`（FULL-graph 单请求 MTP verify metadata lookahead：缓存 GDN/PLE builder views、融合 aligned-state Triton kernel、QSA 直接写持久 buffer）与 `tools/cluster_shim/q4_input_fast.py`（`prepare_inputs` 常量 H2D/临时分配消除 + 位置/seq_len/input_ids/logits_indices 融合 Triton kernel），并在 `sitecustomize.py` 增加两个安装块；全部分支可回退，非稳态形状自动走原路径。详见第 12 节与 `evidence/20261225_p0_host/`。

## 4. 环境配置

- 硬件：2× HCU `gfx936`（各 65520 MiB），128 核。
- 软件：DTK 26.04、Python 3.10.22、PyTorch 2.10.0（hip 6.3.26113）、vLLM 0.32.0（+flagos）；ABI 见 main `docs/ABI_FREEZE.md`。
- 模型/并行：BF16 权重 105.84 GiB（33 safetensors），FP32 GDN 状态，TP2，单并发，MTP K=2，8192 上下文，FULL Graph；发布环境 `q4-release-20261220.tar.xz`。

## 5. 性能结果

口径：`n=256`、`ignore_eos`、固定 seed、单并发热态、四轮取中位、只计 decode（不含 TTFT），须 reference_exact + repeat_exact。

- Greedy 基线：**111.472 tok/s / TPOT 8.971 ms**（`evidence/20261220/results/final1.json`）；复测 110.860 / 9.020 ms。
- TTFT（final1 四行）：1955.70 / 518.76 / 605.28 / 495.15 ms，中位约 562.02 ms。
- 路径：runI 67.13 → hostfast1 99.04 → nocopy1 107.75 → gemp1 109.93 → hcfg1 111.32 → 111.472。
- 单点：`lm_head` 563→419 µs；`attn_build` 17.2→9.55 ms；rank skew 3.77→2.08 ms；Sampling 中位 110.668 tok/s（8/8 破 100），高熵 107.474 tok/s。
- `performance_pass=false` 为绝对 e2e 阈值未过，不是相对基线或正确性失败。

## 6. 正确性结果

- `reference_exact=true`（四行首差均 null）、`repeat_exact=true`（重复行 SHA 一致）。
- token 级/输出级一致性口径；无单独 atol/rtol 容差记录。
- 已否决：QSA 短上下文直通（reference_exact=false）、HC HIP 候选（reference_exact=false，47 tps）、追加 copy 黑名单（107.112 无收益）、NCCL LL/Ring（110.699 无收益）、自写 Triton argmax（166 vs 65 µs）。
- 跨请求隔离：本分支证据未单列，标记 **UNKNOWN（未记录）**。

## 7. 构建与运行

- `source tools/activate_q4env.sh && source tools/activate_q4math.sh`。
- 编译：`tools/build_ops.sh gfx936`。
- 运行：`tools/serve_tp2_decode.sh` 或 `packaging/scripts/start.sh`；先核对 DTK/权重/库指纹及硬件授权（`docs/REAL_MACHINE_RUNBOOK.md`）。
- 基准：`Q4_PORT=8117 python tools/q4acc/bench_tpot_dist.py --n 256 --reference <冻结参考.json> ...`。仓库不随带模型权重/完整依赖。

## 8. 已知问题

- 2026-12-25 早间审计时本分支与 main 完全同步；P0 阶段起新增 `q4_meta_fast.py` / `q4_input_fast.py`（尚未合并 main，按阶段同步 main 索引）。
- 200 tok/s 未达；`performance_pass=false` 为绝对阈值口径；跨请求隔离未在本分支单列。
- P0 阶段：`exec_host_us` 中位 11.581 ms（历史参考 13.256 ms），未达到 10.625 ms 阶段目标；`step_gpu≈19.06 ms` 仍为 GPU-bound，TPS 仅 110.971→111.900（+0.8% 噪声级），host 收益需等 P1 降低 GPU 时间后兑现；P0 未单独补跨请求隔离测试；仅覆盖严格单请求 MTP K=2/M=3 稳态形状，其他形状回退原路径。
- 权重、发布包和完整 site-packages 在仓库外，需外部准备。

## 9. 最终状态

**PASS**（审计基线：已合并的稳定基线分支；111.472 tok/s，双门禁通过）。

P0 阶段（2026-12-25）：**PASS（正确性门禁）/ 性能阶段目标未达** — `n=256` 生产验证 `reference_exact=true`、`repeat_exact=true`，`tps_median=111.900`；`exec_host_us` 11.581 ms 未达 10.625 ms，端到端仍 GPU-bound（`step_gpu≈19.06 ms`）。

## 10. 回滚方式

- 回滚/对齐到 `main` tip `96a2ff4f685164b2d0eec3c80f86f727181e9095`，或性能基线提交 `47b77ee86374598792b5eff192092d89a751388d`。
- 运行时开关：`Q4_RUNTIME_NUMA=0` 等按模块独立开关关闭；发布件 `q4-release-20261220.tar.xz` SHA256 `196d3c8af980f4effe17f3d5769117729294e8bc0c456e9d87ed96ffca5ef80d`。
- 无独立冻结 tag；索引见 main `docs/BRANCH_INDEX.md`。
- P0 运行期回滚：`Q4_META_FAST=0`、`Q4_INPUT_FAST=0` 后重启（或创建 `Q4_META_FAST_TOGGLE` 等 toggle 文件）；源码回退到 `c2b6d2e27c42138b3ca326587b31f9a5c28a7434` 或撤销 `3f1290cc` / `b75b31d1`；冻结 L15/exact_l5 未修改。详见 `evidence/20261225_p0_host/P0_HOST_REPORT.md`。

## 11. Source Provenance（源码来源与参考实现）

完整审计索引：[docs/UPSTREAM_PROVENANCE.md](https://github.com/KK-SUPERstar/q4main/blob/main/docs/UPSTREAM_PROVENANCE.md)。逐项记录上游公开仓库 URL、版本、commit SHA（未记录者为 `UNKNOWN`）、参考文件/函数、引用类型、相对上游差异、许可证/再分发要求与同步流程；并区分**实际引入代码**与**仅研究过的技术**。

| 模块/目录 | 上游来源 | 版本/commit | 引用类型 | 许可证 |
|---|---|---|---|---|
| `production_overlay/vllm/**`（16 个带 vLLM 版权头文件） | vLLM — https://github.com/vllm-project/vllm | `0.32.0+flagos`；上游完整 SHA `UNKNOWN`；部署快照 `qwen4_vllm` 记录 `05dcde6f9180e8d6108e459cb472431d4448988e`（非上游 SHA） | 移植改造（本地覆盖 + `ops/gfx936/patches/`） | Apache-2.0 |
| `production_overlay/vllm_fl/**`（2 个文件） | vllm-plugin-FL — https://github.com/flagos-ai/vllm-plugin-FL | `0.5.0.dev0+g4856534.d20261125.dtk26.4`；短哈希 `4856534`，完整 SHA `UNKNOWN` | 移植改造 | Apache-2.0（其中 `_C_ops_registry.py` 保留 BAAI 版权头） |
| `production_overlay/.../qsa_topk_amd.py` | FlagGems — https://github.com/flagos-ai/FlagGems | `5.4.0`；commit `UNKNOWN` | 移植改造（文件头自述；与上游逐行 diff 待核实，置信度 B） | Apache-2.0 |
| `gdn_sigmoid_norm.py`、`tools/cluster_shim/q4_head_fast.py`、`q4_moe_tune.py`、`q4_host_fast.py` | FlagGems / Triton | FlagGems `5.4.0`；Triton `3.6.0+das185...gb796b1`；FlagTree `0.7.1a1+hcu3.6`；完整 SHA `UNKNOWN` | 运行时依赖 / 语义参考 / 独立实现 | Apache-2.0 / MIT |
| `ops/gfx936/lib/*.hip`、`production_overlay/.../amd/ops/*` 本地文件 | HIP/ROCm/DTK；GDN 语义参考 vLLM third_party FLA/Mamba | HIP runtime `6.3.26113`；DTK `26.04-rc4`；commit `UNKNOWN` | 独立实现；语义参考 | HIP MIT；DTK 许可 `UNKNOWN`（厂商 SDK，未随仓分发） |
| `third_party/boltops/**`（1095 文件） | BoltOPs — https://github.com/HYGON-AI/BoltOPs | pinned `8b2a68f5cc28900fdaae729904d3406429989b8f` | 直接引用（只读 vendored；适配器 `runtime/q4runtime/boltops_dispatch.py` 默认关闭） | MIT（随仓附 `LICENSE`） |
| `vendor/src/msgpack/**`、`libs/msgpack/**` | msgpack-c — https://github.com/msgpack/msgpack-c | `cpp-3.3.0` | 直接引用（conda-forge 解包） | Boost-1.0 |
| `vendor/src/glog-0.6.0.tar.gz`、`libs/glog1/**` | glog — https://github.com/google/glog | `v0.6.0`（源 tar sha256 `8a83bf98...bad6`） | 直接引用（上游 CMake 构建） | BSD-3-Clause |
| `libs/gcc13/**` | GCC 13.3.0 / conda-forge libstdcxx | `13.3.0`；recipe `8853ee7c0d15a9a73b35503c384f5894cf38c379` | 直接引用（固定运行时） | GPL-3.0 + GCC Runtime Library Exception 3.1 |
| 仅研究、**未引入**：FlyDSL、GPUWorks、AITER、CUTLASS/CuteDSL、Halo/Modular MAX、外部 Monokernel 概念 | 见索引第 3 节 | 未安装或 `UNKNOWN` | 仅研究/概念参考，无源码或二进制进入本分支 | FlyDSL Apache-2.0；GPUWorks 仓库页 Apache-2.0；AITER MIT；其余 `UNKNOWN`/未审计 |

说明：

- 本分支在本次审计时与 `main` 源码树一致（已通过 `be4c869` 合并），没有额外引入的外部代码；Source Provenance 与 `main` 基本相同，直接引用本索引第 2 节。P0 新增的 `q4_meta_fast.py` / `q4_input_fast.py` 为基于 vLLM/Triton 运行时 API 的独立实现（无上游源码拷贝），不新增第三方归属。
- `production_overlay/vllm/models/qwen4_exp/amd/ops/` 下 12 个本地新增文件不属于 vLLM 上游代码；`qsa_topk_amd.py` 的 FlagGems 归属待逐行核实。
- 仓库无项目级 `LICENSE` / `THIRD_PARTY_NOTICES`；vLLM 覆盖文件的修改声明、glog/msgpack 许可文本、完整上游 commit 与 DTK 许可为待补项（索引第 5 节）。

## 12. P0 Host Metadata Lookahead 阶段（2026-12-25）

### 12.1 来源

- 父提交：`c2b6d2e27c42138b3ca326587b31f9a5c28a7434`（P0 源基线）。
- P0 提交：`3f1290cc80f6e2f7cde9d10cbe9187e34459db5e`（`q4_meta_fast.py` + sitecustomize 安装块）；`b75b31d12dffaabf8fef7b604280b5db466664c0`（`q4_input_fast.py` + 双安装块）；`177f2cc7bec5f88dd8955d07129ad03f1a46b78a`（P0 报告与证据摘要）。
- 关联冻结基线：L15（q4mono `exp-mono-l15`，`4824363656cd3b1253b0e85791dc629edabcbae4`）、`exp-mono-exact-l5`（`276f04df90fd455e77a40191a0b2e2ee53a85fae`）；本阶段未覆盖。
- 基线数据：main 历史 Greedy 111.472 tok/s / 8.971 ms；同发布环境 `baseline_clean_off_256` 110.971 tok/s / 9.011 ms。

### 12.2 优化目标

在 BF16、gfx936 双卡、TP2、MTP K=2、FULL Graph 单请求稳态下，把 TP0 `exec_host_us` 从历史参考 13.256 ms 向 10.625 ms 压缩；预期消除每步 Python metadata 组构建（6 组 GDN/PLE/QSA metadata）、常量 H2D、临时张量分配与冗余拷贝，且不改变输出 token。

### 12.3 修改内容与技术原理

- `tools/cluster_shim/q4_meta_fast.py`（独立实现）：拦截 `MambaHybridModelState.prepare_attn`，命中条件为 FULL Graph、非捕获、`num_reqs=1`、`num_tokens=3`、`num_spec=2`、3×GDN + 1×PLE 与 QSA builder 形态匹配。缓存 GDN/PLE builder 持久 views 和常量；用单次 Triton `_q4_meta_fused_state_kernel` 完成 `aligned_state_indices` 到 `spec_state_indices_tensor` 与 `num_accepted_tokens` 的更新；QSA metadata 直接调用 `_build_qsa_metadata_kernel` 写持久 buffers 并构造 `QSAForwardMetadata`。所有不匹配/异常回退原实现。
- `tools/cluster_shim/q4_input_fast.py`（独立实现）：拦截 `GPUModelRunner.prepare_inputs`，命中 `VLLM_MOE_SKIP_PADDING=1`、`max_num_reqs=1`、单请求 3 token（1 bonus + 2 draft）、`idx_mapping=[0]`；跳过常量 H2D、`is_padding` 填充与 expanded 临时分配；合并 `_prepare_pos_seq_lens` + `_combine_sampled_and_draft_tokens` 为单次 Triton `_q4_input_fused_kernel`。不匹配/异常回退原实现。
- `tools/cluster_shim/sitecustomize.py`：增加 `Q4_META_FAST` / `Q4_INPUT_FAST` 安装块（默认开启）；未引入本地迁移/调试 hook。
- 未修改 `production_overlay/`、`src/`、算法或权重路径；未改变 NUMA/绑核、TP rank 对称性和 FULL Graph replay buffer 地址。

### 12.4 环境配置

- gfx936 2× DCU，DTK 26.04，PyTorch 2.10.0 (hip 6.3.26113)，vLLM 0.32.0 (+flagos)，BF16，TP2，MTP K=2，8192 上下文，FULL Graph，FP32 GDN 状态，单请求。
- 启动 env：`Q4_META_FAST=1 Q4_META_FAST_DBG=1 Q4_INPUT_FAST=1 Q4_INPUT_FAST_DBG=1`；同进程 A/B 使用 `Q4_META_FAST_TOGGLE=/tmp/q4_meta_fast_off`、`Q4_META_FUSED_TOGGLE`、`Q4_META_QSA_TOGGLE`；`Q4_INPUT_FAST` 代码支持 `Q4_INPUT_FAST_TOGGLE`，但当前生产启动未设置该 env，本次 A/B 通过重启前后进程对照。

### 12.5 性能结果

- `n=256` 生产服务（四行中位）：`baseline_clean_off_256` 110.971 tok/s / 9.011 ms；`p0_meta_v2_256` 110.561 / 9.045；`p0_input_256` **111.900 / 8.937**；历史 `final1.json` 111.472 / 8.971。
- Host ledger（TP0 中位）：`exec_host_us` 历史参考 13.256 → meta off 同进程 12.710 → meta on 11.986 → meta+input 双开 **11.581 ms**；`attn_metadata` 3.800→0.766 ms（同进程 on/off，-3.03 ms，但 `target_host` 吸收 +2.32 ms，exec 净降 0.72 ms）；`prepare_inputs` 1.583→0.365 ms（-1.218 ms）。
- GPU 侧：`step_gpu` 19.278（off）→19.052（on）→19.058 ms（双开），仍完全 GPU-bound；`performance_pass=false` 为绝对 e2e 阈值，不是正确性失败。

### 12.6 正确性结果

- `p0_meta_v2_256`、`p0_input_256`：`reference_exact=true`、`repeat_exact=true`；四行首差均为 `null`（256-token 冻结参考逐 token 一致）。
- n=128 运行 `repeat_exact=true`；`reference_exact=null`（该口径未验证 256 参考）。
- 未采用 1–3 ULP 容差降级，仍保持 token 级 exact；prefill/capture 按设计走 fallback。
- 跨请求隔离：本阶段未单列测试，标记 **UNKNOWN（未记录）**。

### 12.7 构建与运行

运行依赖为 Python shim，无需重新编译。部署至 release app 的 `tools/cluster_shim/` 后按第 4 节 env 启动；暖机后执行 `Q4_PORT=8117 ./bench.sh --verify p0_input_256 256`。同进程 A/B 方式见 `evidence/20261225_p0_host/P0_HOST_REPORT.md` §7。完整原始 JSON 保留在集群结果目录，仓库保存 `results_summary.json` + `ledger_summary.json` + 原始文件 SHA256。

### 12.8 已知问题

- `exec_host_us` 11.581 ms 未达 10.625 ms 目标；剩余 `sample_host_us≈6.22 ms`（verify 2.66、propose 1.97、head 0.52、commit 0.37）、`target_host≈8.54 ms`（GPU 等待）。
- GPU `step_gpu≈19.06 ms` 掩盖 host 收益，TPS 112 附近无结构性跃升；若 P1/P2 将 GPU 降到约 13 ms，host 可能成为新瓶颈。
- P0 未单独补跨请求隔离测试；仅覆盖严格单请求 MTP K=2/M=3 稳态形状。
- P1（非 MoE 全层跨段融合）尚未修改源码，仅有旧 trace 拆解与 GDN strided 设计；P2 MTP 尾段、P3 MoE 小核未实施。

### 12.9 最终状态

**PASS（正确性门禁）/ 性能阶段目标未达**：两项改动通过生产 `n=256` exact 双门禁并降低 host 开销，但未到 host 目标、未带来显著端到端吞吐提升；属于可回退的阶段优化，保留为后续 P1 的基线。

### 12.10 回滚方式

- 运行期：`Q4_META_FAST=0`、`Q4_INPUT_FAST=0` 后重启；或创建 `Q4_META_FAST_TOGGLE` / `Q4_META_FUSED_TOGGLE` / `Q4_META_QSA_TOGGLE` 文件。
- 源码：回退 `c2b6d2e27c42138b3ca326587b31f9a5c28a7434`，或 revert `3f1290cc80f6e2f7cde9d10cbe9187e34459db5e`、`b75b31d12dffaabf8fef7b604280b5db466664c0`。
- 冻结基线：L15 `exp-mono-l15` / `exp-mono-exact-l5`；发布件 `q4-release-20261220.tar.xz` SHA256 `196d3c8af980f4effe17f3d5769117729294e8bc0c456e9d87ed96ffca5ef80d`。
- 源文件 SHA256：`q4_meta_fast.py` `d4a985cd6af613468c83761bb685bf3e2d3cd13bb7ce7f84af5f743446cefcfa`；`q4_input_fast.py` `7b6739407782362beb2e3b330c5dcdcf47bcdb81c79d65946ee470f47c09725e`。

## 13. P1 GDN Strided 非连续 q/k/v/a 直读（2026-12-25 真机验证，2026-12-26 状态补记）

<!-- P1_GDN_STRIDED_STATUS_20261226 -->

### 13.1 状态结论

**EXPERIMENTAL（有效小样本性能进展，尚未达到生产集成/全部门禁）**。

在严格单并发、BF16、TP2、MTP K=2、n=256 口径下，GDN strided 路径取得可复现的小样本收益，有效运行的 `reference_exact` 与 `repeat_exact` 均通过。跨请求隔离、profiler copy/kernel 归因、长上下文/混合 batch、MTP 接受率，以及 Host P0 + GDN + Mono L15 集成仍未完成；因此不标记为最终 PASS，也不再继续该局部 kernel 的微调堆叠。

### 13.2 来源与提交

- 父分支/基线：`q4/tp2-single100-host-opt` P0 文档 tip `b5793547d0037f582bf682a2482361cfb4d32222`。
- P1 分支：`q4/tp2-single100-gdn-strided`。
- 发布提交：
  - `0019aee1d25a3a5e7d90e01175c0dbbaa38a9593`：新增 strided kernel。
  - `92524d8ad47304c9c269583ca0e4ac70d9559567`：q4acc 注入 patch、README 与等价测试。
  - `4f8cbfb9dc2acd2919637379e609f2257c48bf25`：P1 报告。
  - `2deb0a680015d1fd58a880d1dbcd39e854dff0a7`：A/B summary 与校验清单。
  - `da29bc83b17a4a56ceab3a6257a8176fdfd6b424`：干净克隆 SHA 清单修正。
- 完整生产快照与证据：`release_snapshots/20261225/q4acc/`、`release_snapshots/20261225/cluster_shim/`、`evidence/20261225_p1_gdn_strided/full_snapshot/`；强制归档 tip `a52628976ad43bc7c0f67572733db7b1ff01bca8`。
- 关联 q4mono 冻结基线：`exp-mono-l15=4824363656cd3b1253b0e85791dc629edabcbae4`、`exp-mono-exact-l5=276f04df90fd455e77a40191a0b2e2ee53a85fae`。本分支不含 q4mono L15 `.so`，不是 Host+Mono 集成验证。

### 13.3 修改内容与技术原理

- 新增 `tools/q4acc/q4_gdn_strided.py`：GDN decode 路径按非连续 stride 直接读取 q/k/v/a，减少为连续布局插入的 copy/concat kernel 与中间张量搬运。
- 修改 `tools/q4acc/adapt_single100.py`、`tools/q4acc/stage_single100.py`：从固定 SHA 的 site-packages 源复制并注入单 100 适配及 `Q4_GDN_STRIDED` 开关；误改的 production overlay GDN 文件已从备份恢复。
- 等价测试：`tests/q4acc/test_gdn_strided_equiv.py`，覆盖合成 H/HV 形状 16/16、8/16、16/32。
- “30 层、每层约 6 个 copy、约 180 次 kernel、潜在约 0.9 ms/step”仍是设计预期，尚未由生产 profiler 定量证实。

### 13.4 环境与开关

2× HCU/gfx936，DTK 26.04，Python 3.10.22，PyTorch 2.10.0+hyp，vLLM 0.32.0+flagos；BF16，TP2，MTP K=2，`max_num_seqs=1`，FULL_DECODE_ONLY，capture sizes `[1,2,3]`。

关键环境：`VLLM_GDN_DECODE_KERNEL=triton`、`Q4_GDN_SIGMOID_NORM=1`、`Q4_GDN_SPEC3=0`、`Q4_GDN_EMPTY=1`、`Q4_GDN_STRIDED=1/0`；P0 同链路保留 `Q4_META_FAST=1 Q4_INPUT_FAST=1 Q4_LEDGER_RECORD=0`。

### 13.5 性能结果

有效 on→off→反向 on 重启 A/B（n=256，单并发）：

| 条件 | Run | 两次 TPS / TPOT | 均值 |
| --- | --- | --- | --- |
| ON | `single100.pUTsUh3m` | 114.502 / 8.733 ms；114.461 / 8.737 ms | 约 114.593 TPS / 8.727 ms |
| OFF | `single100.qi58qMuy` | 111.332 / 8.982 ms；111.275 / 8.987 ms | 约 111.304 TPS / 8.985 ms |
| 反向 ON | `single100.76AZbNAg` | 114.720 / 8.717 ms；114.688 / 8.719 ms | 方向可复现 |

小样本均值约 **+2.96% TPS、−2.87% TPOT**，每 token 约节省 0.258 ms。按 MTP 每步 2.125 个有效 token 估算约 0.55 ms/step；这是换算估计，不是 profiler 实测，也不能与 P0、L15 或其他重叠收益相加。`performance_pass=false` 是绝对 e2e/128-token 窗口阈值未过，不是 token exact 失败。

### 13.6 正确性与失败实验

- 有效 ON/OFF/反向 ON：`reference_exact=true`、`repeat_exact=true`。
- 合成 H/HV 16/16、8/16、16/32：输出差与 state 差均为 0。
- 失败并排除：
  - `single100.LZSuKy7V`：精简 kernel 后 launch 参数与 FULL Graph capture 不匹配，启动失败。
  - `single100.4K9yqHnx`：循环未按 token 推进 state index，导致 `reference_exact=false`、`repeat_exact=false`；其表面 142.452 TPS 为无效数据，禁止作为收益引用。
- 跨请求隔离、abort/slot 复用、交错请求、多并发、prefill/普通 decode/混合 batch、长上下文、MTP 接受率和长期稳定性仍为 UNKNOWN/PENDING。

### 13.7 构建、运行与回滚

- 等价测试：`python -m pytest tests/q4acc/test_gdn_strided_equiv.py`。
- 部署由 `tools/q4acc/stage_single100.py`、`adapt_single100.py` 完成；服务使用 `/root/q4-release/stop.sh`、`/root/q4-release/start.sh`，健康检查 `http://127.0.0.1:8117/health`。
- 运行期回滚：`Q4_GDN_STRIDED=0` 后重启；恢复 `adapt_single100.py.bak_strided_20261225_224813` 与 `stage_single100.py.bak_strided_20261225_224813`，或 revert P1 提交。
- SHA256：
  - `q4_gdn_strided.py`：`409824a66a43a17640a4fbd53a44678c59a35bb97de2bbd2d4e0334c76e8a7ed`
  - `adapt_single100.py`：`bf9151934a592c01af030beb219378505a79f9b6887381cae00796b4f6cea10b`
  - `stage_single100.py`：`615f2175df87ad6ff8874ce95376580eaf7810a5e170e1cf9154ca0c654f73ed`

### 13.8 下一步门禁

先补跨请求隔离、abort/slot 复用和交错请求；再用生产 profiler 核对 copy kernel 减少量、新增 strided load/LDS/计算开销与 step GPU 变化；随后建立 Host P0 + GDN Strided + Mono L15 集成分支。GDN 局部微调冻结，重心转向 GDN→HC 零拷贝、kernel boundary 消除和 Mono 整层编排。

### 13.9 Source Provenance 增量

`q4_gdn_strided.py` 是面向本项目生产调用路径的独立 Triton 实现，语义参考固定版本 vLLM GDN 层与 flash-linear-attention `fused_sigmoid_gating.py`；vLLM `0.32.0+flagos` 的精确上游 commit 为 `UNKNOWN`。未声称逐行复制上游代码；详见 main `docs/UPSTREAM_PROVENANCE.md`。
