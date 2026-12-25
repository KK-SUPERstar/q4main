# BRANCH_README — q4/tp2-single100-host-opt

## 1. 来源

- 父分支：`main`。
- 当前 tip：`96a2ff4f685164b2d0eec3c80f86f727181e9095`，与 `main` tip 完全相同（`git diff main...branch` 为空）。
- 基线/合并：本分支承载 2026-12-20 host-opt 线；其优化提交 `47b77ee86374598792b5eff192092d89a751388d`（R37）通过 `be4c8699b837ecb8136b11c9ec96be566b52b322` 合并进 `main`；`215729d`、`b6af7a8` 的 README 实测数据随后也已在 main。
- 关联标签：无（q4main 当前无 Git tags；历史冻结标签见 main `docs/BRANCH_INDEX.md`）。

## 2. 优化目标

- 在 gfx936 双卡 BF16 TP2 单请求上突破 100 tok/s：压缩 host 输入准备、NUMA rank 偏斜、`lm_head`、GDN fill kernel 和 flag_gems copy 开销。
- 预期：从 runK 的约 67 tok/s 推到 100+；保持 BF16 权重/FP32 GDN 状态和 token 级数值一致性。

## 3. 修改内容

- `tools/cluster_shim/` 运行时注入模块：`q4_runtime_numa.py`（按 rank 绑定 NUMA node + membind，兼容官方 numa 参数）、`q4_host_fast.py`（prepare_inputs / VocabParallelEmbedding 快路径）、`q4_head_fast.py`（lm_head Triton BM16/BN32/BK256/warps4 + draft GEMV split-K）、`q4_gdn_fast.py`（core_attn_out zeros→empty，消 30 个 fill kernel）、`q4_moe_tune.py`（tile 证据）、`q4_attn_fast.py`、`sitecustomize.py`。
- 证据：`evidence/20261220/`（压测 JSON、日志、配置、模块表）；`README.md` 记录优化路径、关键单点与已否决项。
- 未修改 `src/` 主线算法源码；2026-12-25 文档审计仅新增 `BRANCH_README.md`，未改算法源码。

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

- 本分支与 main 完全同步，无独有代码；不应继续在该分支落后开发，后续工作以 main 为准。
- 200 tok/s 未达；`performance_pass=false` 为绝对阈值口径；跨请求隔离未在本分支单列。
- 权重、发布包和完整 site-packages 在仓库外，需外部准备。

## 9. 最终状态

**PASS**（已合并的稳定基线分支；111.472 tok/s，双门禁通过）。

## 10. 回滚方式

- 回滚/对齐到 `main` tip `96a2ff4f685164b2d0eec3c80f86f727181e9095`，或性能基线提交 `47b77ee86374598792b5eff192092d89a751388d`。
- 运行时开关：`Q4_RUNTIME_NUMA=0` 等按模块独立开关关闭；发布件 `q4-release-20261220.tar.xz` SHA256 `196d3c8af980f4effe17f3d5769117729294e8bc0c456e9d87ed96ffca5ef80d`。
- 无独立冻结 tag；索引见 main `docs/BRANCH_INDEX.md`。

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

- 本分支在本次审计时与 `main` 源码树一致（已通过 `be4c869` 合并），没有额外引入的外部代码；Source Provenance 与 `main` 完全相同，直接引用本索引第 2 节。
- `production_overlay/vllm/models/qwen4_exp/amd/ops/` 下 12 个本地新增文件不属于 vLLM 上游代码；`qsa_topk_amd.py` 的 FlagGems 归属待逐行核实。
- 仓库无项目级 `LICENSE` / `THIRD_PARTY_NOTICES`；vLLM 覆盖文件的修改声明、glog/msgpack 许可文本、完整上游 commit 与 DTK 许可为待补项（索引第 5 节）。
