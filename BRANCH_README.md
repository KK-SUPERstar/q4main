# BRANCH_README — q4/mono-l15

## 1. 来源

- 父分支：`main`；父提交/merge-base：`96a2ff4f685164b2d0eec3c80f86f727181e9095`。
- 当前 tip：`3f1c2449b09927216221df277012a79468c50735`；本分支提交：`c955101` handoff、`ee25d62` 修正归档 SHA、`46da637` runtime/HC、`435976c` GDN/split launcher、`1943410` MoE/Shared chain、`ec49996` 删除占位文件、`3f1c244` 清单/构建脚本。
- 源 q4mono 历史：L15 commit `4824363656cd3b1253b0e85791dc629edabcbae4`（轻量 tag `exp-mono-l15`）；正确性回退基线 `276f04df90fd455e77a40191a0b2e2ee53a85fae`（annotated tag `exp-mono-exact-l5`）；失败实验 `0365a5ed34027bb8d22bb4c33caa7bd9afc3e30f`（轻量 tag `exp-mono-prod-117tok`，父 `07ec1f1deca890095ae09bea6cdcdd1b05a0d462`）。
- 关联标签：q4main 无 Git tags；冻结/实验 tag 索引见 main `docs/BRANCH_INDEX.md`。

## 2. 优化目标

- 把 gfx936 BF16 Monokernel 第二核（HC MLP → MoE/Shared 融合段）接入 TP2 生产调用链，消除 MoE 段串行/重复计算，同时保持与生产 Triton/FlagGems 逐位等价的数值语义。
- L15 目标：在 exact_l5 正确性基线上只优化 `moe_seg2_chain.inc` 的 routed `du_mma` 权重加载与 down 归约并行度，突破历史正确性通过最好成绩 111.472 tok/s，不追求未受控的 117 tok/s 数值漂移路径。
- 预期：单层 M=3 MoE 核从 exact_l5 180.2 µs 降到约 161.6 µs，整链 TPS >111.472，且 MTP 接受率不变。

## 3. 修改内容

- `monokernel/src/mono_runtime.cuh`（运行时/launch 封装）、`hc_seg.inc`（HC 段）、`gdn_seg1_m_chain.inc`（GDN 段）、`moe_seg2_chain.inc`（MoE/Shared 段）、`mono_layer_split.hip`（split-layer 入口）。
- 数值修复（exact_l5）：`hc_seg.inc` 的 HC S2 用 `__fmul_rn` + 内联 asm 屏障 + `__fadd_rn` 阻断 dcc 隐式 FMA；routed up/gate/down 使用与 FlagGems `tl.dot` 等价的 `du_mma`（16×16×16 BF16→FP32，K16 自然顺序 FP32 累加链），通过合并 `uint2` 加载 + `__shfl(..., src_lane, 64)` lane 置换直接构造 fragment，不改变算术顺序。
- L15 修改：仅 `moe_seg2_chain.inc`。S1 routed up/gate 权重加载由 `uint2`（8B/lane）改为 `uint4`（16B/lane，覆盖两个 K16 step，4 lanes/row 合并 64B），保留 PF=16 与 L2 下一块预取；S2 routed down 用 8 个 wave64 并行计算同一 `(m,n0)` 输出 tile 的 8 个 TOPK slot，写共享 `mmac_sm`，wave0 按 `j=0..TOPK-1` 原始顺序归约；权重同为 `uint4` 双 K16-step 加载。Kernel launch 数与 HBM 总读写字节量未增加。
- 构建/证据：`monokernel/build/build_l15.sh`、`monokernel/README.md`、`monokernel/evidence/SHA256SUMS.l15`、`SHA256SUMS.exact_l5`、`exact_l5_FIX_NOTE.txt`、`docs/monokernel_handoff_20261225.md`。
- 未修改 `src/` 其他生产文件；本审计未修改任何算法源码。

## 4. 环境配置

- 硬件：2× Hygon HCU `gfx936`，BF16 真实权重（105.84 GiB），FP32 GDN 状态。
- 软件（base1220 环境）：Python 3.10.22、PyTorch 2.10.0（hip 6.3.26113）、vLLM 0.32.0（+flagos）、DTK 26.04；ABI 见 main `docs/ABI_FREEZE.md`。
- 并行/推理参数：TP2，MTP K=2，FULL_DECODE_ONLY，max_len 8192，`max_num_seqs=1`，单请求；base1220 服务端口 8117，mono 实验端口 8118。
- mono overlay 开关：`Q4_MONO_MODE=hybrid Q4_MONO_SEGMENTS=moe Q4_MONO_HYBRID_MAX_M=4`；`Q4_MONO_SPLIT_LIB` 指向冻结库；`Q4_RUNS`/`Q4_TRITON_CACHE_DIR` 指向独立工作目录。

## 5. 性能结果

口径：256-token 真实生产 benchmark，相同输入/MTP K=2/FULL Graph/上下文，四轮取中位；只计 decode（`performance_pass` 另含 TTFT/e2e 绝对阈值）；须 reference_exact + repeat_exact。

| 版本 | TPS 中位 | TPOT 中位 ms | E[tokens]/event（四行） | 结论 |
|---|---:|---:|---|---|
| base1220（正确性 PASS） | 100.909 | 9.910 | 2.429 / 2.125 / 2.008 / 2.429 | 参照 |
| exact_l5（正确性 PASS） | 105.630 | 9.467 | 2.429 / 2.125 / 2.008 / 2.429 | 冻结回退基线 |
| L15 第一轮 | 111.239 | 8.990 | 2.429 / 2.125 / 2.008 / 2.429 | PASS |
| **L15 第二轮** | **111.577** | **8.962** | **2.429 / 2.125 / 2.008 / 2.429** | **交付候选** |

- L15 第二轮 TTFT 四行：2455.49 / 499.34 / 462.50 / 500.40 ms（中位约 499.87 ms；首行存在冷启动长尾）；第一轮 1271.68 / 498.74 / 430.46 / 506.06 ms。
- 相对 base1220：TPS +10.57%、TPOT −9.57%；相对 exact_l5：TPS +5.63%、TPOT −5.33%；相对历史 111.472：+0.09%。
- 单层 M=3 真机：exact_l5 180.2 µs → L15 161.6 µs（−18.6 µs / −10.3%）；L15 单层核 clean 162.3 µs 校准。
- 全链路 profiling（L15，27 稳态 FULL decode 步）：GPU 中位 19.044 ms/step（target 15.825 + sample 3.056），TP0 host wall 17.439 ms；每层 408.2 µs，其中 `hc_moe_kernel` 157.5 µs（38.6%，含 HC MLP 36.5、barrier 4.7、MoE body 118.2 µs），非 MoE 侧 889 device 事件/40 层仍是串行碎片；200 tok/s 预算 E=2.125 需 step ≤10.625 ms。
- `performance_pass=false`：L15 第二轮 row0 出现 48.658 ms 长尾，`min_e2e_tps=55.395`；base1220 同样为 false，属于绝对 e2e 阈值而非相对基线或正确性失败。
- 失败实验（117.476 tok/s）：`reference_exact=false`（首差 45/10/3/45），仅作实验成绩，不得交付。

## 6. 正确性结果

- 全量 dump 验证 `verify_newlib_dump.py`：**PASS**，`DONE diff_files 0`（328 文件，r0/r1 × L0..L40 × c0..c3；10 行 ALLREDUCE 为旧 live dump 基线假差异，NEW/REF 数值相同且最终判据通过）。
- 生产 token gate 6 案例（short_greeting / count_1_100 / code_step / long_output_256 / token86_regression / long_context_retrieval）：**PASS**，6/6 `token_eq=true`、`content_eq=true`，`max_abs_logprob_diff=0.0`。
- `reference_exact=true` / `repeat_exact=true`（四轮首差 null；row0/row3 SHA 一致）。
- 跨请求隔离 A→B→A→C→A：**PASS**，A1/A2/A3 token/content/logprob 一致，`logprob_max_abs_diff=0.0`，`ok=true`。
- exact_l5 同样通过上述门禁；117.476 实验 `reference_exact=false`，不纳入交付。
- 数值容差：当前采用 token/逐位一致门禁与 logprob 差值 0.0 门禁，未另设宽松 atol/rtol。

## 7. 构建与运行

- 编译（CPU 侧即可，不需 GPU）：`bash monokernel/build/build_l15.sh`；命令含 `/opt/dtk/bin/hipcc -O3 --offload-arch=gfx936 -shared -fPIC -I monokernel/src monokernel/src/mono_layer_split.hip`；输出预期 SHA256 `5883654cc5a2347da9aa67591052837f054fe86550e912132ec9ff739cf9d216`。
- exact_l5 冻结库：SHA256 `17119e10f1781ead882a70ac9dd23f98021aca20ed276099f43ab5a33591fc32`；构建清单在 `monokernel/evidence/SHA256SUMS.exact_l5`。
- 运行：保留 base1220 在 8117 稳定服务，实验用 8118 + `Q4_MONO_MODE=hybrid Q4_MONO_SEGMENTS=moe Q4_MONO_HYBRID_MAX_M=4` 和 `Q4_MONO_SPLIT_LIB` 指向对应 `.so`；测试脚本/完整报告当前保存在 q4mono 本地与证据包（见 §8），未覆盖生产 site-packages/权重/缓存。
- 基准：`bench_tpot_dist.py --n 256 --verify <tag> 256`（带 `--verify` 时逐 token 校验）。

## 8. 已知问题

- 当前 `q4/mono-l15` 分支只入库 handoff、src、build script、清单；生产接线 Python（`q4_mono_hybrid.py`、`vllm_weight_alias.py`）、测试程序（`verify_newlib_dump.py`、`hc_token_gate.py`、`cross_request_isolation.py` 等）和完整报告仍在本地 q4mono/证据包，需后续补齐（原整合任务的未完成项）。
- **GitHub 源码哈希审计偏差**：`mono_layer_split.hip`、`hc_seg.inc`、`moe_seg2_chain.inc` 与 L15 本地/清单 SHA256 完全一致；`mono_runtime.cuh` GitHub blob SHA256 `2d66a4efba4a93cc6ab80a90038054ad774be0b37d44ec0e92f60d9d6b9ac297` vs 本地 `26758e79f9f2995e38a9836a8958e25e89f212979717077d0a84955ee6b364b0`，`gdn_seg1_m_chain.inc` GitHub `a0d49214de18fcd0e9b32c7f00e6da9f01e7fc148ff73b7c5e725da2ece0a757` vs 本地 `af018d5db6632c6b6c94cdd5e108bd042c51995db9597573140bdf863f4c5024`；两者仅文件末尾多 1 个换行（1 byte），代码行 diff 为空。未修改源码，复现构建前需按清单去除末尾换行或核对 blob。
- `performance_pass=false`（绝对 e2e 阈值，含首请求长尾）；L15 第二轮 row0 48.658 ms 长尾、min_e2e_tps=55.395；第一轮 row0 TTFT 1271 ms，第二轮 row0 TTFT 2455 ms。
- 200 tok/s 未达成：GPU 至少需再砍约 8.4 ms，host wall 需从 17.44 ms 砍到 ≤10.6–12.1 ms；当前只融合 MoE 段，非 MoE 889 事件/40 层；`hc_moe` 内部 top-k 14.8 µs 为依赖链，MoE 子段现实回收约 1.0–1.5 ms/40 层（乐观 1.8–2.0 ms），旧 3.85 ms 口径已作废。
- 无 rocprof/DRAM counter（容器只有 hipprof 且已知失真），带宽为推导估算；profiling trace 有约 +3.2% 扰动，绝对性能只认干净 bench + ledger。
- 实验 GPU 容器 `[REDACTED_HOST]:[REDACTED_PORT]` 在 2026-12-25 约 17:10 后认证失败；冻结 l5/l15 `.so` 与源码/报告已在本地证据包和完整归档中，当前远程服务状态不可复查（断连前 base1220 8117 health=200）。
- q4main 无 tags；`exp-mono-*` tag 在 q4mono，handoff 将 `exp-mono-prod-117tok` 写成 `07ec1f1`，实际 tag 指向冻结提交 `0365a5e`（父 `07ec1f1`）。

## 9. 最终状态

**PASS**（L15 正确性全门禁通过并达到 111.577 tok/s；`performance_pass=false` 仅绝对 e2e 阈值；117.476 实验为 FAIL，禁止交付）。

## 10. 回滚方式

- 回退到 exact_l5 冻结基线：q4mono commit `276f04df90fd455e77a40191a0b2e2ee53a85fae`（tag `exp-mono-exact-l5`），库 SHA256 `17119e10f1781ead882a70ac9dd23f98021aca20ed276099f43ab5a33591fc32`；`Q4_MONO_SPLIT_LIB` 指向 `libq4layersplit_moex14.so`。
- 回退到 base1220：停止 8118 实验服务，恢复 8117 稳定服务（断连前已确认 health=200；`restore_base_workspace.sh`/`restore_base.sh` 在证据包/工作区）。
- 代码回退：`q4/mono-l15` 回到父提交 `96a2ff4f685164b2d0eec3c80f86f727181e9095`；L15 源码锚点 `4824363656cd3b1253b0e85791dc629edabcbae4`，库 SHA256 `5883654cc5a2347da9aa67591052837f054fe86550e912132ec9ff739cf9d216`。
- 证据归档：`q4mono_handoff_full_20261225.tar.gz` SHA256 `454c62f28d4cba464d05a51d149db2c00b0f543170a988a5ad8f05465fb6cafb`。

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

`q4/mono-l15` 特有范围（Monokernel）：

| 模块/目录 | 上游来源 | 版本/commit | 引用类型 | 许可证 |
|---|---|---|---|---|
| `monokernel/src/mono_runtime.cuh`、`hc_seg.inc`、`gdn_seg1_m_chain.inc`、`moe_seg2_chain.inc`、`mono_layer_split.hip`；`monokernel/build/build_l15.sh` | **未发现可确认的公开上游仓库/commit** | 内部 L15 `4824363656cd3b1253b0e85791dc629edabcbae4`；exact_l5 `276f04df90fd455e77a40191a0b2e2ee53a85fae`（q4mono） | 独立实现 + 语义参考（FlagGems/Triton 生产数值口径）；概念层面参考 persistent/monokernel 编排 | 仓库根无 `LICENSE`；内部代码许可 `UNKNOWN`；不能声称“官方源码移植” |

- 关键函数：`l15_init`/`l15_acquire`/`l15_release`/`l15_barrier_*`/`l15_epoch`（runtime）、`hc_exec`/`hc_t3_*`、`gdn_exec`/`gdn_core_gemv_chain`、`moe_exec`/`moe_core_expert`、`mono_layer_split`。
- 外部来源：文件内没有上游 URL、第三方版权头、SPDX 或外部命名空间；公开资料中的 AMD vLLM `--monokernel`（FlyDSL）等只作术语/概念背景，与本分支 HIP C++ 源码无拷贝证据。故第 2.8 节将其标为**独立实现、外部来源 UNKNOWN**。
- 除 `monokernel/**` 外，本分支继承 `main` 的 vLLM、vllm-plugin-FL、FlagGems、Triton/FlagTree、HIP/DTK、BoltOPs、msgpack、glog、GCC 来源关系；`q4main` 的 `third_party/boltops` 等同样存在。`q4/mono-l15` 未引入 FlyDSL、GPUWorks、AITER、CUTLASS/CuteDSL、Halo/Modular 源码。
- 对外分发前必须解决项目级许可证与 Monokernel 来源标注；回滚/冻结对应关系见本 README 第 10 节与 `docs/BRANCH_INDEX.md`。
