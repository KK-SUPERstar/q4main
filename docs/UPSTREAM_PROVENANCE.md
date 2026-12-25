# q4main 上游来源与参考实现审计（UPSTREAM PROVENANCE）

- 审计日期：2026-12-25（CST）
- 审计范围：`KK-SUPERstar/q4main` 的 `main`、`q4/tp2-single100-host-opt`、`q4/tp2-runtime-numa-runK`、`q4/mono-l15`，以及 q4mono 中的 `exp-mono-*` 冻结标签。
- 审计基线：
  - `main`：`856cf1f9d83d6a8dda985c44629b132acb0d8f9f`
  - `q4/tp2-single100-host-opt`：`493894fe7d63633c2129e65eae449cb859fb4543`
  - `q4/tp2-runtime-numa-runK`：`685173c874d8aa63aaf60b280a0986c2d63d547e`
  - `q4/mono-l15`：`27cff10d5f469fa596b9ea233753158aeb03fd35`
- 审计方式：只读检查仓库源码头、目录结构、`VENDOR.md`、已入库文档与运行证据；核对上游公开仓库的许可证文件。**未重新运行 GPU 性能测试，也未修改算法源码。**
- 证据边界：本仓库没有为所有外部依赖固化“上游完整 40 位 commit”；未记录或无法核对的 SHA 一律写为 `UNKNOWN`，不推测、不补造。运行期版本号里的短哈希（如 `g4856534`）只按短哈希记录，不能当作完整上游 SHA。

## 0. 分类口径

| 标签 | 含义 | 是否属于“实际引入代码” |
|---|---|---|
| 直接引用 | 源文件或二进制按原样进入本仓库，通常带上游许可证/版权头 | 是 |
| 移植改造 | 复制上游文件后做本地修改，或按上游实现改写 | 是（需保留上游许可证与修改声明） |
| 运行时依赖 | 不在仓库内复制源码，只 `import`/动态链接已安装的上游包或库 | 否（但分发二进制/环境时仍需遵守上游许可证） |
| 语义参考 | 不复制代码，按上游的运算顺序、tiling 或数值口径重写 | 否（若未来复制代码，必须重新审计） |
| 算法/概念借鉴 | 只阅读文档、论文或公开实现，用于架构选型 | 否 |
| 独立实现 | 仓库内自行实现，未发现上游源码复制或移植证据 | 否（本仓库自有代码） |

本审计中“确认”与“待核实”的边界：

- **已确认**：仓库中实际存在文件、版权头、许可证文本、`VENDOR.md`、或公开上游仓库的许可证文件。
- **待核实 / UNKNOWN**：仅有运行期版本字符串、安装目录日志、文档引用，缺少完整上游 commit、逐文件 diff 或上游 `LICENSE` 对应版本。

---

## 1. 总览矩阵

| 外部项目 | 上游公开仓库 | 记录到的版本 | 上游 commit SHA | 本仓库中的关系 | 许可证（已核对） | 代码位置 |
|---|---|---|---|---|---|---|
| vLLM | https://github.com/vllm-project/vllm | `0.32.0+flagos` | `UNKNOWN`（部署快照 `qwen4_vllm@05dcde6f9180e8d6108e459cb472431d4448988e`，非上游 SHA） | 移植改造：16 个带 vLLM Apache 头的覆盖文件 + 3 个针对已安装 vLLM 的补丁 | Apache-2.0 | `production_overlay/vllm/**`、`ops/gfx936/patches/**` |
| vllm-plugin-FL（FlagOS） | https://github.com/flagos-ai/vllm-plugin-FL | `0.5.0.dev0+g4856534.d20261125.dtk26.4` | 短哈希 `4856534`；完整 SHA `UNKNOWN` | 移植改造：2 个覆盖文件 | Apache-2.0 | `production_overlay/vllm_fl/**` |
| FlagGems | https://github.com/flagos-ai/FlagGems | `5.4.0` | `UNKNOWN` | 运行时依赖 + 语义参考 + 1 个文件自述基于 FlagGems 的移植改造 | Apache-2.0 | `qsa_topk_amd.py`、`gdn_sigmoid_norm.py`、`q4_head_fast.py`、`q4_moe_tune.py` 等 |
| FlagTree | https://github.com/flagos-ai/FlagTree | `0.7.1a1+hcu3.6` | `UNKNOWN` | 运行时依赖（Triton/HCU 构建） | MIT | 环境依赖，仓库未复制源码 |
| Triton | https://github.com/triton-lang/triton | `3.6.0+das185.dtk2604.torch2100.2608131719.gb796b1` | 构建串 `gb796b1`；上游完整 SHA `UNKNOWN` | 运行时依赖 + 独立 Triton kernel | MIT | `production_overlay/**`、`tools/cluster_shim/*.py` |
| HIP / ROCm | https://github.com/ROCm/HIP | HIP runtime `6.3.26113`；DTK `26.04-rc4` | `UNKNOWN` | 运行时/SDK 依赖 + 独立 HIP kernel；DTK 的 `du_mma.h` 不在仓库内 | HIP：MIT；DTK：`UNKNOWN`（厂商许可，需另行确认） | `ops/gfx936/lib/*.hip`、`monokernel/src/**` |
| BoltOPs | https://github.com/HYGON-AI/BoltOPs | pinned commit | `8b2a68f5cc28900fdaae729904d3406429989b8f` | 直接引用（整仓 vendored，1095 文件）+ 默认关闭的 dispatch 适配器 | MIT（随仓附 `LICENSE`） | `third_party/boltops/**`、`runtime/q4runtime/boltops_dispatch.py` |
| FlyDSL | https://github.com/ROCm/FlyDSL | 未安装 | `UNKNOWN` | 仅研究/未引入；运行环境无 `aiter_flydsl` | Apache-2.0（Copyright 2025 FlyDSL Project Contributors） | 无源码；仅文档提及 |
| Monokernel | 未确认外部仓库 | 内部 L15 / exact_l5 | 外部 commit `UNKNOWN` | 独立实现（概念层面的 persistent kernel）；**不能确认是外部“官方源码移植”** | 仓库根目录无 `LICENSE`；内部代码许可 `UNKNOWN` | `monokernel/**`（仅 `q4/mono-l15` 及 q4mono） |
| GPUWorks | https://github.com/flitai-io/gpuworks | 未安装 | `UNKNOWN` | 仅研究/配置对照，未引入代码 | Apache-2.0（仓库页标注；本项目未逐文件审计） | 无源码；`docs/GPUWORKS_*.md` |
| AITER | https://github.com/ROCm/aiter | 未安装 | `UNKNOWN` | 上游 vLLM 的后端挂钩；未引用其源码 | MIT | 无源码；仅文档/上游 vLLM 引用 |
| CUTLASS / CuTe DSL | https://github.com/NVIDIA/cutlass | 未安装/未使用 | `UNKNOWN` | 仅研究；失败排查对象，未引入 | BSD-3-Clause（上游项目口径；本项目未审计） | 无源码；`docs/CUTLASS_*.md` |
| FLA / Mamba（经 vLLM third_party） | 随 vLLM 分发，独立 FLA 上游未固化 | 随 `vllm 0.32.0+flagos` | `UNKNOWN` | 语义参考：自研 GDN 核按 `fused_recurrent_*` + `causal_conv1d_update` 语义重写 | 以 vLLM 分发包为准；FLA 单独许可证未审计 | `ops/gfx936/lib/q4_gdn_conv_scan.hip` 注释 |
| Halo / Modular MAX | https://github.com/whitecircle/halo / https://github.com/modular/modular | 未记录 | `UNKNOWN` | 仅设计对照，未引入 | `UNKNOWN`（未审计） | `docs/evidence/flagos/flagos_mapping.md` |
| msgpack-c | https://github.com/msgpack/msgpack-c | `cpp-3.3.0` | 以 release tar 追溯；git SHA 未记录 | 直接引用：conda-forge 解包的库与头文件 | Boost Software License 1.0 | `vendor/src/msgpack/**`、`libs/msgpack/**` |
| glog | https://github.com/google/glog | `0.6.0` | 源码 release `v0.6.0`；未记录 git SHA | 直接引用：上游源码 + CMake 构建出的 `libglog.so.1` | BSD-3-Clause | `vendor/src/glog-0.6.0.tar.gz`、`libs/glog1/**` |
| GCC libstdc++ | https://ftp.gnu.org/gnu/gcc/gcc-13.3.0/gcc-13.3.0.tar.gz | GCC `13.3.0`（conda-forge 包） | conda-forge recipe commit `8853ee7c0d15a9a73b35503c384f5894cf38c379` | 直接引用：运行时 `.so` 固定副本 | GPL-3.0 + GCC Runtime Library Exception 3.1 | `libs/gcc13/**` |
| PyTorch | https://github.com/pytorch/pytorch | `2.10.0+das.opt1.dtk2604.2608131652.g28498c` | 构建串 `g28498c`；完整 SHA `UNKNOWN` | 运行时依赖 | BSD-3-Clause | 环境依赖，仓库未复制源码 |

---

## 2. 实际引入/改造的代码

### 2.1 vLLM `0.32.0+flagos`

- 上游：https://github.com/vllm-project/vllm
- 版本：`0.32.0+flagos`（`acceptance/reports/baseline_freeze_bf16_tp2.json`、`docs/evidence/flagos/flagos_mapping.md`）
- 上游 commit：`UNKNOWN`。部署快照 `qwen4_vllm` 在 `docs/evidence/PROVENANCE.json` 中记录为 `05dcde6f9180e8d6108e459cb472431d4448988e`，这是内部生产快照，不等同于 `vllm-project/vllm` 上游 SHA。
- 许可证：Apache-2.0。16 个覆盖文件保留 `# SPDX-License-Identifier: Apache-2.0` 与 `Copyright contributors to the vLLM project` 头。
- 关系：**移植改造**。原文件从部署环境复制到 `production_overlay/vllm/**` 后做本地接线；没有保存“上游原始文件 vs 本地文件”的逐行 diff 快照，因此本地改动范围按文件内 `Q4_*` 标记与注释核对，而非上游 diff 证明。

| 文件（`production_overlay/` 下） | 上游参考函数/类 | 本地改动与创新 | 关系 |
|---|---|---|---|
| `vllm/model_executor/layers/fused_moe/unquantized_fused_moe_method.py` | `UnquantizedFusedMoEMethod.apply_monolithic` | `_q4_moe_fused_fn`、`moe_monolithic_attempt` 接入自研 HIP MoE（R16 单调用融合），失败可回退 vLLM 原路径 | 移植改造 |
| `vllm/model_executor/layers/fused_moe/routed_experts.py` | `RoutedExperts.weight_loader`、`load_weights` | 为 Qwen4 专家权重重排与本地间接索引布局提供加载适配 | 移植改造 |
| `vllm/model_executor/layers/logits_processor.py` | `LogitsProcessor._apply_head` | `_q4_gemv_head_fn`、`Q4_GEMV_HEAD_DISPATCH` 接入 NT 布局 BF16 GEMV | 移植改造 |
| `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` | `QwenGatedDeltaNetAttention`、`ChunkGatedDeltaRule` | `_q4_gdn_fused_fn`、`Q4_GDN_FUSED` 接入 `gdn_conv_scan_decode`；保留 FlashInfer/CuteDSL/AITER-FlyDSL 回退分支 | 移植改造 |
| `vllm/models/qwen4_exp/amd/model.py` | `Qwen4ExpForCausalLM`、`Qwen4ExpDecoderLayer` | 启动时执行 `Q4_DISPATCHER_BOOT_CHECK`、`Q4_HC_BOOT_CHECK`、`Q4_MOE_BOOT_CHECK`；接入 AMD/QSA 路由 | 移植改造 |
| `vllm/models/qwen4_exp/amd/qsa.py` | `Qwen4ExpQSAFlashAttentionImpl.forward_qsa`、`Qwen4ExpQSAAttention` | 去 CUDA 专属路径，使用可用的 Triton QSA 与本地 dispatcher | 移植改造 |
| `vllm/models/qwen4_exp/amd/hyperconnection.py` | `GatedResidual.mix`、`combine` | `Q4_HC_*` 开关、HIP 候选路径与逐位回归保护 | 移植改造 |
| `vllm/models/qwen4_exp/amd/low_latency_gemm.py` | `_SplitKGemvLinearMethod.apply` | `enable_qwen4_exp_low_latency_gemm` 安装 Split-K GEMV 包装 | 移植改造 |
| `vllm/models/qwen4_exp/common/qsa_cache.py` | `build_qsa_metadata_triton`、`QSAMetadataBuilder.build` | 本地缓存布局与 Triton metadata builder；`Q4_QSA_INPLACE_META` 默认关闭 | 移植改造 |
| `vllm/models/qwen4_exp/__init__.py` | Qwen4 模型包入口 | 按平台/版本延迟导出 | 移植改造 |
| `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py` | QSA warmup | 适配 Hygon 的 QSA Triton 预热；含 `Q4_QSA_DECODE_TOPK` | 移植改造 |
| `vllm/v1/worker/gpu/model_runner.py`、`input_batch.py`、`sample/sampler.py`、`async_utils.py` | vLLM v1 GPU worker 对应类/函数 | 运行时快路径、异步输出槽与元数据优化；`Q4_RUNTIME_ASYNC_*` 开关 | 移植改造 |

另有 3 个针对**已安装 vLLM 包**的运维补丁，未以完整文件形式入库，而是以 patch 文本保存：

- `ops/gfx936/patches/0001-rotary-import.patch`：`vllm/model_executor/layers/rotary_embedding/common.py`，把 `vllm_flash_attn` 导入改为 `flash_attn`（ROCm 无 `_vllm_fa2_C`）。
- `ops/gfx936/patches/0002-indexer-topk-torch-fallback.patch`：`vllm/model_executor/layers/indexer_topk.py`，新增 `_q4_torch_persistent_topk`，在缺少 `vllm._C` 时回退到 `torch.topk`。
- `ops/gfx936/patches/0003-qsa-indexer-torch-fallback.patch`：`vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py`，用 `_q4_topk_fallback` 替换 `cooperative_topk`/`persistent_topk`。

**相对于上游的具体差异/创新**：
1. 将 Qwen4 的 MoE、GDN、HC、NT GEMV、Split-K GEMV 接入自研 HIP/Triton 实现，并保留逐项环境开关和失败回退。
2. 在 Qwen4 AMD 路径中取消 CUDA 专属 `_C` 算子依赖，改为本地可移植回退或 HIP 扩展。
3. 增加 boot check、dispatcher 静态计划和显式回归/回退开关，便于在 Hygon gfx936 上定位问题。
4. 上述改动属于 q4main 本地补丁，不代表 vLLM 上游已经采纳。

**许可证与再分发要求（Apache-2.0）**：
- 再分发时必须附带 Apache License 2.0 副本；保留 16 个文件中的版权、专利、商标与归属声明。
- 对被修改的文件必须带有**显著修改说明**。现有文件已有 `Q4_*` 注释，但并非每个修改文件顶部都有统一的“modified from vLLM 0.32.0”声明；正式对外分发前应补统一文件头。
- 若 vLLM 上游分发包带 `NOTICE`，须一并保留；目前 q4main 根目录未发现 `NOTICE` / `THIRD_PARTY_NOTICES`。
- Apache-2.0 允许商业使用和闭源分发，但必须满足上述归属与修改声明条件；不能移除现有 SPDX 与版权头。

**上游更新评估与同步**：
1. 选定新的 vLLM tag/commit，记录完整 SHA、版本串及许可证。
2. 在干净的上游 checkout 上逐文件三方合并 `production_overlay` 与 `ops/gfx936/patches`，不要直接把新上游文件覆盖到本仓库。
3. 重点复核：`Qwen4Exp` 模型注册、MoE `apply_monolithic` 接口、GDN `forward_cutlass/forward_aiter_flydsl` 分支、`LogitsProcessor`、worker async 路径及 QSA metadata API。
4. 重跑 CPU/离线门禁与真机回归；至少包括 `acceptance/math/deployment_drift_audit.py`、`acceptance/math/full_model_callchain_check.py`、启动 boot-check 与现有 BF16 正确性/吞吐验收。
5. 同步更新本文件的版本、commit、函数表和补丁清单。

### 2.2 vllm-plugin-FL / FlagOS

- 上游：https://github.com/flagos-ai/vllm-plugin-FL
- 版本：`0.5.0.dev0+g4856534.d20261125.dtk26.4`；版本串显示短提交 `4856534`，完整 SHA `UNKNOWN`。
- 许可证：Apache-2.0（上游仓库 `LICENSE` 已核对）。
- 关系：**移植改造**（2 个文件）。

| 文件 | 上游参考 | 本地改动 | 关系 |
|---|---|---|---|
| `production_overlay/vllm_fl/ops/_C_ops_registry.py` | BAAI 版权头；注册 namespaced vLLM op schema | `_OPTIONAL_NATIVE_ONLY_OPS`、AMD/ROCm zero-copy host 映射适配，避免空 `vllm._C` 下注册不可用 kernel | 移植改造 |
| `production_overlay/vllm_fl/ops/fused_moe/fused_moe_utils.py` | `select_unquantized_moe_backend_oot`、`TritonExpertsFL` 相关路径 | 增加 hygon/iluvatar 的 Triton/BATCHED_TRITON 后端选择；为 Qwen4 decode fast path/overlay 提供接入口 | 移植改造 |

- 上游标识：`_C_ops_registry.py` 保留 `Copyright (c) 2025 BAAI. All rights reserved.` 头；两个文件均未见独立 SPDX 行，再分发前应补 Apache-2.0 许可与修改声明。
- 已知环境事实：部署中 `flaggems_vllm` companion 包缺失，导致 FlagGems 后端整批注册失败；这是部署依赖问题，不是本仓库的源码来源。
- 上游同步：与 vLLM 一起做三方合并；重点看 `vllm_fl.dispatch` API、MoE backend 枚举、hygon vendor 分支及 `_C` schema 注册。每次升级重跑 `acceptance/checks_b12`、`tests/install/test_platform_routing.py`、BoltOPs dispatch 测试，以及真机启动日志中的 `OpManager`/vendor 检查。

### 2.3 FlagGems（运行时依赖 + 一处移植改造）

- 上游：https://github.com/flagos-ai/FlagGems
- 版本：`5.4.0`（`r00_backend_compat_matrix.py`、`docs/evidence/flagos/flagos_mapping.md`）；上游 commit `UNKNOWN`。
- 许可证：Apache-2.0（上游仓库 `LICENSE` 已核对）。
- 本仓库**没有 vendored FlagGems 源码**；运行期 `import flag_gems` 使用环境安装的包。

实际依赖/改写点：

| 位置 | 上游参考 | 类型 | 说明 |
|---|---|---|---|
| `production_overlay/vllm/models/qwen4_exp/amd/ops/qsa_topk_amd.py` | 文件头自述 "The gfx936 FlagGems single-stage selection with fused QSA masking"；调用 `flag_gems.ops.topk.argsort`；涉及 `select_blocks`、`_select_blocks_tile`、`select_blocks_adaptive`、`qsa_select_blocks` | **移植改造（待上游逐行 diff 核实）** | 若确为 FlagGems `select_blocks` 的改写，需按 Apache-2.0 保留 FlagGems 版权/NOTICE 并注明修改；目前仅自述，仓库无上游原始文件对照，置信度 B |
| `production_overlay/vllm/models/qwen4_exp/amd/ops/gdn_sigmoid_norm.py` | `gated_norm_kernel`；头部写“匹配 FlagGems FP32 运算口径”；使用 `flag_gems.utils.tl_extra_shim` | 独立实现 + 语义参考 | 没有复制 FlagGems 的 kernel 文件；仅数值语义对齐并导入工具函数 |
| `tools/cluster_shim/q4_head_fast.py` | FlagGems linear 的 tile/数值口径；注释称与 FlagGems linear bit-identical | 独立实现 + 语义参考 | 自写 Triton kernel，替换 `lm_head` 的 FlagGems linear 包装；未确认复制源码 |
| `tools/cluster_shim/q4_moe_tune.py` | `flag_gems.fused.fused_moe.get_default_config` | 运行时依赖（monkey-patch） | 只包装并覆盖 tile 参数，不含复制源码 |
| `tools/cluster_shim/q4_host_fast.py` | `VocabParallelEmbedding` 运行时快路径 | 独立实现 | 自写 Triton/宿主路径，无 FlagGems 代码证据 |
| `monokernel/src/*.inc` | 注释中多处按 FlagGems/Triton 生产口径对齐（例如 `moe_seg2_chain.inc` 的 `topk_softmax`/`fused_moe_kernel` 语义、`hc_seg.inc` 的 Triton 布局） | 独立实现 + 语义参考 | 无 FlagGems 头或拷贝代码证据；不能写成直接引用 |

- 再分发：运行时依赖本身不在本仓库分发；若随发布镜像/包分发 FlagGems，应附带其 Apache-2.0 许可证。`qsa_topk_amd.py` 在正式商业分发前必须补做与 FlagGems 5.4.0 `ops/topk.py` 的逐行比对；若确认复制，则补 Apache-2.0 声明与版权归属。
- 上游同步：FlagGems 5.5.0 已在 GPUWorks 配方中出现，但本项目未采用；升级时需核对 `topk.py`、`gdn`、FP32 运算顺序、`tl_extra_shim` 与 `get_default_config` 签名，并重跑 `qsa`/GDN/MoE 的 reference_exact 对比。

### 2.4 Triton / FlagTree

- Triton 上游：https://github.com/triton-lang/triton，许可证 MIT（Copyright 2018-2020 Philippe Tillet；2020-2022 OpenAI）。
- 环境版本：`triton 3.6.0+das185.dtk2604.torch2100.2608131719.gb796b1`；`torch 2.10.0+das.opt1.dtk2604.2608131652.g28498c`。
- FlagTree 上游：https://github.com/flagos-ai/FlagTree，版本 `0.7.1a1+hcu3.6`，许可证 MIT（Copyright 2018-2020 Philippe Tillet；2020-2022 OpenAI；2025- FlagOS Contributors）。
- 关系：**运行时依赖，不复制 Triton/FlagTree 源码**。本仓库的 `@triton.jit` kernel（`tools/cluster_shim/q4_head_fast.py`、`q4_host_fast.py`、`production_overlay/vllm/models/qwen4_exp/amd/ops/gdn_sigmoid_norm.py`、`qsa_topk_amd.py`、`qsa_cache.py` 及 monokernel 语义参考）属于本项目独立实现；没有证据表明复制了 Triton 自带测试或教程源码。
- 创新点：针对 gfx936/Qwen4 形状重写 `tl.dot` K-loop、QSA mask、GDN FP32 归一化与宿主 metadata 快路径；不是 Triton 上游补丁。
- 再分发：本仓库不包含 Triton/FlagTree 二进制；若发布包捆绑 wheel/so，应附 MIT 许可证与版权声明。
- 上游同步：升级 Triton/FlagTree 时以环境版本串锁定，并重跑离线编译、kernel 数值差分和真机性能；重点观察 `tl.dot` 默认精度、tiling/autotune 行为、`tl_extra_shim` 可用性和 HIP 后端代码生成变化。

### 2.5 HIP / ROCm / DTK

- HIP 上游：https://github.com/ROCm/HIP，许可证 MIT（Copyright Advanced Micro Devices, Inc.）。
- 环境：DTK `26.04-rc4`，HIP runtime `6.3.26113`，`galaxyhip 5.2.26113.2065`；由 `docs/ABI_FREEZE.md`、`docs/HARDWARE_MATRIX.md`、`acceptance/reports/baseline_freeze_bf16_tp2.json` 记录。DTK 的许可证未在仓库中收录，标记 `UNKNOWN`，商业分发前需向厂商确认。
- 关系：**运行时/SDK 依赖 + 独立 HIP kernel**。`ops/gfx936/lib/*.hip`、`monokernel/src/*.hip/*.inc` 为本项目实现；`monokernel/build/build_l15.sh` 调用 `/opt/dtk/bin/hipcc --offload-arch=gfx936`。
- 外部头文件：`du_mma.h` / `du_mma.hpp` 来自 DTK 编译器的 include 路径（`acceptance/reports/matrix_core_finding.md` 记录 `$Q4DTK/include/du_mma.hpp:67` 的 `__DU_MMA_F32_16x16x16BF16` 宏），**没有**复制进 q4main；不能把 DTK 头文件随仓库再分发。
- 创新点：BF16 `du_mma` 矩阵核 + 标量/Vector FMA 形状分工、间接索引 MoE、融合 conv+scan GDN、persistent L15 kernel 等均为本项目实现。
- 上游同步：HIP/DTK 升级会改变 `du_mma` intrinsic、编译器 builtins 与 ABI；每次升级先用 `hipcc --offload-arch=gfx936` 重新编译，检查 `v_mmac` 指令生成（参考 `acceptance/checks_isa`、`acceptance/reports/matrix_core_finding.md`），再跑正确性与性能门禁。HIP/ROCm 语言侧无需要同步的上游仓库分支。

### 2.6 BoltOPs（直接引用 vendored）

- 上游：https://github.com/HYGON-AI/BoltOPs
- pinned commit：`8b2a68f5cc28900fdaae729904d3406429989b8f`（`ci: gate HCU tests on the ready-hcu label (#51)`）
- 许可证：MIT；`third_party/boltops/LICENSE` 原样包含，版权为 Hygon Information Technology Co., Ltd.（2026）。
- 关系：**直接引用**。`third_party/boltops/VENDOR.md` 记录：2026-12-11 从源 tar 解包，排除 `.git`，共 1095 个文件，只读 vendor；任何本地补丁必须放到 `third_party/boltops-patches/`（当前无补丁）。
- 本仓库接线：`runtime/q4runtime/boltops_dispatch.py` 只在 `Q4_MOE_BACKEND=boltops` 且 registry gate（`b01.boltops_moe` / `b01.boltops_gdn`）打开时懒加载 `boltops`；默认路径不 import、不变更 vLLM/vllm_fl 原始 dispatch。这是本项目新增的适配与安全开关，不属于 BoltOPs 上游代码。
- 验证：`acceptance/checks_boltops/test_boltops_vendor.py`、`test_boltops_dispatch.py`、`test_boltops_registry_wiring.py` 检查 vendor 完整性、默认关闭与切换契约。
- 再分发：保留 BoltOPs `LICENSE` 和版权声明即可（MIT）；在 `THIRD_PARTY_NOTICES` 中登记 pinned commit。
- 上游同步：更新时用新 commit 的源 tar 替换 `third_party/boltops`，更新 `VENDOR.md` 的 commit/日期，重跑上述测试与 `docs/ops/...` 引用的 gfx936 kernel 验证；若有本地改动，只能以 patch 形式放在独立目录并记录上游 SHA。

### 2.7 FlyDSL（仅研究，未引入）

- 上游：https://github.com/ROCm/FlyDSL，许可证 Apache-2.0（Copyright 2025 FlyDSL Project Contributors）。
- 版本/commit：`UNKNOWN`；当前环境未安装 FlyDSL，`docs/evidence/flagos/flagos_mapping.md` 记录 `aiter_flydsl` 后端不可用。
- 本仓库：无 `import flydsl`、无源码、无二进制。`production_overlay/.../qwen_gdn_linear_attn.py` 中的 `forward_aiter_flydsl` 是上游 vLLM 自带的后端钩子，不等于已引入 FlyDSL 代码。
- 内容关联：`q4_gdn_conv_scan.hip` 注释中“语义参考 `vllm/third_party/flash_linear_attention/.../fused_recurrent.py` + mamba `causal_conv1d_update`”属于语义参考，不是 FlyDSL 来源；FlyDSL 仅作为 AMD 侧 GDN 后端候选被调研过。
- 再分发：当前无义务；若未来引入，必须固定 commit、附带 Apache-2.0 许可证、保留 NOTICE（若有），并在 gfx936 上验证 GDN 数值与性能后再接入。

### 2.8 Monokernel（独立实现，外部来源 UNKNOWN）

- **结论：现有证据只能确认 `monokernel/` 是 q4main/q4mono 的独立实现；不能确认存在外部“Monokernel 官方源码”被移植进来。** 文件内没有上游仓库 URL、第三方版权头、SPDX 标识或外部函数命名空间；仓库文档也未记录外部 commit。
- 文件与函数（`q4/mono-l15`）：
  - `monokernel/src/mono_runtime.cuh`：`l15_init`、`l15_lock/l15_unlock`、`l15_acquire/l15_release`、`l15_barrier_arrive/l15_barrier_wait`、`l15_epoch/l15_slot` 等设备侧持久运行时。
  - `monokernel/src/hc_seg.inc`：`hc_exec`、`hc_t3_whole`、`hc_t3_small`、`hc_exec_big` 等 HC 融合段。
  - `monokernel/src/gdn_seg1_m_chain.inc`：`gdn_exec`、`gdn_exec_t2`、`gdn_core_gemv_chain`、`gdn_vchunk8` 等 GDN 融合段。
  - `monokernel/src/moe_seg2_chain.inc`：`moe_exec`、`moe_exec_t3`、`moe_core_expert`、`moe_dq_probe` 等 MoE 融合段。
  - `monokernel/src/mono_layer_split.hip`：`mono_layer_split` / `mono_layer_split_l15` 入口；`monokernel/build/build_l15.sh` 为唯一构建脚本。
- 参考关系：**算法/概念借鉴 + 语义参考**。它采用 persistent/monokernel 式的单层融合编排；数段内注释说明与生产 Triton/FlagGems 的 topk、SiLU、MoE GEMM、HC/GDN 数值口径对齐。公开资料中的 AMD vLLM `--monokernel`（FlyDSL 模式）等仅作为术语/概念背景；没有证据表明 q4main 拷贝了这些项目的代码。
- 许可证/版权：q4main 根目录未发现项目级 `LICENSE`，`monokernel/` 文件也无版权头；内部代码的许可状态为 `UNKNOWN`。在对外商业分发前必须明确项目级许可证与第三方声明；若未来声称移植某上游，必须先补齐上游 URL、完整 commit、LICENSE 与逐文件 diff。
- 上游同步：目前没有可同步的外部 Monokernel 上游。内部同步以 q4mono/q4main 的冻结提交为准（L15 `4824363656cd3b1253b0e85791dc629edabcbae4`，exact_l5 `276f04df90fd455e77a40191a0b2e2ee53a85fae`）；若以后确认外部上游，再建立上游 tag → 本地源码 → 库 SHA256 的映射并做逐段数值回归。

### 2.9 随仓库分发的第三方库与运行时

| 组件 | 上游/版本 | 直接文件 | 许可证与义务 | 同步/核对 |
|---|---|---|---|---|
| msgpack-c `3.3.0` | https://github.com/msgpack/msgpack-c `cpp-3.3.0.tar.gz`（sha256 `754c3ace499a63e45b77ef4bcab4ee602c2c414f58403bce826b76ffc2f77d0b`，conda recipe） | `vendor/src/msgpack/**`、`vendor/src/mpx/**`、`libs/msgpack/**` | Boost-1.0；源码与头文件再分发必须保留 `LICENSE_1_0.txt` 与版权声明；目前许可文本在 `vendor/src/msgpack/info/licenses/`，`libs/msgpack/` 未单独放许可，需在 notices 中补齐 | 以 conda 包 hash 与 `info/recipe/meta.yaml` 核对；升级会改变 `libmsgpackc.so.2` ABI |
| glog `0.6.0` | https://github.com/google/glog；源 tar sha256 `8a83bf982f37bb70825df71a9709fa90ea9f4447fb3c099e1d720a439d88bad6` | `vendor/src/glog-0.6.0.tar.gz`、`libs/glog1/**` | BSD-3-Clause（Google Inc.）；二进制再分发必须复现版权、许可条件和免责声明；`COPYING` 在源 tar 中，`libs/glog1/` 未附副本，需补入 notices | 构建脚本来自上游 CMake；升级需重编并重新验证 `libglog.so.1` SONAME/符号 |
| libstdc++ `6.0.32` | GCC 13.3.0；conda-forge libstdcxx 13.3.0-hc0a3c3a_1；recipe commit `8853ee7c0d15a9a73b35503c384f5894cf38c379` | `libs/gcc13/libstdc++.so.6.0.32`（sha256 `6f727fd953fbd5de42548ce807bc84b5de24e756e9297411b92ec5a977249861`） | GPL-3.0 + GCC Runtime Library Exception 3.1；`COPYING3`、`COPYING.RUNTIME` 已随仓库提供，README 给出对应源码/recipe 链接 | 固定副本避免被节点老 libstdc++ 替换；升级须核对 GLIBCXX 版本需求与源码可得性 |
| PyTorch / xgrammar / flash-attn 等 | 见 `docs/HARDWARE_MATRIX.md` 与 `acceptance/reports/baseline_freeze_bf16_tp2.json` | 不 vendored，运行环境安装 | 各自上游许可证（PyTorch BSD-3-Clause；其余以发行包为准，未逐项审计） | 环境版本锁定；发布镜像需收集相应许可证 |

---

## 3. “仅研究过/未引入”的外部项目

| 项目 | 上游/版本 | 研究证据 | 是否引入 | 审计结论 |
|---|---|---|---|---|
| GPUWorks | https://github.com/flitai-io/gpuworks；PR #593 `bf16-vllm-flagos-hygon-bw-tp2`；具体 commit `UNKNOWN` | `docs/GPUWORKS_*.md`、`docs/evidence/flagos/flagos_mapping.md` | 否 | 仅参考其镜像组件版本、启动参数、FlagGems 5.5.0/gemsvllm 0.3.0 组合与调优思路；未复制代码或配置。许可证按仓库页为 Apache-2.0，复用前需复核对应 commit。 |
| AITER | https://github.com/ROCm/aiter；未安装 | `docs/evidence/flagos/flagos_mapping.md`、vLLM `_aiter_ops` 引用 | 否 | 仅作为 vLLM 后端候选和 `forward_aiter_flydsl` 分支背景；MIT 许可证；无源码进入本仓库。 |
| CUTLASS / CuTe DSL | https://github.com/NVIDIA/cutlass；未安装 | `docs/CUTLASS_*.md`、`docs/RESEARCH_FAILURE_LEDGER.md` | 否 | 仅用于失败排查/量化对比；上游 vLLM 有 `forward_cutedsl` 钩子，但 Hygon 环境不启用。未引入源码或二进制。 |
| FlyDSL | https://github.com/ROCm/FlyDSL；未安装 | `docs/evidence/flagos/flagos_mapping.md`（`aiter_flydsl` 不可用） | 否 | 仅技术路线调研；Apache-2.0；若未来引入需固定 commit 并重做 GDN 数值/性能验收。 |
| FLA / Mamba（vLLM third_party） | 随 `vllm 0.32.0+flagos`；独立 FLA 上游 commit/许可证未固化 | `ops/gfx936/lib/q4_gdn_conv_scan.hip` 文件头 | 否（仅语义参考） | 自研 GDN conv+scan 按 `fused_recurrent.py::fused_recurrent_gated_delta_rule_packed_decode_kernel` 与 mamba `causal_conv1d_update` 语义重写；未复制源码。 |
| Halo / Modular MAX | https://github.com/whitecircle/halo、https://github.com/modular/modular；未记录版本 | `docs/evidence/flagos/flagos_mapping.md`、设计评审记录 | 否 | 仅用于 GDN 并行/持久化设计对照；许可证未审计，不得在未核实前复制代码。 |
| Monokernel（外部概念） | 无公开仓库/commit 可确认 | 仓库内 `monokernel/` 的独立实现与本地报告 | 否（本项目代码为独立实现） | 不能写成“上游 Monokernel 代码移植”；外部来源保持 `UNKNOWN`，待补证。 |

---

## 4. 各分支的 Source Provenance 范围

| 分支 | 额外引入的外部代码 | 继承自 `main` 的来源记录 | 需特别说明 |
|---|---|---|---|
| `main` | `third_party/boltops/**`（MIT vendored）；`vendor/src/msgpack/**`（Boost-1.0）；`vendor/src/glog-0.6.0.tar.gz`（BSD-3-Clause）；`libs/gcc13/**`（GPL-3 + runtime exception） | vLLM、vllm-plugin-FL、FlagGems、Triton/FlagTree、HIP/DTK | 覆盖层 29 个文件：16 个 vLLM Apache 头文件、1 个 BAAI 头文件、12 个本地新增/独立实现文件；本地新增文件不应当作 vLLM 上游代码。 |
| `q4/tp2-single100-host-opt` | 无独有新文件（审计时与 `main` 树相同） | 全部继承 `main` | 来源关系与 `main` 相同；引用 `main` 的 `docs/UPSTREAM_PROVENANCE.md`。 |
| `q4/tp2-runtime-numa-runK` | 无新外部代码；新增 `tools/cluster_shim/q4_runtime_numa.py`、`tools/cluster_shim/provenance/*.py` 为本地独立工具；补充 GCC `COPYING3`/`COPYING.RUNTIME` | 全部继承 `main` | `provenance/` 目录是本地运行时取证工具，**不是**上游 Provenance 文档/代码；GCC 许可文件只是补齐分发合规材料。 |
| `q4/mono-l15` | `monokernel/**` 为本地独立实现；无新增外部第三方源码证据 | 覆盖层与 `main` 同源；`monokernel/` 需单独记录 | 外部 Monokernel 上游 `UNKNOWN`；不得把本分支描述为“已移植官方 Monokernel 源码”；`q4mono` 冻结标签只提供内部版本追溯。 |

冻结标签（位于 q4mono，不在 q4main）：
- `exp-mono-exact-l5`（`276f04d`）、`exp-mono-l15`（`4824363`）：使用同一内部 `monokernel` 实现谱系，无额外第三方源码；回滚与校验值见各分支 README 和 `docs/BRANCH_INDEX.md`。
- `exp-mono-prod-117tok`（实际 `0365a5e`）：正确性失败，禁止交付；来源同上，不能作为外部上游版本引用。
- `exp-mono-exact-l0`、`exp-mono-exact-l2`：本地冻结版本，外部来源信息 `UNKNOWN`。

---

## 5. 合规整改与证据缺口

以下事项是审计发现的**待办/风险**，不是代码修改，已在文档中显式记录：

1. **仓库根目录缺少项目级 `LICENSE` 与 `THIRD_PARTY_NOTICES`**：q4main 自有代码许可状态 `UNKNOWN`。对外商业分发前需要明确自有代码许可证，并汇总 vLLM / vllm-plugin-FL / FlagGems / BoltOPs / Triton / FlyDSL / msgpack / glog / GCC 等许可文本。
2. **vLLM 覆盖文件的修改声明不统一**：16 个 Apache-2.0 文件已有 SPDX/版权头，但部分文件顶部没有统一的“modified from vLLM 0.32.0”说明；应按 Apache-2.0 第 4(b) 条补充显著修改声明。
3. **vllm-plugin-FL 两个覆盖文件缺独立 SPDX 行**：补 Apache-2.0 许可与修改声明；保留 BAAI 版权头。
4. **`qsa_topk_amd.py` 需要与 FlagGems 5.4.0 做逐行 diff**：确认是移植改造还是独立重写；若含复制代码，补 FlagGems 版权/Apache-2.0 文本与修改说明。当前置信度 B。
5. **glog/msgpack 二进制再分发许可文本未随 `libs/` 同目录提供**：glog `COPYING` 只在源 tar 内，msgpack `LICENSE_1_0.txt` 只在 `vendor/src/msgpack/info/licenses/`；对外分发二进制前应随发布包附上并登记。
6. **vLLM / FlagGems / Triton / FlagTree / HIP/DTK 的完整上游 commit 未记录**：只能确认运行期版本串；正式追溯需要把完整 SHA 固化到环境清单与构建日志中。DTK 许可证也需向厂商确认。
7. **Monokernel 外部来源未证实**：不得写“官方源码移植”；需补齐上游仓库/commit/许可证，或明确作为本项目独立实现并配合项目级许可证。
8. **BoltOPs 是唯一完整、可验证的 pinned vendored 外部源码**：commit 与 LICENSE 齐全；应保持只读，后续升级必须更新 `VENDOR.md` 并重跑 vendor 测试。

---

## 6. 上游更新后的统一兼容性评估流程

任何外部依赖升级都按以下顺序执行，不以“新版本能 import”代替验收：

1. **记录来源**：写入上游 URL、tag、完整 commit SHA、许可证及版权头；对 vendored 项目更新 `VENDOR.md`。
2. **分类变更**：直接引用/移植改造的，生成与旧版本的逐文件 diff；运行时依赖的，记录 wheel/包的 build metadata 与哈希。
3. **静态兼容检查**：核对符号/函数签名（如 vLLM `apply_monolithic`、GDN `forward_cutlass`/`forward_aiter_flydsl`、FlagGems `topk.py`/`get_default_config`、BoltOPs `fused_experts` 签名、HIP `du_mma` intrinsic）。
4. **离线/CPU 验证**：运行仓库现有的 CPU 单测、离线编译与静态审计；至少检查 `acceptance/checks_boltops`、`tests/install`、`acceptance/math/deployment_drift_audit.py`、`acceptance/math/full_model_callchain_check.py` 与 `docs/REPRODUCIBILITY.md` 中的相关条目。
5. **真机验证**：在 gfx936/DTK 环境重编译并执行正确性门禁（token gate、reference_exact、repeat_exact、跨请求隔离）与性能基线；无可复现证据前不得列入 `PASS`。
6. **更新文档与索引**：同步本文件、`docs/BRANCH_INDEX.md`、对应分支 `BRANCH_README.md` 的版本/commit/许可证/回滚产物校验值，并保留失败实验的证伪依据。