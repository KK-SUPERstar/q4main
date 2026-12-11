# FlagOS 官方优化 × 本工程现状登记表（Qwen4-35B-A3B @ 2×HCU gfx936）

> 调研性质：**纯代码 / 文档静态调研**。全程未启动或停止 vLLM 服务、未跑任何 GPU 任务、未重编 PyTorch/DTK、未下载权重。所有结论来自远端工程源码、已安装包源码与既有服务日志 `logs/serve33.log`；查不到的项一律标注「未确认」并写明查过哪里。
>
> 调研时刻：2026-12-08（CST）。远端工程根 `/root/private_data/qwen4_vllm`，venv `venv310`，DTK `source /opt/dtk/env.sh`。

## 0. 环境基线（本表所有行号以此快照为准）

| 项 | 值 | 证据 |
|---|---|---|
| vLLM | `0.32.0+flagos` | `pip list`；`logs/serve33.log:51` |
| vllm-plugin-fl | `0.5.0.dev0+g4856534.d20261125.dtk26.4` | dist-info RECORD |
| FlagGems | `5.4.0` | `pip list`；`flag_gems/__init__.py` |
| Torch / Triton | `2.10` / `3.6` | `pip list` |
| 平台 | `vendor_name=hygon`，HCU gfx936，DTK 26.04，TP=2，EP=1 | `serve33.log:1652`；`fused_moe_utils.py:124` |
| 模型 | Qwen4-35B-A3B，FP16 主线，未量化，SiLU，无 expert bias；E=128、moe_inter=2048、topk=8、head_k/v=128；30 层 `linear_attention`(GDN) + 10 层 `full_attention`(QSA) | `model_qwen4_exp/config.json`；`amd/model.py:281-305` |
| 服务模式 | `--enforce-eager`；`CompilationMode.NONE`；`CUDAGraphMode.NONE` | `serve33.log:51` |

### 0.1 根因链（理解全表的前提）

1. vllm_fl 的 dispatch 注册在 `vllm_fl/dispatch/builtin_ops.py:40` 执行 `import flaggems_vllm`；该 companion 包在本 venv **不存在**（site-packages 全量 `find` 无 `flaggems_vllm*`，`vllm_plugin_fl` 的 RECORD 也不含该子包）。
2. 导入失败被 `builtin_ops.py:143` 捕获并打 WARNING，**整批 FlagGems（flagos）OpImpl 注册中止**。
   - 日志：`serve33.log:1650/1651` `Failed to register FlagGems operators: No module named 'flaggems_vllm'`。
3. 结果：`OpManager initialized: 11 ops with 11 implementations`（`serve33.log:1654`）——11 个实现全部是 `reference` 后端，flagos 一条都没注册进来。
4. 因此凡走 dispatch manager 的算子，当前都只能解析到 `reference.torch`；这是下面多个对象落到「参考回退 / 未支持」的共同上游原因。

> 说明：`flaggems_vllm` 是 FlagOS 体系里与 FlagGems 并列的 **vLLM 集成 companion 包**（提供 `fused_experts_impl`、`invoke_fused_moe_triton_kernel`、`topk_softmax`、`moe_sum`、`silu_and_mul`、`flash_attn_varlen_func`、`scaled_int8_quant`、`hc_head_fused_kernel` 等）。它与纯算子库 `flag_gems` 是两个包；本工程装了后者，缺前者。

### 0.2 五态口径（与任务定义一致）

| 态 | 判定标准 |
|---|---|
| 已支持 | 官方实现存在，本工程已启用且真正走到（dispatch 行 / 注册表 / 代码路径可证） |
| 未支持 | 官方有，但本环境没有或装不上（缺包、缺编译产物、门禁不满足） |
| 参考回退 | 官方实现存在，但每次运行回退到 `reference.torch` / eager 参考实现 |
| 不兼容 | 存在，但与本工程形状 / 布局 / DTK 版本 / 门禁冲突（需写清冲突点） |
| 待优化 | 已走通，但明显不是最优实现 |

---

## 1. 五态登记表

### 1.1 总表（行=模块/算子，列=现状、证据、缺口、改动点、风险）

| # | 对象 | 主态 | 副态 / 备注 | 现状与证据 | 缺口 | 改动点（仅调研建议，未落地） | 风险 |
|---|---|---|---|---|---|---|---|
| 1 | **QSA**（10 层 full-attention 稀疏注意力，`Qwen4ExpQSAAttention`） | 待优化 | 官方 FlagOS 侧无 hygon 适配的 QSA dispatch 实现 | hygon 平台经 `vllm/models/qwen4_exp/__init__.py` 落到 `.amd.model`；QSA owner 在 `amd/model.py:299`。Kernel 为模型自带 Triton：`amd/ops/qsa.py:144`(`_qsa_mqa_paged_prefill_kernel`)、`:153`(`_qsa_mqa_paged_uniform_kernel`)、`:213`(`qsa_sparse_paged_attention`)。indexer topk 优先 `torch.ops._C.cooperative_topk/persistent_topk`；本镜像无 `vllm._C`（`serve33.log:11/13`），由 `patches/apply_hygon_platform.py` 第 4 条改为逐行 `torch.topk` 可移植回退。`vllm_fl/patches/qsa_cache_hint.py` 仅 Hopper(cap 9.0)+flagtree 生效，gfx936 HIP 下 `:72-85` 直接 no-op。 | 官方 FlagOS 没有为 hygon/gfx936 提供注册进 dispatch 的 QSA 算子；indexer topk 走逐行 `torch.topk` 回退，非融合 kernel。 | 若要接官方/融合实现：先确认 `flag_gems/fused/top_k_per_row_decode.py:121`、`sparse_attention.py`、`DSA/sparse_mla.py` 是否覆盖本模型 indexer 形状；再在 dispatch 层补 OpImpl 或在模型层替换 topk 回退。 | 改 QSA 稳定路径需回归稀疏索引正确性；本任务**未改**任何行为。 |
| 2 | **GDN**（30 层 linear_attention，`QwenGatedDeltaNetAttention`） | 参考回退 | 专用后端「未支持」；当前跑通用 FLA Triton | 模型自带 `ChunkGatedDeltaRule`（`qwen_gdn_linear_attn.py:286`），prefill 后端选择 `:188-192`：flashinfer / cutedsl / aiter_flydsl 均不可用 → 落到 `triton`。日志 `serve33.log:101` `Using Triton/FLA GDN prefill kernel`；`:91` FlashInfer AllReduce 不可用。decode 非投机路径 `:1766` 调 `fused_recurrent_gated_delta_rule_packed_decode`（third_party FLA），beta 精度由 `vllm_fl/patches/gdn_packed_decode.py:133` 打 FP32 补丁。融合 CUDA GDN kernel 被门禁拒绝：`qwen_gdn_linear_attn.py:636` 要求 BF16，本模型 FP16；`:647` 要求 `torch.ops._C.fused_gdn_decode_post_conv_mtp`（未构建）。注意：vllm_fl 自带的 `ops/fla/chunk.py:14-17`（可切 `flag_gems.fused.FLA`）**未被本模型使用**——模型直接 import third_party FLA（`:52-60`）。 | 专用后端（flashinfer / AITER FlyDSL / CuteDSL）在本环境装不上；FP16 主线不满足融合 CUDA kernel 的 BF16 门禁；FlagGems FLA chunk 路径未接线。 | 先补可用后端包或在 `ops/fla/chunk.py` 的 flag_gems 分支上把模型层接到 `flag_gems.fused.FLA`；FP16 门禁若要放开需先核数值。 | GDN 是递归状态算子，换 kernel 必须回归状态递推数值；不得在未实测前替换。 |
| 3 | **Fused RMSNorm** | 未支持 | 模型 norm 类未接到 dispatch；flagos 实现又因缺包无法注册 | dispatch 适配器存在：`vllm_fl/ops/layernorm.py:12` `CachedOp("rms_norm")`，`RMSNormFL` 经 `custom_ops.py:20` OOT 注册名 `"RMSNorm"`。但模型实际用 `GemmaRMSNorm`（QSA）与 `RMSNormGated`（GDN），二者在 `vllm/model_executor/layers/layernorm.py:140/289` 是 `CustomOp` 直接子类，**不继承基类 `RMSNorm`**，OOT 替换不会命中；日志中**没有** `Op 'rms_norm' using ...` 行。同时 flagos `rms_norm` OpImpl 随 §0.1 整批未注册。IR 优先级 `rms_norm=['native']`（`serve33.log:31/1687`）。 | ① OOT 只挂基类 `RMSNorm`，未覆盖 Gemma/Gated 变体；② flagos 后端缺 `flaggems_vllm`，`backends/flaggems/impl/normalization.py` 不可达；③ 未确认 FlagGems ATen 层是否对 norm 有旁路替换（见 §5）。 | 先把 Gemma/Gated 变体纳入 OOT 映射或在模型层显式调 `RMSNormFL`；再补 `flaggems_vllm` 后验证 flagos `rms_norm` 是否可用。 | Norm 融合改动影响残差支路与数值；需逐层对比输出。 |
| 4 | **MoE（dispatch 小算子 + tuned config）** | 参考回退 | tuned tile 配置为「待优化」；experts GEMM 已走自研 Triton | **dispatch 小算子全部 reference.torch**（`serve33.log:1657-1668`）：`silu_and_mul`、`topk_softmax`、`moe_align_block_size`、`invoke_fused_moe_triton_kernel`、`moe_sum`。根因同 §0.1。flagos 包装层 `backends/flaggems/impl/fused_moe.py` 内 `:30/:67/:115/:151/:181` 均 `from flaggems_vllm import ...`，缺包即不可达。reference 侧：`topk_softmax`/`align`/`sum` 为纯 torch 参考实现（`backends/reference/reference.py:30/57/148`）；`invoke_fused_moe_triton_kernel` 参考包装 `:303-330` 转回上游 vllm Triton experts kernel。hygon 可用 experts 后端仅 `TRITON / BATCHED_TRITON`（`fused_moe_utils.py:130-133`）；自研 Triton MoE 经 `patches/apply_decode_fast.py` 挂在 `TritonExpertsFL.apply`（hook 位于 `fused_moe_utils.py:371-381`，MARK `QWEN4_FAST_MOE_DECODE_HOOK`）。**tuned config**：`try_get_optimal_moe_config`（`vllm/.../fused_moe/fused_moe.py:1419`）→ `get_moe_configs` 读按 `E/N/dtype/device_name` 命名的 tuned json；configs 目录无 gfx936/HCU、也无 `E=128,N=2048,fp16` 条目 → 落到 `get_default_config` 启发式（`fused_moe.py:1296`）。官方 FlagOS tuned/autotune（`flaggems_vllm.fused_experts_impl`、flagtune）未安装。 | ① 5 个 dispatch 小算子的 flagos 实现不可达；② 无本机型/本形状 tuned tile 表；③ 官方单调用 `fused_experts_impl` 快路径（`fused_moe_utils.py:447-476`）仅 `is_cuda()` 分支，hygon 不进入。 | 前置：补 `flaggems_vllm` 后先让 5 个小算子 dispatch 到 flagos 并核对数值；再为 `E=128,N=2048,fp16,gfx936` 产出 tuned tile 表或调 `get_default_config`；experts 融合快路径需单独评估 hygon 适配。 | MoE 是数值敏感链路；换 kernel / tile 必须过现有 boundary 用例与 verify 口径。 |
| 5 | **Graph Capture**（cudagraph / full-graph） | 待优化 | 被 `--enforce-eager` 主动关闭，非装不上 | 启动参数 `enforce_eager=True`；`compilation_config.mode=NONE`、`cudagraph_mode=NONE`、`max_cudagraph_capture_size=0`（`serve33.log:51`）；日志含 `Cudagraph is disabled under eager mode`、torch.compile / JIT warmup 关闭。vllm_fl 自带 `compilation/graph.py`（移植自上游 `vllm/compilation/cuda_graph.py`）与 `graph_runtime.py`，代码存在但当前路径不激活。 | 服务以 eager 模式运行，无 CUDA Graph 捕获 / 重放；FL 侧图捕获实现未在本配置下验证。 | 需先退出 eager（或调 `--compilation-config` 开 cudagraph），再在 hygon 上验证 `graph.py` 捕获/重放；属最后阶段、需整体回归。 | 开图捕获可能暴露静态形状 / 残差缓冲 / 分配器重放问题；须在专用回归窗口验证，不能在在线服务上试。 |

### 1.2 补充说明（避免误读）

- **「参考回退」不等于专家 GEMM 走纯 torch**：5 个 reference.torch 里，`invoke_fused_moe_triton_kernel` 的参考包装最终仍调上游 Triton experts kernel；真正纯 torch 参考实现的是 `topk_softmax / moe_align_block_size / moe_sum / silu_and_mul` 这类小算子。
- **QSA 与 GDN 都不在 dispatch manager 的算子表内**：当前 dispatch 注册表只有 12 个 Op 名（见 §3.1），QSA/GDN 走模型层自管 kernel，不经过 `OpManager.resolve`。
- **平台映射**：`apply_hygon_platform.py` 把 hygon 指向 `.amd.model` 分支，并补齐 flash-attn 可用性与 topk 可移植回退；这是本地补丁，不在上游 vllm_fl 内。

---

## 2. 关键结论：每层 MoE ~7.5ms 是否存在「官方实现没被启用」的因素？

**有，但只能覆盖 MoE 的小算子阶段，不能把整层 7.06–8.22ms 差额都归因于它。**

**有证据的部分（官方实现确实没被启用）：**

- 5 个 MoE 相关 dispatch 算子全部解析到 `reference.torch`，日志直证：
  - `serve33.log:1657/1659` `silu_and_mul` → `reference.torch`
  - `:1660/1661` `topk_softmax` → `reference.torch`
  - `:1663/1664` `moe_align_block_size` → `reference.torch`
  - `:1665/1666` `invoke_fused_moe_triton_kernel` → `reference.torch`
  - `:1667/1668` `moe_sum` → `reference.torch`
- 上游根因：`serve33.log:1650/1651` `No module named 'flaggems_vllm'` 导致整批 flagos OpImpl 注册中止；这些算子的官方 FlagGems/FlagOS 实现存在于适配器代码（`backends/flaggems/impl/fused_moe.py`），但因缺包不可达。**这属于「官方实现没被启用」。**

**不能下结论的部分：**

- experts 主体 GEMM 已经走本工程**自研 Triton MoE**（hook 在 `TritonExpertsFL.apply`，`fused_moe_utils.py:371-381`），不是 reference torch；干净窗口实测 experts `0.162ms`、router `0.120ms`、prepare `0.084ms`、finalize `0.062ms`，合计 `0.428ms`，stock `fused_experts` `1.351ms`。
- 模型内实测每层 mlp `7.06–8.22ms`、GDN `4.94–5.90ms`、QSA `6.23–6.89ms`，约 `531ms/token`。**从现有代码与日志，无法证明这 7.5ms 主要由「MoE 官方实现未启用」造成**：小算子阶段在干净窗口占比很小，专家 GEMM 已非参考实现；剩余差额（含 GDN/QSA/通信/调度）尚未完成归因，**必须等实测分段 profiling 才能定性**。
- 另：官方单调用融合 `fused_experts_impl` 快路径（`fused_moe_utils.py:447`）只在 `is_cuda()` 分支进入，hygon 本身也不在该快路径上；是否存在 hygon 可用的官方 experts 融合实现，**未确认**（查过 `fused_moe_utils.py` 后端选择、flaggems impl、configs 目录，未见 hygon/HCU 条目）。

> 一句话：**MoE 路由/对齐/激活/求和这几个小算子，官方实现确实没启用（有日志证据）；但每层 ~7.5ms 不能据此判定为「官方 experts 实现没启用」所致，专家 GEMM 已走自研 Triton，剩余差额待实测归因。**

---

## 3. FlagGems 已实现但未注册到 dispatch 的算子清单

> 口径：以下算子在 `flag_gems` 内**已有 kernel/公开函数**，但在本工程的 vllm_fl dispatch 注册表（§3.1）与 OOT 表（`custom_ops.py:20`）里**没有对应 OpImpl / 接线**，模型也没调用。列出目的是**避免重复造轮子**；不是说这些 kernel 当前就该直接打开（可用性、形状、数值都需实测）。
>
> 路径前缀：`venv310/lib/python3.10/site-packages/flag_gems/`。`SP` = `…/site-packages`。

### 3.1 当前 dispatch 已注册的 Op 名（对照基线，避免重复计入）

flagos 与 reference 注册表共同覆盖：`dynamic_per_token_quant_int8`、`silu_and_mul`、`gelu_and_mul`、`rms_norm`、`rotary_embedding`、`attention_backend`、`moe_align_block_size`、`moe_sum`、`topk_softmax`、`invoke_fused_moe_triton_kernel`、`grouped_topk`、`w8a8_moe_experts`（见 `backends/flaggems/register_ops.py:55-166`、`backends/reference/register_ops.py`）。OOT 接线：`silu_and_mul / gelu_and_mul / rms_norm / rotary_embedding`（`custom_ops.py:20-25`）。

### 3.2 未注册清单（与本模型五个对象相关，按模块分组）

| 算子 / 功能 | FlagGems 入口（路径:行号） | 缺少的注册点 / 条件 | 若注册上去需要改哪里 | 备注 |
|---|---|---|---|---|
| GDN chunk 前向（`chunk_gated_delta_rule`） | `fused/chunk_gated_delta_rule.py:155`；另见 `fused/FLA/` | dispatch 无对应 Op；模型层直接 import third_party FLA（`qwen_gdn_linear_attn.py:52`），未走 vllm_fl `ops/fla/chunk.py` 的 flag_gems 分支 | 要么在模型层把 chunk 调用切到 `ops/fla/chunk.py`（其 `:14` 已按 `use_flaggems_op` 切 `flag_gems.fused.FLA`），要么在 dispatch 表补 GDN chunk OpImpl | FP16 / head 维度 / 布局需先核数值 |
| 残差 + RMSNorm（`add_rms_norm`） | `fused/add_rms_norm.py:169`（kernel `:38/:87`） | 无 dispatch Op；OOT 仅挂基类 `RMSNorm` | 扩 `layernorm.py` 包装并在 `register_ops.py`/`custom_ops.py` 补注册；模型 Gemma/Gated 变体需一并映射 | 残差融合需核残差支路数值 |
| 融合 add+RMSNorm（`fused_add_rms_norm`） | `fused/fused_add_rms_norm.py:121`（kernel `:30/:73`） | 同上，未注册 | 同上；IR 优先级当前 `fused_add_rms_norm=['native']`（`serve33.log:31`） | — |
| 后层 norm+残差（`post_layer_norm_residual`） | `fused/post_layer_norm_residual.py` | 未注册 | 同上 | 未逐行核签名 |
| 跳连 LayerNorm（`skip_layer_norm`） | `fused/skip_layernorm.py` | 未注册 | 同上 | — |
| GEGLU 激活 | `fused/geglu.py:138`（反向 `:168`） | dispatch 只有 `gelu_and_mul/silu_and_mul`，无 geglu | 新增 OpImpl + OOT 接线 | 本模型 SiLU，当前 N/A |
| REGLU 激活 | `fused/reglu.py:119` | 未注册 | 同上 | 当前 N/A |
| SwiGLU（`swiglu`） | `fused/swiglu.py:132` | 与已注册 `silu_and_mul` 接口不同，未注册 | 按需新增 | 当前 N/A |
| K/V cache 写入（`reshape_and_cache`） | `fused/reshape_and_cache.py:83`；`fused/reshape_and_cache_flash.py` | 未在 dispatch 表 | 在 attention 路径包装并注册 | 需核 cache 布局/层号映射 |
| QSA indexer topk（`top_k_per_row_decode`） | `fused/top_k_per_row_decode.py:121`（TLE `:1002` / 非 TLE `:1149`）；prefill 版 `top_k_per_row_prefill.py` | 当前 `torch.ops._C` 缺失，落到 `apply_hygon_platform.py` 的逐行 `torch.topk` 回退；FlagGems 版未被调用 | 在 indexer 路径优先调用 FlagGems `top_k_per_row_decode`，失败再回退现有 torch 回退 | 先核对索引数值与形状契约 |
| 激活量化（`act_quant_triton`） | `fused/act_quant.py:50`（公开 `act_quant_triton`） | 未注册；本模型未量化 | 量化分支接入时再注册 | 当前 FP16 未量化，N/A |
| RoPE（`apply_rotary_pos_emb`） | `fused/rotary_embedding.py:195`（kernel `:31/:120`） | dispatch 虽有 `rotary_embedding`，但 flagos 实现走 `flaggems_vllm`；`flag_gems` 核心这份未被引用 | 补包后核对哪份实现生效；必要时在 impl 层改引核心 kernel | — |
| Experts GEMM（通用 fused moe 配置/调用） | `fused/fused_moe.py:166`(`get_moe_configs`)；`fp8_fp4_mega_moe.py`；`fused/fused_marlin_moe.py` | 未在 hygon 后端选择中出现；hygon 仅 `TRITON/BATCHED_TRITON`（`fused_moe_utils.py:130`） | 后端选择里评估新增 FlagGems experts 分支，先过形状/量化门禁 | 未量化 FP16 下可用性未确认 |
| MRoPE | `fused/mrope.py` | 未注册 | 视位置编码需求再接 | — |
| 稀疏注意力 / MLA 稀疏 | `fused/sparse_attention.py`、`flashmla_sparse.py`、`DSA/sparse_mla.py`、`flash_mla*.py` | 未接入本模型 QSA 路径 | 仅在确认覆盖本模型稀疏形状后评估 | 多为 MLA/DSA 专用，兼容性未确认 |

### 3.3 未纳入本表的大范围 ATen 面（未确认）

- `flag_gems/_FULL_CONFIG` 约 **1104** 条 ATen 算子登记（`flag_gems/__init__.py:80` 起）。本轮**未逐条**与 dispatch 注册表 / 模型调用点比对；上表只覆盖与本模型五个对象直接相关的 fused/模块算子。需要全量比对时，应基于 `_FULL_CONFIG` 跑一次离线 diff（不占 GPU）。
- 另有 `flag_gems/ops/` 下数百个 elementwise/reduction 算子；是否已通过 FlagGems ATen 旁路生效，见 §5 未确认项。

---

## 4. 推进候选顺序（只排依赖关系，不下收益结论）

> 收益、快慢、是否值得做，**一律以实测为准**；本节只回答「谁先谁后、谁是谁的前置」。

1. **补齐 / 定位 `flaggems_vllm` companion 包**（最高前置）。
   - 依赖原因：§0.1 的注册中止由它引起；不解决，后续任何 flagos OpImpl 注册都不会生效。需先确认该包应由哪个 wheel / 源码版本提供，以及对 DTK 26.04 / torch 2.10 的兼容版本。
2. **解耦注册对 companion 包的硬依赖**（工程健壮性）。
   - `builtin_ops.py:40` 仅用 `flaggems_vllm` 取 `__file__` 做日志，却让它阻断整批注册；可改为延迟导入 / 缺包降级，使不依赖该包的 flagos 算子能先注册。
3. **MoE 小算子 dispatch 验证**（topk_softmax / moe_align_block_size / moe_sum / silu_and_mul / invoke kernel）。
   - 前置：1、2。先在离线/单步环境核对数值，再接在线；对照现有 boundary 用例与 verify 口径。
4. **MoE tuned tile 配置**。
   - 前置：3 走通。为 `E=128,N=2048,fp16,gfx936` 产出 tuned json 或调整 `get_default_config`；需实测不同 M 段的 tile 表现。
5. **RMSNorm 接线**（基类 + Gemma/Gated 变体）。
   - 前置：1（flagos 实现可达）。先确认模型实际 norm 类，再补 OOT 映射。
6. **GDN prefill / decode 后端**。
   - 前置：可用后端包到位，或确认 `flag_gems.fused.FLA` 分支在 FP16 下数值正确；涉及递归状态回归。
7. **QSA indexer topk / 稀疏 kernel 融合**。
   - 前置：FlagGems 对应 kernel 形状契约核对通过。
8. **Graph Capture**。
   - 最后阶段：需退出 eager 模式，整体回归图捕获/重放；前置各项稳定后再做。

---

## 5. 未确认项与已查位置

| 未确认项 | 已查位置 | 为什么暂不能定论 |
|---|---|---|
| FlagGems ATen 旁路是否已对部分 elementwise/norm 算子生效 | `vllm_fl/worker/runtime.py:30-95`（`flag_gems.enable/only_enable`）、`flag_gems/__init__.py:80 _FULL_CONFIG`、`serve33.log:83-89`（Skipped registering operator） | 需在不占 GPU 的前提下离线核对 `USE_FLAGGEMS` 默认值与实际启用清单（`/tmp/flaggems_enable_oplist.txt`）；本轮未执行 import vllm_fl 的脚本，避免触发设备探测 |
| `flaggems_vllm` 的预期安装来源与兼容版本 | site-packages 全量 `find`、`vllm_plugin_fl-*.dist-info/RECORD`、`wheels/`、`requirements-frozen.txt`、`flag_gems` 目录 | 仓库内未见该包 wheel 或依赖声明；需查 FlagOS 官方安装文档 / 对应 DTK 26.4 镜像 |
| hygon 上是否存在官方 experts 融合实现 | `fused_moe_utils.py:77-133` 后端选择、`backends/flaggems/impl/fused_moe.py`、configs tuned json 目录 | 代码中 hygon 仅落 TRITON/BATCHED_TRITON；未见 hygon/HCU 专用 experts kernel |
| `flag_gems` 核心 MoE/Norm 算子在 gfx936 DTK 上的可运行性 | 源码入口签名与行号已核；未跑 kernel | 硬约束禁止 GPU 任务；可用性需实测 |
| 模型 Gemma/Gated norm 是否存在其它 FlagGems 旁路替换 | `vllm/model_executor/layers/layernorm.py` 类继承、dispatch 日志 | 日志无 `rms_norm` dispatch 行；ATen 旁路情形见上第一条 |
| 1104 条 `_FULL_CONFIG` ATen 算子逐项对照 | `flag_gems/__init__.py:80-1290` | 本轮范围聚焦五个对象，未做全量 diff |

---

## 附录 A：关键日志证据索引（`logs/serve33.log`）

| 行号 | 内容 |
|---|---|
| 11 / 13 | `No module named 'vllm._C'`（topk 等 C++ 算子缺失） |
| 31 / 1687 | IR 优先级 `rms_norm=['native'], fused_add_rms_norm=['native'], gelu_and_mul_sparse=['native']` |
| 51 | `enforce_eager=True`；`CompilationMode.NONE`；`CUDAGraphMode.NONE`；`max_cudagraph_capture_size=0` |
| 91 | FlashInfer AllReduce disabled（flashinfer not available） |
| 101 | `Using Triton/FLA GDN prefill kernel` |
| 1650 / 1651 | `Failed to register FlagGems operators: No module named 'flaggems_vllm'` |
| 1652 | `Registering vendor backends for current platform: hygon` |
| 1654 | `OpManager initialized: 11 ops with 11 implementations`（reference only） |
| 1657–1668 | 5 个 MoE 算子 + silu 全部 `using 'reference.torch'` |

## 附录 B：关键源码路径

- dispatch 注册：`vllm_fl/dispatch/builtin_ops.py`、`dispatch/manager.py`、`dispatch/policy.py`
- 后端：`dispatch/backends/flaggems/`、`dispatch/backends/reference/`、`dispatch/backends/vendor/hygon/`
- MoE：`vllm_fl/ops/fused_moe/fused_moe_utils.py`、`vllm/model_executor/layers/fused_moe/fused_moe.py`
- GDN：`vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`、`vllm_fl/ops/fla/chunk.py`
- QSA：`vllm/models/qwen4_exp/amd/model.py`、`amd/qsa.py`、`amd/ops/qsa.py`
- Norm：`vllm_fl/ops/layernorm.py`、`vllm/model_executor/layers/layernorm.py`
- Graph：`vllm_fl/compilation/graph.py`、`vllm_fl/compilation/graph_runtime.py`
- 本地补丁：`patches/apply_hygon_platform.py`、`patches/apply_decode_fast.py`、`patches/gdn_packed_decode.py`（日志中对应 `vllm_fl/patches/` 镜像）
