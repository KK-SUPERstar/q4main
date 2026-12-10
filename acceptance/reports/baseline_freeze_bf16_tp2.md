# C04 BF16 TP2 基线冻结（Qwen4-35B-A3B，gfx936）

- 专项：C04 基线冻结
- 日期：2026-12-10（CST）　HEAD：**caee2ad**
- 可机读基线：`acceptance/reports/baseline_freeze_bf16_tp2.json`（供 G0–G9 脚本直接取用）
- 口径：**CPU 已验证**（config.json 读取）／**仿真已验证**（budget.py）／**待真机**（分片/显存/kernel/通信实测）

## 1. 冻结基线概览

| 项 | 值 |
|---|---|
| 模型架构 | Qwen4ExpForConditionalGeneration（`model_type=qwen4_exp`） |
| 精度 | BF16（`dtype=bfloat16`）；递归态 `mamba_ssm_dtype=float32` |
| 并行 | TP2（`tensor_parallel_size=2`），PP1，DP1，worker 多进程 `spawn` |
| 硬件目标 | 海光 gfx936 BW，单卡 63.98 GiB |
| 显存预算/卡 | 合计 48.208 GiB；门槛 60.781 GiB；余量 12.573 GiB（仿真） |

## 2. 模型配置（冻结正确性前提）

来源：`model_qwen4_exp/config.json` 的 `text_config`。

| 配置 | 值 |
|---|---|
| num_hidden_layers | 40 |
| hidden_size | 2048 |
| num_attention_heads | 16 |
| num_key_value_heads | 2（KV2） |
| head_dim | 256 |
| num_experts | 256 |
| num_experts_per_tok | 8（top8） |
| moe_intermediate_size | 512 |
| shared_expert_intermediate_size | 512 |
| vocab_size | 248320 |
| tie_word_embeddings | false |
| mtp_num_hidden_layers | 1 |
| ple_layer_ids | [2] |
| 层类型 | 30 linear_attention + 10 full_attention（full_attention_interval=4） |
| dtype | bfloat16；mamba_ssm_dtype float32 |
| 多模态 | checkpoint 含 vision_config；本基线 text-only 服务 |

## 3. 依赖版本（冻结对齐）

| 组件 | 版本 |
|---|---|
| Python | 3.10.22 |
| PyTorch | 2.10.0+das.opt1.dtk2604.2608131652.g28498c（HIP 6.3.26113） |
| vLLM | 0.32.0+flagos |
| Triton | 3.6.0+das185.dtk2604.torch2100.2608131719.gb796b1 |
| vllm-plugin-fl | 0.5.0.dev0+g4856534.d20261125.dtk26.4 |
| flash-attn | 2.8.3+das185.dtk2604.torch2100.2608132155.g9febea |
| xgrammar | 0.2.8+flagos |
| DTK | 26.04-rc4（galaxyhip 5.2.26113.2065，HIP runtime 6.3.26113） |

> 版本漂移是真机风险项：DTK/HIP、torch、vllm、triton 任一次版本升级都须回归 MoE/注意力算子与通信正确性。

## 4. 启动参数全集（serve）

| 参数 | 值 |
|---|---|
| host / port | 0.0.0.0 / 8001 |
| trust-remote-code | true |
| served-model-name | qwen4 |
| tensor-parallel-size | 2 |
| dtype | bfloat16 |
| max-model-len | 4096 |
| gpu-memory-utilization | 0.95 |
| enforce-eager | true |
| chat-template | chat_template_official.jinja |
| enable-auto-tool-choice | true |
| tool-call-parser | qwen3_xml |
| engram-config | `{"cpu_offload": false}` |
| api-key | 来自环境变量 `VLLM_API_KEY`（不落盘） |

## 5. 环境变量全集（冻结前提）

| 变量 | 值 | 冻结原因 |
|---|---|---|
| `HSA_FORCE_FINE_GRAIN_PCIE` | 1 | gfx936：RCCL all-reduce 缺细粒度 PCIe 映射会挂起 |
| `VLLM_WORKER_MULTIPROC_METHOD` | spawn | Worker 子进程启动方式，TP2 分布式初始化依赖 |
| `QWEN4_MOE_FAST` | 1 | MoE fast 路径开关 |
| `QWEN4_MOE_TRITON` | 1 | MoE triton kernel 路径 |
| `QWEN4_MOE_PROF` | 0 | 关闭 profiling |
| `QWEN4_MOE_VERIFY` | 1 | 开启校验 |
| `QWEN4_MOE_FAST_MAX_TOKENS` | 4 | MoE fast 批量上限 |
| `PYTHONFAULTHANDLER` | 1 | 崩溃时输出线程栈 |
| `QWEN4_PROF` | unset | 必须取消设置 |

## 6. 每卡显存预算（仿真口径）

| 分量 | GiB/卡 | 阶段 | 状态 |
|---|---:|---|---|
| weights（BF16 分片后） | 33.074 | weight_load | 仿真已验证 |
| KV cache（full-attn 上界） | 10.000 | kv_cache | 仿真已验证 |
| GDN conv + 递归状态 | 3.838 | hybrid_state | 仿真已验证 |
| 激活/临时张量峰值 | 0.388 | profile_run | 仿真已验证 |
| HIP graph 捕获池 | 0.000 | capture_model | CPU 已验证（eager → 0） |
| Engram / PLE 表驻显存 | 0.900 | weight_load | 待真机 |
| 常驻 runner 输入缓冲 | 0.008 | runner_init | 仿真已验证 |
| **合计** | **48.208** | — | 仿真已验证 |
| 请求预算（0.95×63.98） | 60.781 | 门槛 | 口径值 |
| 余量 | 12.573 | — | 仿真已验证 |

> 权重是最大分量（33.074 GiB，占非 KV 86.6%）。分片口径错误（专家/词表被复制而非按维分片）会把每卡权重推到约 66 GiB，载权重阶段即超限。

## 7. 冻结前提 vs 可调旋钮

### 7.1 冻结不可动（正确性前提）

- 层数 40、hidden 2048、专家 256、top-8、词表 248320、head_dim 256、KV heads 2。
- dtype=bfloat16；递归态 float32。
- TP2 / PP1；worker 多进程 `spawn`。
- `HSA_FORCE_FINE_GRAIN_PCIE=1`（gfx936 RCCL 依赖）。
- `gpu_memory_utilization=0.95`、`enforce_eager=true`。
- tool-call-parser `qwen3_xml`、官方 chat template。
- DTK 26.04-rc4 / HIP 6.3.26113 / torch 2.10.0 / vllm 0.32.0 / triton 3.6.0 版本对齐。

### 7.2 可调性能旋钮（不改正确性分片口径）

- `max_model_len`（默认 4096；上调线性增加 KV cache）。
- `max_num_seqs` / `max_num_batched_tokens`（调度并发；影响激活与 GDN 态常驻）。
- `gpu_memory_utilization`（受 60.781 GiB 门槛约束）。
- `QWEN4_MOE_FAST_MAX_TOKENS`（MoE fast 批量）。
- KV cache 块大小 / 注意力后端选择（前提：不改变正确性分片口径）。
- Engram `cpu_offload` 开关（默认 false；切换影响显存驻留）。

## 8. 待真机复核项

1. 权重分片方式（专家/词表/共享专家复制 vs 按维分片）与 `replicate_shared_expert`。
2. KV cache、GDN 递归态真实 dtype/形状与常驻显存。
3. MoE grouped-GEMM 与 QSA/GDN kernel scratch 工作区尺寸。
4. profile_run 首条 TP all-reduce 是否在 RCCL 层阻塞。
5. Engram/PLE 表驻显存实测大小（当前引用 0.90 GiB/卡）。
6. 各阶段 `memory_stats()` 实测峰值，复核预算分量。
