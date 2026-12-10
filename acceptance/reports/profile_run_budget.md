# profile_run 分配路径预算与触顶分析（B15–B26 配套）

- 专项：B15–B26 显存预算模型 + 内存/通信审计
- 目标环境：Qwen4-35B-A3B，BF16，TP2，海光 gfx936 BW，单卡 63.98 GiB，
  `gpu_memory_utilization=0.95`（请求预算 60.781 GiB），`enforce_eager=True`
- 源码口径：vLLM 0.32.0，站点包
  `/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/vllm/`
- 状态标注：**CPU 已验证**（预算算术在本仓 CPU 单测通过）／**仿真已验证**
  （由 `acceptance/memory/budget.py` 公式推算，未上卡实测）／**待真机**
  （分片/dtype/工作区尺寸须在 gfx936 上实测确认）。

> 本报告所有 GiB 数字除注明外均为 **仿真推算**，不是真机实测；真机测量口径
> 见文末“待真机清单”。预算模型可复算：`python3 -m acceptance.memory.budget`。

## 1. 每卡预算汇总（默认配置：max_model_len=4096, max_num_seqs=128,
max_num_batched_tokens=2048）

| 分量 | GiB/卡 | 阶段 | 状态 | 说明 |
|---|---:|---|---|---|
| weights（BF16 分片后） | 33.074 | weight_load | 仿真已验证 | embed 0.474 / lm_head 0.474 / MoE 30.155 / 注意力 1.191 / MTP 0.779 |
| KV cache（full-attn 配置上界） | 10.000 | kv_cache | 仿真已验证 | 10 层 full-attn；20,480 B/token × 4096×128 token |
| GDN conv + 递归状态缓存 | 3.838 | hybrid_state | 仿真已验证 | 30 层 linear-attn；conv bf16，递归态 fp32（config mamba_ssm_dtype） |
| 激活/临时张量峰值 | 0.388 | profile_run | 仿真已验证 | prefill 峰值 416.9 MiB；decode 峰值 81.7 MiB |
| CUDA/HIP graph 捕获池 | 0.000 | capture_model | CPU 已验证 | `enforce_eager=True` → cudagraph_mode=NONE，`capture_model` 早退返回 0 |
| Engram / PLE 表（驻显存） | 0.900 | weight_load | 待真机 | 13 分片×152.6 MiB≈1.83 GiB 总量，TP2 每卡约 0.90（serve_config 注释实测值） |
| 常驻 runner 输入缓冲 | 0.008 | runner_init | 仿真已验证 | input_ids/positions/query_start_loc/inputs_embeds 等 |
| **合计** | **48.208** | — | 仿真已验证 | 各分量加总 = 合计，自洽 |
| 非 KV 小计 | 38.208 | — | 仿真已验证 | 合计 − KV 行 |
| 请求预算（0.95×63.98） | 60.781 | — | 口径值 | 门槛 |
| 余量 | 12.573 | — | 仿真已验证 | 请求 − 合计；**未超限** |
| 非 KV 后可容纳 KV | 22.573 | — | 仿真已验证 | 对应 vLLM `available_kv_cache_memory_bytes` |

结论（仿真口径）：默认配置下每卡预算 48.208 GiB，低于 60.781 GiB 门槛，
余量 12.573 GiB；预算内 KV 上界 10.000 GiB 低于非 KV 后可容纳的 22.573 GiB。
**注意**：权重是最大分量（33.074 GiB，占非 KV 的 86.6%）；任何分片口径错误
（专家/词表被复制而非分片）都会把每卡权重推到 ≈66 GiB，直接在载权重阶段超限。

## 2. profile_run 四阶段临时张量分配清单

源码路径（active 路径，与 `acceptance/g0g9/instrument.py` 绑定的模块一致）：

- worker：`vllm/v1/worker/gpu_worker.py`
- runner：`vllm/v1/worker/gpu_model_runner.py`（V1 `GPUModelRunner`）

行号基于站点包当前版本；形状/字节由预算模型按默认配置推算。

### 2.1 阶段 A：`determine_available_memory`（gpu_worker.py:634）

| # | 文件:行 | 张量/动作 | shape | dtype | 字节 | 说明 |
|---|---|---|---|---|---:|---|
| A1 | gpu_worker.py:509 | 分布式通信缓冲（RCCL/NCCL） | — | — | 含在非 KV 内 | `init_worker_distributed_environment` 在内存快照**之前**初始化，通信缓冲已计入初始占用 |
| A2 | gpu_worker.py:525-526 | `gc.collect()` + `empty_cache()` | — | — | — | 快照前释放 Python/缓存碎片 |
| A3 | gpu_worker.py:534 | `MemorySnapshot` 读取 free/total | — | — | — | 只读内存快照，不分配大张量 |
| A4 | gpu_worker.py:679-693 | `memory_profiling(...)` 上下文 → `profile_run` | 见阶段 B/C | — | — | 真正的前向在 runner 内；本阶段只包裹测时与内存快照 |
| A5 | gpu_worker.py:704 | `profile_cudagraph_memory()` | — | — | 0 | 仅当开启 graph 捕获；eager 下跳过（6483 早退同路径） |
| A6 | gpu_worker.py:740 | `available_kv = requested − non_kv − cudagraph` | — | — | — | 纯算术，不落张量 |

### 2.2 阶段 B：`profile_run`（gpu_model_runner.py:6133）

| # | 文件:行 | 张量/动作 | shape | dtype | 字节 | 说明 |
|---|---|---|---|---|---:|---|
| B1 | gpu_model_runner.py:6175-6190 | 多模态 dummy batch / `embed_multimodal` 输出缓存 | 由 mm_budget 定 | 模型 dtype | 待真机 | 本模型 text-only 服务；`supports_mm_inputs` 路径在无图像输入时不触达 |
| B2 | gpu_model_runner.py:6193 | `_dummy_run(max_num_tokens, is_profile=True)` | 见阶段 C | — | — | 主前向，T=max_num_batched_tokens=2048 |
| B3 | gpu_model_runner.py:6200 | `_dummy_sampler_run(last_hidden_states)` | 见阶段 D | — | — | logits/采样元数据临时张量 |
| B4 | gpu_model_runner.py:6203 | `_sync_device()`（= `torch.accelerator.synchronize()`，1146-1147） | — | — | — | 显式设备屏障，确保前向结束后再测内存 |
| B5 | gpu_model_runner.py:6205-6206 | `encoder_cache.clear()` + `gc.collect()` | — | — | — | 释放编码器缓存临时态 |

### 2.3 阶段 C：`_dummy_run`（gpu_model_runner.py:5508）

常驻缓冲（runner 构造期，gpu_model_runner.py:771-828）：

| # | 文件:行 | 张量 | shape | dtype | 字节 | 说明 |
|---|---|---|---|---|---:|---|
| C0a | gpu_model_runner.py:771 | `input_ids` | [max_num_tokens] | int32 | 2048×4=8.0 KiB | 常驻，GPU |
| C0b | gpu_model_runner.py:775 | `positions` | [max_num_tokens] | int64 | 2048×8=16.0 KiB | 常驻，GPU |
| C0c | gpu_model_runner.py:778 | `is_padding` | [max_num_tokens] | bool | 2048 B | 常驻，GPU |
| C0d | gpu_model_runner.py:781 | `query_start_loc` | [max_num_reqs+1] | int32 | 129×4 | 常驻 |
| C0e | gpu_model_runner.py:784 | `seq_lens` | [max_num_reqs] | int32 | 128×4 | 常驻，GPU |
| C0f | gpu_model_runner.py:811 | `inputs_embeds` | [max_num_tokens, H] | bf16 | 2048×2048×2=8.0 MiB | 常驻，GPU |
| C0g | gpu_model_runner.py:796/799/815/821 | req_indices/num_scheduled_tokens/mask/accepted 等 | [max_num_tokens] 或 [max_num_reqs] | int64/int32/bool | 小计见 budget `runner_buffers` | 常驻 |

`_dummy_run` 内部分配/引用：

| # | 文件:行 | 张量/动作 | shape | dtype | 字节 | 说明 |
|---|---|---|---|---|---:|---|
| C1 | gpu_model_runner.py:5613 | `num_scheduled_tokens` | [num_reqs] | int32 (CPU) | 128×4 | CPU numpy，不占显存 |
| C2 | gpu_model_runner.py:5616 | `num_sampled_tokens` | [num_reqs] | int32 (CPU) | 128×4 | CPU numpy |
| C3 | gpu_model_runner.py:5678-5689 | slot mappings（按组） | [num_tokens_padded] 等 | int64/int32 | 待真机 | dummy 槽位填 -1，跳过 KV 写 |
| C4 | gpu_model_runner.py:5712/5719 | `seq_lens` 张量 | [num_reqs] | int32 | 128×4 | 复用常驻 `seq_lens` |
| C5 | gpu_model_runner.py:5724-5731 | `query_start_loc` cumsum + `copy_to_gpu` | [num_reqs+1] | int32 | 复用常驻 | CPU→GPU 拷贝 |
| C6 | gpu_model_runner.py:5751 | `_build_attention_metadata` | 注意力后端定 | — | 待真机 | QSA/GDN 后端元数据；full-attn 走 QSA，linear 走 GDN |
| C7 | gpu_model_runner.py:5777 | `_init_model_kwargs(0)` | — | — | — | pooling 模型才有 CPU 临时张量；本模型为空 |
| C8 | gpu_model_runner.py:5787/5790 | `inputs_embeds` / `input_ids` GPU 切片 | [num_tokens_padded] | bf16/int32 | 复用常驻视图 | 不新分配 |
| C9 | gpu_model_runner.py:5796 | `positions` 切片 | [num_tokens_padded] | int64 | 复用常驻视图 | — |
| C10 | gpu_model_runner.py:5802-5808 | `intermediate_tensors`（非首 PP） | [max_num_tokens, dtype] | 模型 dtype | 待真机 | TP2/PP1 下不触达 |
| C11 | gpu_model_runner.py:5815 | `_prepare_padding_mask` | [num_tokens_padded] | bool | 2 KiB 级 | padding 标记 |
| C12 | gpu_model_runner.py:5843 | **`model(...)` 前向** | 逐层激活 | bf16 | 见激活行 | 各层隐藏态/MoE 工作区/注意力工作区在此分配 |
| C13 | gpu_model_runner.py:5923 | `logit_indices` H2D | [num_reqs] | int32 | 128×4 | 索引张量 |
| C14 | gpu_model_runner.py:5924 | 返回 `hidden_states` | [T, H]=[2048,2048] | bf16 | 8.0 MiB | 全量隐藏态；以及 `hidden[logit_indices]` [num_reqs,H] |

前向内部（模型侧，预算模型口径）：

| 项 | shape（prefill, T=2048） | dtype | 字节 | 说明 |
|---|---|---|---:|---|
| 逐层保留隐藏态（保守包络） | T×H×L | bf16 | 320.0 MiB | 预算按“全部层输入保留”上界；inference 模式下逐层释放，真机更低 |
| 单层临时输入/输出 | T×H×2 | bf16 | 16.0 MiB | 当前层工作区 |
| MoE 分组 GEMM 工作区 | T×(I/tp) | bf16 | 1.0 MiB | 中间维 512/2=256；kernel scratch 待真机 |
| 递归态（GDN）槽位 | 见 2.2 汇总 | fp32/bf16 | 3.838 GiB 常驻 | 30 层 × 128 序列 |

### 2.4 阶段 D：`_dummy_sampler_run`（gpu_model_runner.py:5927）

| # | 文件:行 | 张量/动作 | shape | dtype | 字节 | 说明 |
|---|---|---|---|---|---:|---|
| D1 | gpu_model_runner.py:5940 | `hidden_states = rand_like(...)` | [num_reqs, H] | bf16 | 0.5 MiB | 随机化避免 dummy 数值污染采样 |
| D2 | gpu_model_runner.py:5942 | `compute_logits` → **logits** | [num_reqs, V=248320] | bf16（fp32 兜底） | 60.6 MiB（fp32 121.3 MiB） | lm_head 全词表投影；每行对应一个激活序列 |
| D3 | gpu_model_runner.py:5945 | 采样标量 `dummy_tensors` | [num_reqs] | 各采样参数 | <1 KiB | temperature/top_p/penalty 等 |
| D4 | gpu_model_runner.py:5947-5966 | `SamplingMetadata` | CPU 列表/标量 | — | — | 不落大显存张量 |
| D5 | gpu_model_runner.py:6037-6043 | 投机解码 rejection sampler + 同步 | 仅 spec-decode | — | — | 本服务未启用投机解码，不触达 |

### 2.5 阶段 E：`capture_model`（gpu_model_runner.py:6482）

| # | 文件:行 | 张量/动作 | shape | dtype | 字节 | 说明 |
|---|---|---|---|---|---:|---|
| E1 | gpu_model_runner.py:6483-6488 | cudagraph_mode=NONE → 早退 | — | — | 0 | eager 下不建图池 |
| E2 | gpu_model_runner.py:6539-6570 | （非 eager）graph_capture / 逐图 `_capture_cudagraphs` / 多次 `synchronize` | 捕获形状定 | — | 待真机 | 非 eager 时图池常驻；本配置不触达 |

## 3. 最先触顶位置判定

### 3.1 内存侧（按预算排序）

1. **载权重阶段（最高优先级根因候选）**：预算中权重 33.074 GiB/卡已占非 KV
   的 86.6%。若真机分片口径与模型假设不符——专家或词表被复制而非按维分片——
   每卡权重回到 TP1 的 ≈66.11 GiB（budget `tp=1` 结果），**在进入 profile_run
   之前即超 60.781 GiB 门槛**。判断依据：budget 中 TP1/TP2 权重对比；真实分片
   须待真机用 `torch.cuda.memory_stats` 或权重张量 shape 取证。
2. **profile_run 前向 MoE/注意力工作区**：prefill T=2048 时，分组 GEMM 与
   QSA/GDN 后端的 kernel scratch 随 token 数与激活专家数增长；预算模型只给出
   保守包络（0.388 GiB 峰值），真实 kernel 工作区尺寸待真机。这是 profile_run
   内部最可能首先摸到显存墙的临时分配。
3. **lm_head logits 投影**：预算形状 [num_reqs=128, V=248320]，60.6 MiB
   （bf16）；若实现按 token 物化 [T, V]，则为 0.97 GiB（bf16）/1.94 GiB（fp32）。
   真机须确认 `compute_logits` 只对末 token 投影（vLLM 标准路径）。
4. **GDN 递归态常驻**：3.838 GiB，按 max_num_seqs 预留；seq 数上调时线性增长。

### 3.2 通信侧（“卡死”而非 OOM 的候选）

历史现象为“加载模型后卡在 profile_run”，也可能是**集合通信阻塞**而非显存触顶：

- TP2 每层注意力 O 投影（RowParallelLinear 输出）与每层 MoE 输出
  （`reduce_results=True`）都走 all-reduce；首条前向在 profile_run 触发。
- `serve_config.py` 已显式设置 `HSA_FORCE_FINE_GRAIN_PCIE=1`，注释说明
  “gfx936: RCCL all_reduce hangs without fine-grained PCIe mapping”。若该环境
  变量/PCIe 细粒度映射未生效，all-reduce 会在 profile_run 首向前向阻塞，表现为
  卡死。
- 该候选与内存侧互不排斥：须按阶段时间戳（`Q4_TRACE_DIR`）区分“在分配张量”
  还是“在集合通信阻塞”。

### 3.3 判定依据与待真机

- 预算口径下默认配置未超门槛，余量 12.573 GiB；profile_run 内临时峰值预算
  0.388 GiB，不构成触顶。
- **最先触顶位置（内存）**：真机首查权重分片是否正确；其次为前向 MoE/注意力
  kernel 工作区。精确首触张量与字节数 **待真机**，当前不据此下“某张量 OOM”的
  结论。
- **最先阻塞位置（通信）**：profile_run 首条前向的 TP all-reduce，待真机用
  RCCL 日志/栈转储确认。

## 4. 待真机清单

1. 真机 `torch.accelerator.memory_stats()` / `memory_summary` 在各阶段边界取样，
   复核权重、KV、GDN 态、激活、logits 的实测字节数。
2. 确认专家/词表/共享专家的真实分片方式（复制 vs 按维分片）与 `replicate_shared_expert`。
3. 确认 GDN 递归态 dtype（conv bf16 / 递归态 fp32 或 bf16）与真实形状。
4. 确认 MoE grouped-GEMM 与 QSA/GDN kernel 的 scratch 工作区尺寸。
5. 确认 logits 投影是否仅对末 token；采样元数据是否有 CPU→GPU 大拷贝。
6. profile_run 首条 all-reduce 是否在 RCCL 层阻塞（结合 `HSA_FORCE_FINE_GRAIN_PCIE`）。
7. Engram/PLE 表驻显存实测大小（当前引用 serve_config 注释的 0.90 GiB/卡）。
