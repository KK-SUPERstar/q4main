# B15–B26 内存 / 通信审计报告（Qwen4-35B-A3B, gfx936, TP2）

- 专项：B15–B26 显存预算模型 + 内存/通信审计
- 目标环境：BF16，TP2，单卡 63.98 GiB，`gpu_memory_utilization=0.95`
  （请求预算 60.781 GiB），`enforce_eager=True`，max_model_len=4096，
  max_num_seqs=128，max_num_batched_tokens=2048
- 源码：vLLM 0.32.0 站点包 `/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/vllm/`；
  模型包 `vllm/models/qwen4_exp/`
- 预算模型：`acceptance/memory/budget.py`（可复算，纯 Python，CPU 可跑）
- 配套清单：`acceptance/reports/profile_run_budget.md`

## 0. 口径纪律（禁止静默降级）

- 本报告所有显存数字为 **仿真推算**（`budget.py`），真机实测另标 **待真机**；
  已在 CPU 单测验证的算术标 **CPU 已验证**。
- **不可接受的兜底手段**：通过下调 `gpu_memory_utilization`、压低并发/`max_num_seqs`、
  缩小 `max_model_len`、关专家/关状态来“让它放下”，属于掩盖缺陷，本报告不予采纳。
  正确做法是：先按真实分片/工作区 **扩大预算** 复算，再在模型/算子层 **削峰**
  （压缩专家权重、限制单批 prefill token、回收跨层滞留张量），而不是把门槛调低。
- 任何“提高并发/降低利用率兜底”的建议若出现，一律视为掩盖手段，须打回。

## 1. 预算汇总（仿真口径）

| 分量 | GiB/卡 | 状态 |
|---|---:|---|
| weights（BF16 分片后） | 33.074 | 仿真已验证 |
| KV cache（full-attn 配置上界） | 10.000 | 仿真已验证 |
| GDN conv + 递归状态缓存 | 3.838 | 仿真已验证 |
| 激活/临时张量峰值 | 0.388 | 仿真已验证 |
| CUDA/HIP graph 捕获池 | 0.000 | CPU 已验证（eager） |
| Engram / PLE 表（驻显存） | 0.900 | 待真机 |
| 常驻 runner 缓冲 | 0.008 | 仿真已验证 |
| **合计** | **48.208** | 仿真已验证 |
| 非 KV 小计 | 38.208 | 仿真已验证 |
| 请求预算（0.95×63.98） | 60.781 | 口径值 |
| 余量 | 12.573 | 仿真已验证，未超限 |

> 关键对比：合计 48.208 GiB ≤ 门槛 60.781 GiB，余量 12.573 GiB；非 KV 后可容纳
> KV 22.573 GiB。权重占非 KV 的 86.6%，是预算最大分量。

## 2. B15–B26 逐项结论

### B15 BF16 权重分片与内存布局

- **现状**：模型 dtype=bf16（config.json `text_config.dtype`）；输入嵌入为
  `VocabParallelEmbedding`（`amd/model.py:392`），`tie_word_embeddings=false`，
  lm_head 独立一份；MoE 非 EP，专家中间维按 TP 分区
  （`fused_moe/config.py:1342` `intermediate_size // tp_size`）。预算权重
  33.074 GiB/卡（embed 0.474 / lm_head 0.474 / MoE 30.155 / 注意力 1.191 /
  MTP 0.779）。
- **可执行改进**：真机先按张量 shape 核对每一片的分片维与是否复制；确认
  共享专家是否被复制（`replicate_shared_expert`）。若权重超预算，正确方向是
  专家权重量化/压缩或扩预算，**不得**靠降 utilization 兜底。
- **证据 / 待真机**：证据 `amd/model.py:392`、`fused_moe/config.py:1342`、
  `budget.py` weights 明细；真实分片方式与每卡权重字节数 **待真机**。

### B16 KV Cache 容量与分页策略

- **现状**：仅 10 层 `full_attention` 走标准 KV；`num_key_value_heads=2`、
  `head_dim=256`，每 token 每层 2×2×256×2=2,048 B，全层 20,480 B/token；
  分页 `block_size=16`（`config/cache.py:72`）。配置上界 KV 10.000 GiB
  （20,480 B × 4096×128 token）；vLLM 按非 KV 后剩余内存分页分配，预算
  可容纳 22.573 GiB。
- **可执行改进**：真机记录实际 KV blocks 数与占用；长上下文/高并发扩容时同步
  上调 KV 预算并复算总表，不得用静默降 `max_num_seqs` 来省 KV。
- **证据 / 待真机**：config.json KV 字段、`config/cache.py:72`、`budget.py`
  kv_cache；真机 KV 块数与碎片 **待真机**。

### B17 GDN 状态缓存

- **现状**：30 层 `linear_attention` 使用 GatedDeltaNet；状态形状由
  `mamba_utils.py:280-301 gated_delta_net_state_shape` 给出：conv 态
  `(conv_dim/tp)×(kernel-1)`，递归态 `(v_heads/tp, v_dim, k_dim)`。conv 态
  bf16，递归态按 config `mamba_ssm_dtype=float32`。预算 3.838 GiB/卡（128 序列）：
  每序列 conv 24.0 KiB + 递归态 1.0 MiB，×30 层。
- **可执行改进**：评估递归态降 bf16 的精度损失（可减半递归态占用）；状态槽位
  按 `max_num_seqs` 预留，扩并发须同步扩预算。若降精度须先验证输出质量，不得
  直接切 dtype 省显存。
- **证据 / 待真机**：`qwen_gdn.py:455-466`、`mamba_utils.py:280-301`、
  config `linear_*`；真实 dtype/形状/字节 **待真机**。

### B18 Engram 显存占用

- **现状**：PLE n-gram 表在 `cpu_offload=False` 时驻显存；serve_config 注释实测
  13 分片×152.6 MiB≈1.83 GiB 总量，TP2 每卡约 0.90 GiB。表查找路径含
  `ngram_embedding.py:144` DP all_gather 与 `:524` TP group all-reduce。
- **可执行改进**：若显存紧张，评估 `cpu_offload`/UVA 旁路；注意 HCU 无
  `get_cuda_view_from_cpu_tensor`、UVA 不可用的已知限制（serve_config 注释）。
  不得直接删表或禁用 PLE 来省显存。
- **证据 / 待真机**：`config/engram.py`、`common/ngram_embedding.py:144,524`、
  serve_config `ENGRAM_CONFIG`；表实测大小 **待真机**。

### B19 中间张量生命周期

- **现状**：`inference_mode` 下前向逐层传播；预算保留态按“全部层输入”保守包络
  335.5 MiB（prefill T=2048），单层临时输入/输出 16.0 MiB，MoE 工作区 1.0 MiB；
  前向调用点 `gpu_model_runner.py:5843`。
- **可执行改进**：真机 profiling 排查是否有跨层滞留的隐藏态/缓冲；确认逐层临时
  张量在层结束后即释放；必要时评估选择性激活检查点的精度/吞吐权衡。
- **证据 / 待真机**：`gpu_model_runner.py:5843`、`budget.py` activations；
  真实逐层峰值与滞留点 **待真机**。

### B20 显存碎片与内存复用

- **现状**：载权重阶段 `_scoped_allocator_max_split(20 MiB)`（`gpu_worker.py:592`）；
  profile_run 前后 `empty_cache`；MoE 工作区阶梯增长、释放小块，分配器分割上限
  防止已释放的多 GiB 块被后续小块钉住（`gpu_worker.py:685-690` 注释）；
  profile_run 收尾 `encoder_cache.clear()` + `gc.collect()` + `empty_cache`
  （`gpu_model_runner.py:6205-6206, 6292`）。
- **可执行改进**：真机统计分配器 split/block 占用与空闲碎片；确认大块不被分割、
  临时态回收后可复用。
- **证据 / 待真机**：`gpu_worker.py:585-592, 683-690`、`gpu_model_runner.py:6292`；
  真机碎片率 **待真机**。

### B21 Prefill 峰值显存控制

- **现状**：prefill T=max_num_batched_tokens=2048（`scheduler.py:42` 默认）；
  预算 prefill 峰值 416.9 MiB（保留态 320.0 + 临时 16.0 + MoE 1.0 + logits 60.6），
  decode 峰值 81.7 MiB。
- **可执行改进**：单批 prefill token 数上限 / 分块前向削峰；控制 lm_head 投影行数。
  削峰手段优先于下调总并发；不得用限制全局并发来掩盖单批峰值。
- **证据 / 待真机**：`scheduler.py:42`、`budget.py` activations；真机 prefill
  峰值与 kernel scratch **待真机**。

### B22 profile_run 内存预算

- **现状**：`determine_available_memory`（`gpu_worker.py:634`）包裹 `profile_run`
  （`gpu_worker.py:693`）；runner `profile_run`（`gpu_model_runner.py:6133`）→
  `_dummy_run`（`:5508`）→ `_dummy_sampler_run`（`:5927`）。四阶段全部临时张量
  清单见 `profile_run_budget.md` 第 2 节；预算临时峰值 0.388 GiB。
- **可执行改进**：在阶段边界（A/B/C/D/E）取 `memory_stats` 快照，复算预算表；
  对照清单补齐每一处真实张量 shape/dtype/字节。
- **证据 / 待真机**：`gpu_worker.py:634,693`、`gpu_model_runner.py:6133,5508,5927`；
  真机各阶段占用 **待真机**。

### B23 TP2 张量切分与聚合

- **现状**：QKV 走 ColumnParallel（输出维切分），O 投影走 RowParallel（输入维
  切分，输出 all-reduce，`linear.py:1781`）；MoE 中间维分区；嵌入按词表维切分；
  QSA 构造见 `qsa.py:231-242`。
- **可执行改进**：逐维核对切分对齐（头维/隐维/中间维）与聚合点位置；确认
  all-reduce 聚合的是切分后的正确分片。
- **证据 / 待真机**：`qsa.py:231-242`、`linear.py:614,1781`、
  `fused_moe/config.py:1342`；真机每维分片 shape **待真机**。

### B24 RCCL 集合通信调用路径

- **现状**：原语在 `parallel_state.py`：`all_reduce:205`、`all_gather:235`、
  `reduce_scatter:217`；group 经 `_all_reduce_out_place` → `device_communicator.all_reduce`
  （`parallel_state.py:731,759`）；`world_size=1` 直通；`*_fake` 仅测试用，无 CPU
  兜底。调用点：
  - RowParallelLinear 输出 all-reduce（`linear.py:1781`）；
  - MoE 输出 all-reduce（`layer.py:241-243`，`reduce_results=True`）；
  - ngram 表 all_gather（`ngram_embedding.py:144`）与 all-reduce（`:524`）；
  - 非 EP 配置下无 all2all（EP 关闭，`fused_moe/config.py:1204-1248`）。
- **可执行改进**：确认 communicator 后端为 RCCL 且 `HSA_FORCE_FINE_GRAIN_PCIE=1`
  生效；首条前向若阻塞，抓 RCCL 日志/栈定位是哪个 all-reduce。通信阻塞无 CPU
  回退，不能靠降级绕过。
- **证据 / 待真机**：`parallel_state.py:205,731,759`、`layer.py:241-243`、
  `ngram_embedding.py:144,524`；真机阻塞原语/调用栈 **待真机**。

### B25 计算与通信重叠机会

- **现状**：RowParallelLinear 先 matmul 后 all-reduce，层内计算与通信串行；
  MoE 分组 GEMM 与输出 all-reduce 串行；当前 eager 模式无 CUDA graph 内的重叠
  调度。预算模型不假设任何隐式重叠。
- **可执行改进**：潜在机会是专家计算与聚合流水、PCIE 上的通信/计算交错；但须
  kernel/运行时支持并真机测吞吐，报告不臆测现成重叠。eager 模式下不承诺图内
  并行。
- **证据 / 待真机**：`linear.py:1781`、`layer.py:241-243`；真机通信/计算时间线
  与重叠收益 **待真机**。

### B26 CPU-GPU 同步次数

- **现状**（常规启动路径，非 sleep/wake，eager）：
  1. `profile_run` 收尾 `_sync_device()`（`gpu_model_runner.py:6203` →
     `:1146-1147` `torch.accelerator.synchronize()`）；
  2. `_dummy_run` 输入准备 event 同步（`gpu_model_runner.py:5695` →
     `:3614` `prepare_inputs_event.synchronize()`）；
  3. worker 初始化仅 `gc.collect()` + `empty_cache`（`gpu_worker.py:525-526`），
     无显式屏障；`gpu_worker.py:295,315,356` 属 sleep/wake 路径，不在常规启动；
  4. `capture_model` 的多次同步（`:6540,6553,6560,6570`）非 eager 才触达；
  5. 投机解码 rejection sampler 同步（`:6043`）未启用。
- **可执行改进**：真机 profiler 逐条前向统计 event/barrier 数量；评估合并冗余
  同步点，区分“数据依赖必需”与“防御性同步”。
- **证据 / 待真机**：行号见上；真机启动路径同步计数 **待真机**。

## 3. 待真机项汇总

1. 每卡权重真实分片方式与字节数（B15/B23）；共享专家是否复制。
2. 真机 KV blocks、碎片与实际占用（B16/B20）。
3. GDN 状态 dtype/形状/字节（B17）。
4. Engram/PLE 表驻显存实测大小（B18）。
5. 逐层激活滞留点、MoE/QSA/GDN kernel scratch 工作区（B19/B21/B22）。
6. profile_run 各阶段边界内存快照（B22）。
7. 首条前向阻塞的集合通信原语与 RCCL 状态（B24/B25）。
8. 启动路径同步点真机计数（B26）。
