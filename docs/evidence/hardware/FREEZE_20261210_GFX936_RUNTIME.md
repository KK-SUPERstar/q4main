# gfx936 运行时攻坚冻结（2026-12-10 19:52）

机器：`crdnotebook-2130966537216475138-ac9nhstknb-95439`（用户重启后新实例）
仓库：`/root/private_data/qwen4_vllm`
冻结原因：用户要求暂停开发，保存现场。

---

## 一、十步验收矩阵（只认实测）

| # | 阶段 | 结果 | 证据 |
|---|---|---|---|
| 1 | 硬件/软件确认 | **通过** | 见第二节 |
| 2 | 算子加载/执行/数值 | **通过** | 三库 dlopen+dlsym 全 1，三个算子数值正确 |
| 3 | 双卡集合通信 | **通过** | all_reduce val=2.0，但必须加 `HSA_FORCE_FINE_GRAIN_PCIE=1` |
| 4 | Worker 独立初始化 | **通过** | Worker_TP0/TP1 同时存活，权重 33/33 读完，KV cache 分配成功 |
| 5 | 单层前向 | **未通过** | 卡在 `_C_cache_ops::reshape_and_cache_flash` |
| 6 | 完整模型前向 | 未开始 | 被 5 阻塞 |
| 7 | vLLM TP2 服务 | 未通过 | 端口 8001 始终 CLOSED |
| 8 | OpenAI 文生文 | 未开始 | 被 7 阻塞 |
| 9 | MoE 原生算子接入 | 未做 | 当前走 `reference.torch` |
| 10 | 完整性能测试 | 未做 | 无服务无基线 |

---

## 二、硬件与软件（实测）

    torch: 0  BW  arch=gfx936:sramecc+:xnack-  64.0 GiB  CU=80
    torch: 1  BW  arch=gfx936:sramecc+:xnack-  64.0 GiB  CU=80
    p2p: True
    rocminfo: 2 x gfx936 HCU

- KFD 拓扑：`simd_count 320`、`simd_per_cu 4`、`wave_front_size 64`、
  `num_cp_queues 28`、`max_waves_per_simd 10`、`num_sdma_engines 2`
- **CU = 80**（320/4，与 torch 报告的 `multi_processor_count` 一致）
- 每卡 65520 MiB（63.98 GiB）
- DTK 26.04，torch 2.10.0，vllm 0.32.0+flagos
- 平台判定：`is_cuda()=False`、`is_rocm()=False`（海光自定义 platform）

---

## 三、第 2 步实测数据（gfx936 首次真机执行）

    dlopen  gemv=1 gdn=1 moe=1
    dlsym   gemv=1 gdn=1 conv=1 moe=1
    gemv  N=248320 K=2048   0.9601 ms  1059.4 GB/s  maxAbsErr 7.041e-07  impl=0
    gdn   blk128            0.0234 ms   181.49 GB/s  maxAbsErr 1.863e-08
    gdn   blk256            0.0453 ms    93.73 GB/s  maxAbsErr 1.490e-08
    moe   E=4 N=1024 K=2048 0.0203 ms   825.0 GB/s   maxAbsErr 2.565e-06

与 gfx906 研发期对比（同形状）：

| 算子 | gfx906 | gfx936 | 变化 |
|---|---|---|---|
| gemv lm_head | 1.3326 ms / 763.3 GB/s | 0.9601 ms / 1059.4 GB/s | 1.39x |
| gdn blk128 | 29.3 µs | 23.4 µs | 1.25x |
| moe E=4 | 595 GB/s | 825.0 GB/s | 1.39x |

**gdn blk128 比 blk256 快一倍**，证明 gfx906 的分派阈值不能照抄，需重扫。

---

## 四、三个关键发现

### 1. RCCL 在 gfx936 上必须设 `HSA_FORCE_FINE_GRAIN_PCIE=1`

不设时：两个 rank 都走到 `tensor-made`，然后全部永久 hang 在 `all_reduce()`，
进程状态 `kfd_wait_on_events`。RCCL 自己在 `init.cc:196` 就警告了这一点：

    NCCL WARN Missing "HSA_FORCE_FINE_GRAIN_PCIE=1" from environment
      which can lead to low RCCL performance, system instablity or hang!

设置后立即正常：`[0] OK val=2.0  [1] OK val=2.0`。

这条已固化进 `launch_tp2_now.sh` 第 1 行。

### 2. `+flagos` 构建缺少原生 C 扩展，且缺失是长尾的

已确认缺失：

| 扩展 | 受影响算子 | 触发阶段 |
|---|---|---|
| `vllm._C` | `persistent_topk`、`cooperative_topk` | QSA indexer 前向 |
| `vllm._C_cache_ops` | `reshape_and_cache_flash` | KV cache 写入（更早） |

`vllm._C` / `vllm._rocm_C` / `vllm._C_stable_libtorch` 全部 `ModuleNotFoundError`，
这是 `+flagos` 的正常形态（核心走 `vllm_fl`），但**仍有调用点直接落到 `torch.ops._C.*`**。

**这是本次冻结最重要的判断**：逐个人肉 patch 不可持续。每修一个，
下一次启动（9 分钟）才暴露下一个。正确方向是二选一：

- (a) 编译出缺失的 C 扩展（需要 vllm 源码树，不是 wheel）
- (b) 把这些算子登记进 `vllm_fl` 的 dispatch，让 flaggems 接管

### 3. Qwen4 的 modeling 无条件 import `nvidia/` 目录

`is_cuda()` 和 `is_rocm()` 在 gfx936 上都返回 False，但报错栈来自
`models/qwen4_exp/nvidia/ops/qsa_indexer.py`。说明模型代码不按平台选后端，
海光机器也在跑 NVIDIA 分支。

---

## 五、本阶段补丁清单

| # | 文件 | 改动 | 备份 | 验证状态 |
|---|---|---|---|---|
| 1 | `vllm/model_executor/layers/rotary_embedding/common.py` | `vllm.vllm_flash_attn.layers.rotary` → `flash_attn.layers.rotary` | `.bak_q4` | **已验证**（否则任何前向都 ModuleNotFound） |
| 2 | `vllm/model_executor/layers/indexer_topk.py` | `torch.ops._C.persistent_topk(` → `_q4_torch_persistent_topk(`，附纯 torch 实现 | `.bak_q4_topk` | **已验证**（不再报 persistent_topk） |
| 3 | `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` | `cooperative_topk`、`persistent_topk` 各 1 处 → `_q4_topk_fallback` | `.bak_q4_topk` | **已验证**（不再报这两个） |

补丁 1 是 gfx928 阶段打的，两台机器不共享文件系统，本机为重新打。

### 未打的关键补丁

`_C_cache_ops::reshape_and_cache_flash`——**尚未处理**。这是当前唯一阻塞点。

---

## 六、已到达的最远处（第 4 步证据）

    [19:15:34] Initializing model took 12.86 s
    [19:15:34] Checkpoint size: 105.84 GiB
    Loading safetensors checkpoint shards: 33/33  (约 9 分钟, NFS)
    [19:27:43] Op 'moe_align_block_size' using 'reference.torch'
    [19:27:56] Op 'invoke_fused_moe_triton_kernel' using 'reference.torch'
    [19:28:25] GPU KV cache size: 107,441 tokens
    [19:28:25] Maximum concurrency for 4,096 tokens per request: 26.23x
    [19:28:27] Warming up Qwen GDN Triton kernels
    [19:28:36] Warmed position embedding and vision rotary kernels
    [19:28:37] Warmed Mamba batch_memcpy_kernel
    [19:29:34] ERROR Could not run '_C::persistent_topk'     <- 补丁 2/3 之前
    [19:49:42] ERROR Could not run '_C_cache_ops::reshape_and_cache_flash'  <- 补丁 2/3 之后

**权重完整加载、KV cache 成功分配**，说明显存与 TP2 切分都没问题。
失败纯粹在算子层。

---

## 七、资源现状

- 所有 vllm / EngineCore / Worker 进程已 kill，`left=0`
- 显存回到 2 MiB / 2 MiB
- 权重未被动过：33 个 shard 中今天修改数 = 0
  （用户跨区传输未写入本机这棵树）

---

## 八、续接步骤（下次开工直接照做）

1. 确认架构仍是 gfx936、`torch.cuda.device_count()==2`。若不是，先解决直通。
2. 处理 `_C_cache_ops::reshape_and_cache_flash`：
   - 先定位调用点：`grep -rn "reshape_and_cache_flash" site-packages/vllm/`
   - 优先找 vllm_fl 是否已有等价实现可 dispatch 过去
   - 不得已再用 torch 实现兜底（参考 cache_ops 语义：把 k/v 写入 paged cache）
3. **不要每改一处就整模型启动一次**（每次 9 分钟）。改用最小复现：
   直接 import 那层，构造小 tensor 调该算子，验证可用后再上全模型。
4. 起来后立刻验 OpenAI `/v1/models` + 非流式 + SSE，记录 TTFT / Decode tok/s。
5. MoE 目前是 `reference.torch`，接入 `libq4moe.so` 属于第 9 步，别提前。

### 验收标准（不放宽）

- `curl /v1/models` 返回 `qwen4`
- 非流式生成返回非空且语义连贯的中文
- SSE 逐 token 到达
- 上述三条同时成立才算第 7、8 步通过
