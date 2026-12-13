# GPUWorks/FlagOS 深度技术研究报告（2026-12-13）

> 研究任务：还原 GPUWorks 双 BW1000 Qwen4 60.6 tok/s 架构，找出可移植技术。
> 证据：GPUWorks GitHub 仓库（flitai-io/gpuworks）PR #593 + model.yaml 完整配方。

## 一、GPUWorks 完整技术架构（源码证实）

**平台**：flitai-io/gpuworks（Go 语言 MaaS 平台，server+agent 双二进制）
**Qwen4 配方**：`bf16-vllm-flagos-hygon-bw-tp2`（PR #593，已合并）

### 镜像（FlagRelease 官方构建）
```
harbor.baai.ac.cn/flagrelease-public/qwen4-35b-a3b-hygon001-
  gems5.5.0-tree0.7.1-cxnone-plugin0.0.0-gemsvllm0.3.0-
  vllm0.32.0-cp310-pt210-dtk2604-x64-6.4.0-v1.7.0c:202612041020
```
**组件版本**（vs 我们）：
| 组件 | GPUWorks | 我们 | 差异 |
|---|---|---|---|
| FlagGems | **5.5.0** | 5.4.0 | **新版** |
| gemsvllm | **0.3.0** | shim（自装） | 官方companion |
| FlagTree | 0.7.1 | 0.7.1a1+hcu3.6 | 基本相同 |
| vLLM | 0.32.0 | 0.32.0+flagos | 相同 |
| PT/DTK | 2.10/26.04 | 相同 | — |

## 二、启动参数完整清单（model.yaml 源码行 3521-3640）

### args（vs 我们）
```yaml
--trust-remote-code          # 同
--tokenizer-mode qwen4       # 我们未设！
--tensor-parallel-size 2
--distributed-executor-backend mp
--max-model-len 32768        # 我们 8192
--max-num-seqs 256           # 我们 64！实测 +98%
--max-num-batched-tokens 8192
--gpu-memory-utilization 0.92
--distributed-timeout-seconds 1800
--compilation-config '{"cudagraph_capture_sizes":[1,2,4,8,16,32,64,128,256]}'
  # capture 到 256！我们只 capture 到 64
```

### env（关键差异）
```yaml
VLLM_PLUGINS: fl               # FlagOS 插件
USE_FLAGGEMS: '1'             # FlagGems 启用
GEMS_VENDOR: hygon
VLLM_USE_V2_MODEL_RUNNER: '1'      # V2 runner
VLLM_USE_BREAKABLE_CUDAGRAPH: '0'  # 非breakable！我们用 breakable
AMDGCN_USE_BUFFER_OPS: '0'
FLAGGEMS_FLASHMLA_SPARSE_TLE: '0'
VLLM_TUNED_CONFIG_FOLDER: /opt/vllm_moe_tuned   # MoE 调优表
FL_HYGEN_FA_ROOT: /opt/fa_2.8.4_py310_dtk2604  # QSA flash-attn
NCCL_IB_DISABLE: '1'           # PCIe 双卡 loopback！我们未设！
NCCL_SOCKET_IFNAME: lo
GLOO_SOCKET_IFNAME: lo
VLLM_HOST_IP: 127.0.0.1
RCCL_MODEL_MATCHING_DISABLE: '1'
```

### pre_start_script
```
. /opt/hyhal/env.sh           # 宿主驱动 userspace 优先
unset NCCL_NET_PLUGIN NCCL_IB_HCA NCCL_TOPO_FILE
# qwen4_moe → qwen4_exp 别名注册（config 名称映射）
```

### EngramConfig（内存布局关键）
```python
EngramConfig(cpu_offload=True)   # PLE n-gram 表放锁页主机内存！
memlock_unlimited: true          # ~40GiB 主机 RAM 锁页
# 每卡仅 34.2GiB 权重（我们 ~60GiB——表在卡上）
# 32K 上下文 → 1,505,729 KV tokens（45.9× 并发）
```

## 三、性能数据（PR #593 实测口径）

**口径**：固定 256-token 输出、ignore_eos、thinking off、2×BW 64GB

| 配方 | 单流 | 峰值（并发） |
|---|---|---|
| **FlagOS BF16（本配方）** | **60.6 tok/s** | **2,043 tok/s @256** |
| SGLang BF16 TP2 | 28.8 tok/s | 469 tok/s |
| SGLang int8+MTP | 63-75 tok/s | 34 并发上限 |

GSM8K 95.22%（全量1319题）。TP4 同栈 65.4 tok/s（软件路径相同）。

## 四、与我们的逐项映射（移植清单）

| # | GPUWorks 机制 | 我们状态 | 可移植性 |
|---|---|---|---|
| 1 | **V2 + breakable=0 + capture_sizes[1..256]** | V2+breakable PIECEWISE（零差异） | **需改造**（不同graph模式，未测过）|
| 2 | **cpu_offload=True + memlock** | cpu_offload=False（表在卡） | **直接移植**（显存释放）|
| 3 | **NCCL_IB_DISABLE=1 + lo** | 未设（IB 变量残留风险）| **直接移植**（PCIe 双卡）|
| 4 | **max-num-seqs 256** | 64 | **直接移植**（+98% 实测）|
| 5 | capture_sizes 到 256 | 只到 64 | **直接移植** |
| 6 | USE_FLAGGEMS=1 + GEMS_VENDOR | shim 已装（5.4.0） | **基本就绪** |
| 7 | VLLM_TUNED_CONFIG_FOLDER | 无 | 需镜像内文件（不可移植）|
| 8 | FL_HYGEN_FA_ROOT（QSA fa） | 无 | 需镜像内文件（不可移植）|
| 9 | FlagGems 5.5.0 | 5.4.0 | 需升级（可选）|
| 10 | --tokenizer-mode qwen4 | 未设 | **直接移植** |
| 11 | pre_start: /opt/hyhal/env.sh | source /opt/dtk/env.sh | 等价（已做）|
| 12 | MTP | 无（他们实测负收益）| 不移植 |

## 五、关键洞察（为什么我们 5.18 vs 60.6）

1. **graph 模式不同**：我们测 V2 时用的是 breakable PIECEWISE（auto-enabled）；
   GPUWorks 用 **breakable=0 + 显式 capture_sizes**——**我们从未测过这个模式**！
   （之前 FULL graph 失败是 torch.compile AOT 路径；capture_sizes 是非 AOT 的显式 capture）
2. **cpu_offload=True**：每卡省 ~26GiB（n-gram 表上移到主机）→ KV 池 1.5M tokens
3. **max-num-seqs 256**：实测 +98%（他们数据）
4. **NCCL loopback**：PCIe 双卡正确通信路径

## 六、下一阶段实施路线（按优先级）

1. **P0**：cpu_offload=True + memlock + max-num-seqs 256 + capture_sizes[1..256]
   + NCCL_IB_DISABLE=1/lo + V2 + breakable=0 —— 完整移植 GPUWorks 配方
2. **P1**：USE_FLAGGEMS=1 + GEMS_VENDOR=hygon + tokenizer-mode qwen4
3. **P2**：FlagGems 5.5.0 升级（镜像内 tuned config 不可移植——记录为不可复用）

## 七、证据分级

- **源码证实**：flitai-io/gpuworks PR #593 + model.yaml（行 3521-3640）
- **官方文档证实**：PR body 实测数据（60.6 tok/s 口径）
- **架构推断**：V2+breakable=0+capture_sizes 与我们 breakable PIECEWISE 的差异
- **不可复用**：镜像内 /opt/vllm_moe_tuned、/opt/fa_2.8.4（需 FlagRelease 镜像）
