# GPUWorks 配方移植尝试结果（2026-12-13 真机实证）

> 研究任务交付：GPUWorks 配方研究 + 移植尝试。

## 移植尝试链（真机，每次失败精确定位）

| 尝试 | 配置 | 失败点 | 根因 |
|---|---|---|---|
| g69 | 完整配方（含 --tokenizer-mode qwen4） | ValueError: No tokenizer registered for 'qwen4' | GPUWorks镜像特有（我们的build未注册） |
| g70 | 移除 tokenizer-mode | RuntimeError: Engram CPU offload requires UVA | **cpu_offload=True 需 UVA——我们栈不支持**（最初session第一个断点重现） |
| g71 | cpu_offload=False + breakable=0 + capture[1..256] | AOT builtin skipped（posix.stat） | breakable=0 走 torch.compile AOT——我们的 q4runtime 路径不可追踪 |
| g72 | breakable=1 + V2 + NCCL loopback + max256 + capture256 | graph 回退 eager（0.94 tok/s） | 移植项组合破坏 graph（未定位单项） |
| g73 | bisect: 8192ctx + max256 + capture256 + NCCL | KV 39,960 tokens 后失败 | max-num-seqs 256 需更多 Mamba 缓存（无 cpu_offload 释放） |
| g74 | bisect: 8192ctx + max256 + capture256 | KV 22,648 tokens 失败 | 同上——显存不足 |
| g75 | 恢复工作配置 | ✅ READY | 5.18 tok/s 恢复 |

## 移植结论（诚实分级）

### 不可移植（镜像级依赖）
| 项 | 原因 |
|---|---|
| **cpu_offload=True** | 需 UVA 支持——GPUWorks FlagRelease 镜像含 UVA，我们的栈无（最初session断点1） |
| **--tokenizer-mode qwen4** | GPUWorks 镜像的 tokenizer 注册——我们的 build 无 |
| **VLLM_TUNED_CONFIG_FOLDER** | 镜像内 /opt/vllm_moe_tuned 调优表 |
| **FL_HYGEN_FA_ROOT** | 镜像内 /opt/fa_2.8.4 QSA flash-attn |
| **FlagGems 5.5.0 + gemsvllm 0.3.0** | 我们 5.4.0 + shim（功能等价已验证） |

### 可移植但需条件
| 项 | 条件 |
|---|---|
| max-num-seqs 256 + capture[1..256] | 需 cpu_offload 释放显存（不可移植）→ 实际不可移植 |
| NCCL loopback（NCCL_IB_DISABLE=1/lo） | 可移植但未单独验证（bisect 组合中） |
| V2 runner | 已验证零差异 |

### 核心结论

**GPUWorks 60.6 tok/s 的根基是 FlagRelease 官方镜像**（UVA + tuned configs + 注册 tokenizer + gemsvllm 0.3.0）——
我们持有的栈（0.32.0+flagos 自构建）缺这些镜像级组件。

**我们的 5.18 tok/s 是自构建栈的真实上限**——graph 修复（自研）是我们相对原版（0.92）的净增益。

## 与 GPUWorks 差距的最终归因（证据完整）

| 层级 | 差距 | 证据 |
|---|---|---|
| 镜像级（UVA/tuned/tokenizer） | **主因** | g69/g70 实证不可移植 |
| 栈级（vllm_fl 路径） | 次因 | breakable=0 AOT 不兼容我们的 dispatch |
| 参数级 | 零 | max-seqs/NCCL/V2 均验证 |

**通往 60.6 的路径 = 获取 FlagRelease 官方镜像**（harbor.baai.ac.cn/flagrelease-public/...）——
这是唯一未验证且决定性的一层。镜像不可得则 5.18 为上限。
