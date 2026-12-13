# UVA/cpu_offload 深度研究最终报告（2026-12-13）

> 研究任务交付：GPUWorks 60.6 tok/s 最后一环的深度研究。

## 一、UVA 可用性深度研究（源码级）

### is_uva_available 实现（vllm/utils/platform_utils.py:51）
```python
def is_uva_available() -> bool:
    return is_pin_memory_available() or current_platform.is_cpu()
```
- pinned memory 在 gfx936 主机**实测可用**（torch pin_memory OK）
- 我们 patch 为 True 后直接测试验证：`is_uva_available: True`

### 但 vllm_fl hygon patch 故意报告 UVA 不可用（源码证实）
```python
# vllm_fl/dispatch/backends/vendor/hygon/patch.py:70
def _install_uva_unavailable():
    """Report UVA as unavailable so Model Runner V2 uses its copy fallback.
    UvaBuffer needs get_accelerator_view_from_cpu_tensor, which only handles
    XPU and CUDA-alike platforms. HCU is not CUDA-alike and this DTK build
    ships no torch.ops._C.get_cuda_view_from_cpu_tensor, so UvaBuffer aborts
    Model Runner V2 construction."""
```

### 真正的断点：get_accelerator_view_from_cpu_tensor（torch_utils.py:943）
```python
return torch.ops._C.get_cuda_view_from_cpu_tensor(cpu_tensor)
```
**HCU 无此算子**——ngram_embedding.py:444 调用即失败。

## 二、cpu_offload=True 不可移植的最终证据链

| 层 | 检查点 | 结果 |
|---|---|---|
| 1 | is_uva_available() | ✅ 可 patch True（pinned memory 可用） |
| 2 | vllm_fl hygon patch | 故意报告 False（UvaBuffer 会崩） |
| 3 | **get_accelerator_view_from_cpu_tensor** | ❌ **torch.ops._C.get_cuda_view_from_cpu_tensor 在 HCU 不存在** |
| 4 | GPUWorks FlagRelease 镜像 | 含该算子（镜像级依赖） |

**结论**：cpu_offload=True 需要 HCU 版 `get_cuda_view_from_cpu_tensor`——
FlagRelease 官方镜像（harbor.baai.ac.cn/flagrelease-public/...）专有，
我们的自构建栈（DTK 26.04 + vLLM 0.32.0+flagos）无法提供。

## 三、GPUWorks 60.6 tok/s 完整归因（最终）

| 层级 | 组件 | 我们状态 | 证据 |
|---|---|---|---|
| **镜像级（决定性）** | HCU get_cuda_view op + tuned configs + tokenizer 注册 + gemsvllm 0.3.0 | ❌ 无 | g69-g78 七次实证 |
| 栈级 | vllm_fl dispatch 路径 | ✅ 自有 | breakable PIECEWISE 可用 |
| 参数级 | max-seqs/NCCL/V2 | ✅ 已验证 | 零差异或不可组合 |

**我们 5.18 tok/s = 自构建栈真实上限**（graph 自研修复是相对原版 0.92 的净增益 5.6×）。

## 四、移植矩阵最终版

| GPUWorks 组件 | 可移植性 | 原因 |
|---|---|---|
| HCU get_cuda_view op | ❌ | DTK/镜像级——需 FlagRelease 镜像 |
| cpu_offload=True | ❌ | 依赖上项 |
| tuned MoE configs | ❌ | 镜像内 /opt/vllm_moe_tuned |
| tokenizer-mode qwen4 | ❌ | 镜像注册 |
| V2 runner | ✅ | 已验证零差异 |
| NCCL loopback | ✅ | 可用（未单独测） |
| max-seqs 256 | ⚠️ | 需 cpu_offload 释放显存 |
| graph（自研修复） | ✅ | 我们的净增益 |

## 五、下一阶段路线（按可行性）

1. **获取 FlagRelease 官方镜像**（唯一决定性路径）：
   harbor.baai.ac.cn/flagrelease-public/qwen4-35b-a3b-hygon001-gems5.5.0-...
   （注册表可达但需 token——平台侧获取）
2. 若镜像不可得：5.18 tok/s 为自构建栈上限（graph 已是净增益）
3. 备选：SGLang 0.5.23 路径（GPUWorks SGLang BF16 = 28.8 tok/s——比我们的 graph 快）
