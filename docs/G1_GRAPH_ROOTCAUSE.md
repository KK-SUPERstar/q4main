# G1 Graph 模式根因定位（2026-12-13，第三个真机断点）

## 尝试链

| 尝试 | 配置 | 结果 |
|---|---|---|
| g5-g7 | GRAPH=1 + 0.92 | 残留进程占 VRAM（Free 5.33GiB）|
| g8 | 清理 + 0.92 | capture 预留 4.0GiB → KV cache 块无内存 |
| g9 | 清理 + 0.85 | 同上 |
| g10 | headroom patch 4.0→1.0 | KV 48,670 tokens 分配成功 → **max_num_seqs(256) > Mamba blocks(101)** |
| g11 | headroom=1.0 + max-num-seqs=64 | KV 55,416 tokens → **CUDA graph capture 启动后失败** |

## Graph capture 真实断点（g11，真机 traceback）

```
(Worker_TP0) INFO [breakable_cudagraph.py:294] Breakable CUDA graph enabled
Capturing CUDA graphs (PIECEWISE): 0/19 [00:33<?, ?it/s]
WorkerProc hit an exception:
  File vllm_fl/worker/worker.py:1031 compile_or_warm_up_model
    cuda_graph_memory_bytes = self.model_runner.capture_model()
RuntimeError: Could not run '_C::weak_ref_tensor' with arguments from the 'CUDA' backend.
  '_C::weak_ref_tensor' is only available for these backends: [Meta, ...]
  （列表中**无 Hygon/HIP backend**）
```

## 根因

**vLLM CUDA Graph capture 基础设施假设 CUDA backend**——
`_C::weak_ref_tensor` 算子在 Hygon HIP backend 未注册。
这是 torch/vllm 与 Hygon backend 的兼容性缺口，非参数问题。

**结论**：Graph capture 需要 vllm_fl 层补丁（Hygon 兼容的 capture 路径），
属研发专项（规划 R03：Capture Pool/双 Rank 重放需单独上机验收——现已证实
blocked 于 torch HIP backend 兼容性）。

## 本轮参数调优成果（可复用）

1. **headroom patch**：DEFAULT_HEADROOM_GB 4.0→1.0（hygon worker.py，.q4bak2 备份）
   → KV cache 分配成功（48K-55K tokens）
2. **max-num-seqs 64**：解决 Mamba cache blocks 约束
3. 两者是 Graph 模式的必要参数（eager 模式不需要）

## 当前状态

| 模式 | 状态 | 性能 |
|---|---|---|
| Eager（g4） | ✅ 可用 | 0.9 tok/s |
| Graph | ❌ blocked（weak_ref_tensor HIP 兼容缺口）| — |

## G1 下一步（按优先级）

1. **Eager 模式逐算子耗时**（定位 1100ms/token 分布——不依赖 Graph）
2. **vllm_fl Graph Hygon 兼容补丁**（weak_ref_tensor 替代路径——研发专项）
3. **MoE dispatch 修复**（reference.torch → HIP 内核）
4. **Python dispatch 开销削减**（每 token 主机调度）
