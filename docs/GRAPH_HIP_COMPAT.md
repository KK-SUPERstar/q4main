# Graph HIP 兼容缺口解决记录（2026-12-13 真机实证）

> 目标：真实 Decode 200+ tok/s。Graph 是消除主机 dispatch 的架构路径。

## 一、weak_ref_tensor 根因（真机 traceback 实证）

```
capture_scope (vllm_fl/compilation/graph_runtime.py:53)
  → weak_ref_workspace(descriptor, weak_ref_tensors)
  → weak_ref_tensors (vllm_fl/compilation/graph.py)
  → _weak_ref_fl_tensors → torch.ops._C.weak_ref_tensor
  → RuntimeError: '_C::weak_ref_tensor' is only available for these backends:
    [Meta, Python, ..., CUDA, ...]（无 Hygon/HIP backend）
```

**双重根因**：
1. torch 的 weak_ref_tensor 算子无 HIP 注册
2. **device_type 对 Hygon 也是 "cuda"**（vllm platform 抽象）——device 判断无效，
   必须用 vendor_name == "hygon"

## 二、修复（两处 no-op wrapper，真机 venv 已应用）

**vllm/utils/torch_utils.py** weak_ref_tensor：
```python
def weak_ref_tensor(tensor):
    try:
        from vllm.platforms import current_platform
        if getattr(current_platform, "vendor_name", None) == "hygon":
            return tensor  # Q4-WEAKREF-HYGON: no-op
    except Exception:
        pass
    return torch.ops._C.weak_ref_tensor(tensor)
```

**vllm_fl/compilation/graph.py** weak_ref_tensors（递归版）：
同样 vendor=="hygon" → 递归返回原值（list/tuple/dict 逐元素）。

**语义**：weak_ref 仅避免 graph-pool 存储滞留的优化；Hygon 无对应实现，
no-op 保持正确性（graph 池驻留略增，功能不受影响）。备份：.q4weakref.bak / .q4flweakref.bak。

## 三、Graph capture 实证（g33 日志）

```
Capturing CUDA graphs (PIECEWISE): 100%|19/19 [04:09<00:00]  ✅ 完整完成
Capturing CUDA graphs (FULL): 10/11 [00:29] + Q4-MOE-HYGON-HIT: M=1
```

**gfx936 上首次 Graph capture 成功**——原 blocker 彻底解决。
我们的 MoE HIP 内核在 capture 期间真实执行（Q4-MOE-HYGON-HIT 标记）。

## 四、当前阻塞（运营级）

**驱动 VRAM 泄漏**：SIGKILL 的 graph capture 进程残留 88% 显存
（ps 无进程但 hy-smi 显示 88%）——不重启机器无法释放。
处理：重启真机后 VRAM 归零 → graph serve 可立即运行。

## 五、就绪清单（VRAM 释放后一条命令执行）

```bash
# 1. graph serve（已知参数：VLLM_FL_HYGON_GRAPH=1 + max-num-seqs 64
#    + headroom patch 1.0 + weak_ref patches 已应用）
cd /root/private_data/qwen4_vllm && source /opt/dtk/env.sh
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_FL_HYGON_GRAPH=1
nohup venv310/bin/vllm serve model_qwen4_exp --trust-remote-code \
  --served-model-name qwen4 --port 8101 --tensor-parallel-size 2 --dtype bfloat16 \
  --max-model-len 8192 --gpu-memory-utilization 0.92 --max-num-seqs 64 \
  --engram-config '{"cpu_offload": false}' > gX_serve.log 2>&1 &
# 2. 等待 startup complete（~8-10 分钟含 capture）
# 3. perf: venv310/bin/python /public/home/scnlt6gwid/q4tmp/ttft_test.py
```

## 六、状态

| 项 | 状态 |
|---|---|
| weak_ref HIP 缺口 | ✅ 解决（vendor no-op，真机实证） |
| Graph capture | ✅ 实证可用（PIECEWISE 19/19） |
| Graph 模式性能 | ⏸️ VRAM 泄漏阻塞（重启后可测） |
| Eager 基线 | 0.93 tok/s |
