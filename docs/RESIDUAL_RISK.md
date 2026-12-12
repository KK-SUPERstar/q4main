# 残余风险分析（CUTLASS 修复后，2026-12-12）

> 第三次真机尝试的已知未知——提高成功率。

## 已修复（就绪）

| 风险 | 修复 | 状态 |
|---|---|---|
| Engram UVA | --engram-config 关闭 | ✅ 实证消除 |
| KV 写 CUDA-only | triton 回退（Q4-HYGON-FALLBACK=1） | ✅ 已应用 |
| HC mix cute_dsl | 平台守卫（工具就绪） | ⏳ 待应用 |

## 残余未知（第三次尝试可能暴露）

| 模块 | 风险 | 依据 |
|---|---|---|
| **nvidia/qsa.py** | UNKNOWN——traceback 未到达（HC 先崩）；可能含 NVIDIA-only import | 真机 traceback 止步 hyperconnection |
| nvidia/model.py 其他路径 | UNKNOWN——仅见 :1113/:572/:326 三处 | 同上 |
| warmup 其他 kernel | UNKNOWN——warmup_kernels 全链未走完 | 崩溃在第一步 |

## 关键结构发现（repo 实证）

- repo amd/ **仅含 hyperconnection.py + ops/**（无 model.py/qsa.py）
- 真机加载 **nvidia/model.py**（完整模型类）→ nvidia/hyperconnection.py（已修）
- GDN 走共享路径（qwen_gdn_linear_attn.py——已 patch，与 nvidia/amd 无关）
- MoE 走 dispatch（reference.torch——日志实证 OK）

## runner 监控增强（本轮）

Phase 3 从 tail -3 → **全日志 grep**：
- ModuleNotFoundError / WorkerProc hit an exception / Worker failed with error
  → worker 级崩溃立即捕获（输出末 3 条 Error 行）
- Engine core initialization failed → engine 级
→ 第三次尝试的任何新崩溃都会被 runner 记录（不再只看主日志尾部）

## 结论

第三次真机尝试的**最大未知 = nvidia/qsa.py 等未走到的模块**。
HC 修复后 warmup 会继续深入——runner 会捕获下一个崩溃点（如果有）。
