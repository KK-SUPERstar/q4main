# 真机 Serve 失败与修复证据日志（2026-12-12，诚实归档）

> 真机（[REDACTED_HOST]:[REDACTED_PORT]，2×HCU）两次 serve 尝试的完整记录。
> 机器已关闭——本日志为下轮真机重启的完整上下文。

## 尝试 1：Engram UVA 失败（06:40）

**现象**：Worker 初始化失败，Engine core exit。
**根因**：Engram CPU offload 需 UVA（Hygon 无 get_cuda_view_from_cpu_tensor）
**修复**：加 --engram-config '{"cpu_offload": false}'（serve_vllm.sh 同款参数）
**结果**：Engram 错误消除，权重加载推进到 33 分片完成

## 尝试 2：CUTLASS Warmup 失败（06:41）

**现象**：权重加载完成（33/33）→ warmup decode step → Worker 崩溃。
**根因链**（traceback 实证）：
```
worker.py:1109 compile_or_warm_up_model
→ warmup.py:454 _warmup_kernels → :423 _run_decode_step
→ worker.py:1388 execute_model
→ nvidia/model.py:1113 → :572 layer → :326 attn_hc.mix
→ nvidia/hyperconnection.py _down_and_inject
→ nvidia/ops/cute_dsl/hc_down_silu.py:63 compile()
→ import cutlass.cute → ModuleNotFoundError
```
**本质**：真机加载 nvidia/（CUTLASS）而非 amd/（HIP 内核）；
HC mix 是每层必经路径 → warmup 触发 cute_dsl compile()

## 已应用的修复（共享文件系统实证）

| 修复 | 文件 | 证据 |
|---|---|---|
| KV 写 triton 回退 | flash_attn.py | Q4-HYGON-FALLBACK=1（真机 grep 实证，py_compile OK） |
| Engram offload 关闭 | serve 参数 | 尝试 2 无 Engram 错误（日志实证） |

## 待应用修复（工具就绪，未应用）

| 修复 | 工具 | 状态 |
|---|---|---|
| CUTLASS 平台守卫 | tools/apply_cutlass_fix.py | **就绪+自测通过**（真机 nvidia/hyperconnection.py 锚点待核对） |

## 真机重启后流程（runbook）

1. 核对 nvidia/hyperconnection.py 真实锚点（apply_cutlass_fix.py --check）
2. 应用 CUTLASS 修复（幂等+备份）
3. 启动 serve（engram-config + BF16 TP2 0.92）
4. 监控：权重加载 → warmup（cutlass 守卫生效）→ KV 写（triton 回退）→ API
5. Phase 1 数值对拍 / Phase 2 S1-S5 性能

## 未验证项（如实）

- 真机 serve 完整启动：**从未成功**（两次失败，修复后未重试——机器关闭）
- Graph capture：GLIBCXX 阻断（eager 不依赖）
- 硬件性能：无数据
