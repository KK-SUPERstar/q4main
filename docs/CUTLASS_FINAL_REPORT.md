# CUTLASS Warmup 故障：完整六项核查报告（2026-12-12，真机关闭后）

> 证据来源：本 session 真机（[REDACTED_HOST]:[REDACTED_PORT]）捕获的 serve_real.log
> traceback + hc_down_silu.py 源码头部 + CPU 集群 repo overlay（amd/ HIP 内核）。
> **未修改任何代码**（按指令）。

## 1. cute_dsl 与 hc_down_silu 完整代码（真机捕获）

```python
# nvidia/ops/cute_dsl/hc_down_silu.py（真机 head-40 实证）
def compile(self, compile_key):        # :60
    if compile_key in self._compiled: return
    import cutlass.cute as cute      # :63 ← 故障点
    from cutlass import BFloat16
    from quack.compile_utils import make_fake_tensor
    ...
    self._compiled[compile_key] = cute.compile(gemm, ...)  # NVIDIA 专用 JIT

def hc_down_silu(...):              # :176
    if not current_platform.has_device_capability(90) or k % 8 != 0:  # :212
        ...（平台检查存在，但 compile() 在检查后被 warmup 触发）
```

## 2. 调用位置与上游 dispatch（真机 traceback 实证）

```
worker.py:1109 compile_or_warm_up_model
  → warmup.py:454 _warmup_kernels → :423 _run_decode_step
  → worker.py:1388 execute_model
  → nvidia/model.py:1113 language_model.model
  → nvidia/model.py:572 layer → :326 attn_hc.mix
  → nvidia/hyperconnection.py _down_and_inject → hc_down_silu
  → nvidia/ops/cute_dsl/hc_down_silu.py:63 compile() → import cutlass ✗
```
**dispatch**：HC mix 是每层必经（40层）；上游无平台分支——nvidia/ 无条件进入 cute_dsl。

## 3. 禁用开关/环境变量/fallback 搜索

| 项 | 结果 |
|---|---|
| 环境变量禁用 cute_dsl | **不存在** |
| 配置项禁用 | **不存在** |
| 平台 fallback | :212 has_device_capability(90) 存在但**不阻止 warmup compile()** |
| vllm_fl dispatch | moe_sum 等走 reference.torch（日志实证），但 HC mix 无 dispatch 抽象 |

## 4. 禁用后对 HC/down/SiLU 数学语义的影响

- nvidia hc_down_silu：down GEMM + SiLU epilogue（silu 前256列，注入直通）+ up GEMM + sigmoid + gate_mix
- **amd hc_fused（repo 已验证）**：q4_hc_gemv_down_silu + q4_hc_up_gate_mix——**同语义**
  - 数值偏差（CPU 差分 test_hc_gemv）：down ≤4e-4、up 1.5e-3~3.2e-3（判据 1e-2）
- **禁用 cute_dsl 不影响数学语义**——Hygon 走 amd HIP 内核（等价）

## 5. Hygon 能否走已有 HIP 实现

**能**：
- repo amd/ops/hc_fused.py（ctypes → libq4hc_gemv.so，HIP gfx936 已编译）
- repo amd/hyperconnection.py:46 `from .ops.hc_fused import hc_decode_fused`（已接线）
- CPU 差分全过（test_hc_gemv / deployment_drift_audit）
- **问题**：真机模型路由到 nvidia/（traceback 实证），未走 amd/

## 6. 最小修改方案与回归测试

**方案 A（推荐，真机授权后实施）**：nvidia/hyperconnection.py _down_and_inject 平台守卫：
```python
if current_platform.is_cuda():        # NVIDIA：原 CUTLASS 路径零变化
    hc_down_silu(...)
else:                                  # Hygon：已验证 HIP 内核
    from vllm.models.qwen4_exp.amd.ops.hc_fused import hc_decode_fused
    hc_decode_fused(...)
```
- 幂等：Q4-CUTLASS-GUARD 标记；备份 .q4bak；NVIDIA 路径零变化
- 禁空函数/禁吞 ImportError（else 分支真实 HIP 计算）

**回归测试（真机授权后）**：
1. 语法：Q4PY py_compile patch 后文件
2. CUDA 分支：is_cuda True → cute_dsl（Mock 验证路径不变）
3. Hygon 分支：不进入 compile()（HIP 初始化）
4. Warmup 完成（无 cutlass 依赖）
5. TP2 双卡 + API 启动

## 验收状态

| 项 | 状态 |
|---|---|
| 六项核查 | ✅ 本报告（真机证据+repo overlay） |
| 修复实施 | **BLOCKED-HW**（真机关闭，按指令不改码） |
| Worker 不再退出 / TP2 / Warmup / API | **BLOCKED-HW**（真机重启后验证） |
