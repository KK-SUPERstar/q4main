# CUTLASS Warmup 启动故障：只读取证与修复方案设计（2026-12-12）

> 真机（[REDACTED_HOST]:[REDACTED_PORT]）已关机。本报告基于真机 serve_real.log traceback
> + CPU 集群 repo overlay 证据。**未修改任何代码**（按指令）。

## 一、根因链（真机 traceback 实证）

```
worker.py:1109 compile_or_warm_up_model
  → warmup.py:454 _warmup_kernels → :423 _run_decode_step
  → worker.py:1388 execute_model
  → nvidia/model.py:1113 language_model.model
  → nvidia/model.py:572 layer → :326 attn_hc.mix
  → nvidia/hyperconnection.py _down_and_inject → hc_down_silu
  → nvidia/ops/cute_dsl/hc_down_silu.py:63 compile()
  → import cutlass.cute → **ModuleNotFoundError: No module named 'cutlass'**
```

## 二、四项只读取证结果

### 1. 禁用开关（cute_dsl 能否关闭）
- **nvidia/hyperconnection.py:40**：`from .ops.cute_dsl.hc_down_silu import MAX_FUSED_M, hc_down_silu`（模块级 import）
- **hc_down_silu.py:212**：`if not current_platform.has_device_capability(90) or k % 8 != 0:` —— **存在平台检查**，但：
  - 在 `hc_down_silu()` 函数内（运行时），非模块级
  - cutlass import 在 `compile()` 内（:63）——**warmup 调用 compile() 才触发**
- **结论**：无环境变量/配置开关可禁用 cute_dsl；平台检查存在但**不阻止 warmup 进入 compile()**

### 2. 调用关系（必经 or 可选）
- attn_hc.mix（nvidia/model.py:326）**每层每 token 必经**（40 层全调用）
- _down_and_inject → hc_down_silu 是 mix 内部步骤
- **结论：hc_down_silu 是模型必经计算路径**（HC down+SiLU 投影），非可选优化

### 3. 替代实现（Hygon HIP 路径存在）
- **repo amd/hyperconnection.py:46**：`from .ops.hc_fused import hc_decode_fused`（**HIP ctypes 内核——已交付验证**）
- **真机问题：加载了 nvidia/ 而非 amd/**（traceback 实证 nvidia/model.py）
- **结论：Hygon 替代实现存在（amd/ hc_fused），但模型路由到 nvidia/（CUTLASS）**

### 4. 导入隔离（模块级 vs 运行时）
- nvidia/hyperconnection.py:40 模块级 import cute_dsl.hc_down_silu —— **安全**（cutlass 在 compile() 内，非模块级）
- cutlass import 仅 warmup decode step 触发（execute_model → mix → compile）
- **结论：模块导入隔离 OK；故障在 warmup 运行时的 compile() 触发**

## 三、最小修改方案（设计，未实施）

**方案 A（推荐）：nvidia/hyperconnection.py 平台守卫**
```python
# nvidia/hyperconnection.py _down_and_inject 内：
if current_platform.is_cuda():  # 或 vendor_name == "nvidia"
    hc_down_silu(...)  # 原 CUTLASS 路径（NVIDIA 不变）
else:
    from vllm.models.qwen4_exp.amd.ops.hc_fused import hc_decode_fused  # HIP 内核
    hc_decode_fused(...)  # Hygon 路径
```
- NVIDIA 路径零变化；Hygon 走已验证 HIP 内核
- 数学语义：amd hc_fused 与 nvidia hc_down_silu 同语义（HC down+SiLU，CPU 差分已验证）

**方案 B：模型注册路由修复**——Hygon 时注册 amd/ model class（需查 registry 机制）

## 四、回归测试设计（真机授权后执行）
1. Python 语法检查（patch 后文件）
2. CUDA 分支：import 行为不变（Mock 验证）
3. Hygon 分支：不进入 cute_dsl compile（HIP 内核初始化）
4. Warmup 完成（无 cutlass 依赖）
5. TP2 双卡初始化 + API 启动

## 五、状态
- **根因定位：完成**（cute_dsl compile() 在 Hygon warmup 触发 cutlass import）
- **修复方案：设计完成（方案 A），未实施**（真机关闭，按指令暂不修改）
- **真机验证：BLOCKED-HW**（待授权重启）
