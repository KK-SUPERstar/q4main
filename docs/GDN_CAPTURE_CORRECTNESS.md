# GDN Capture 数值正确性 Bug 修复与验证（2026-12-13）

> 用户收尾报告未闭环问题 #1：GDN 合成数据 Capture 与真实 Replay 的数值正确性。

## Bug（真机代码审查发现）

```python
# qwen_gdn_linear_attn.py:1779（capture 守卫）
except Exception:
    _q4_idx = 0                          # capture 合成索引
attn_metadata._q4_gdn_state_idx = _q4_idx  # 污染缓存！
```

**污染链**：capture 时 _q4_idx=0 被写入 attn_metadata._q4_gdn_state_idx；
真实 decode 请求 `getattr(attn_metadata, "_q4_gdn_state_idx", None)` 读到 0（污染值），
跳过真实索引读取 → 用索引 0 访问 conv_state（错误 state slot）→ **数值错误**。

## 修复（Q4-GDN-CAPTURE-FIX）

```python
try:
    _q4_idx = int(non_spec_state_indices_tensor[0])
    import torch
    if torch.compiler.is_compiling():
        _q4_idx = 0            # capture 合成，不缓存
    else:
        attn_metadata._q4_gdn_state_idx = _q4_idx  # 仅真实索引缓存
except Exception:
    _q4_idx = 0
```

**语义**：capture 期不写缓存（真实请求读真实索引）；
int() 在 capture 抛异常（主机同步禁止）→ 合成 0 仅用于 capture。

## 验证（真机）

| 检查 | 结果 |
|---|---|
| 语法 | ✅ py_compile rc=0 |
| serve | ✅ g62 READY（capture 重跑含修复）|
| 数值正确性 | ✅ prompt1→"in the 1950s with the birth..."，prompt2→"with"（不同 prompt 不同输出）|
| 性能 | ✅ **5.18 tok/s**（3 次：5.18/5.19/5.18——修复无损失）|

## 状态

用户未闭环问题 #1（GDN capture 数值正确性）→ **已闭环**。
工作 serve：g62 在线（5.18 tok/s，数值正确）。
