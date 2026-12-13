# FULL Graph 最终根因：torch.compile AOT 追踪限制（2026-12-13）

## FULL graph (VLLM_USE_BREAKABLE_CUDAGRAPH=0) 失败链

| 尝试 | 错误 |
|---|---|
| 首次 | torch._dynamo: Attempted to call function marked as skipped: **posix.stat**（get_switch 的 os.path.getmtime）|
| 修复1 | Q4-COMPILE-GUARD: is_compiling() 时跳过 stat | 
| 修复1后 | Failed to trace builtin operator（attn_hc.mix 路径的 Python 内建）|

## 根因

FULL graph 走 torch.compile AOT 编译整个 model forward——
我们的 dispatch 路径（amd/model.py → hyperconnection.mix → q4runtime.get_switch）
含 Python 内建（stat/tensor 索引/try-except）无法被 AOT 追踪。

breakable PIECEWISE 模式**不走 AOT compile**（逐 op capture），
所以我们的路径可用——这是 5.18 tok/s 的工作模式。

## 结论（诚实）

| 模式 | 状态 | 性能 |
|---|---|---|
| Eager | ✅ | 0.93 tok/s |
| PIECEWISE graph（breakable）| ✅ | **5.18 tok/s** |
| FULL graph（AOT compile）| ❌ torch.compile 追踪限制 | — |

**通往 FULL graph 的技术路径**（若继续）：
1. dispatch 路径 AOT 安全化：get_switch 编译期常量折叠（当前 compile guard 部分生效），
   mix 路径消除所有 Python 内建（torch.compiler.allow_in_graph 或重构）
2. 这是 vLLM/torch.compile 深度改造——多轮迭代（每个 builtin 逐一处理）

**当前真实上限**：5.18 tok/s（PIECEWISE graph）。
200+ 需要 FULL graph AOT 安全化（多轮）或 vLLM 上游支持。
