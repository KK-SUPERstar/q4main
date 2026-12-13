# FULL Graph AOT 安全化修复链（2026-12-13，迭代发现）

> 目标：FULL graph（torch.compile AOT）消除逐层 Python 编排 → 200+ tok/s。

## 修复链（每次修复揭示下一个 builtin）

| # | builtin | 位置 | 修复 | 结果 |
|---|---|---|---|---|
| 1 | posix.stat | q4runtime.state._read 的 os.path.getmtime | Q4-COMPILE-GUARD: is_compiling() 跳过 stat | ✅ 越过 |
| 2 | builtin mod ['str','tuple'] | _lr_note 的 % 格式化（hc_fused） | Q4-NOTE-COMPILE: is_compiling() return | ✅ 越过 |
| 3 | 更多 builtin | mix/dispatch 路径深层 | 待定位 | ❌ 仍失败 |

## 结论

FULL graph 要求 dispatch 路径**完全 AOT 安全**（零 Python 内建）：
- stat（文件系统）→ 已守卫
- mod（字符串格式化）→ 已守卫  
- 预计还有：tensor 索引、try-except、dict 访问等——**多轮迭代**

每轮修复成本：定位 builtin → patch → 重启 serve（5-8 分钟）→ 发现下一个。
保守估计 5-10 轮才能清空路径（每个算子文件的每个内建）。

## 当前状态（工作 serve 已恢复）

| 模式 | 状态 | 性能 |
|---|---|---|
| PIECEWISE graph | ✅（g52 已恢复）| 5.18 tok/s |
| FULL graph | ⏳ AOT 安全化进行中（2/∞ builtins 已守卫）| — |

## 决策

PIECEWISE（5.18）是当前可用上限。FULL graph 是通往 200+ 的唯一架构路径，
但需多轮 AOT 安全化（每轮 10-15 分钟）。路线已明确，迭代继续。
