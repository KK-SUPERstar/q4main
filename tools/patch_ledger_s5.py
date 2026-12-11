#!/usr/bin/env python3
"""台账 S.5 追加 + /tmp 空间诊断。幂等。"""
import shutil
from pathlib import Path

p = Path("/public/home/ac9nhstknb/q4main/docs/MASTER_TASK_LEDGER.md")
s = p.read_text()
if "S.5 SwiGLU 去中间舍入" in s:
    print("skip")
else:
    s += """
### S.5 SwiGLU 去中间舍入：端到端影响量级（`swiglu_logits_bound.py`，ANALYTIC/MC）

用户第 4 条要求"不能仅凭更接近 FP64 宣布数学语义等价"。本轮给出量化结论：

- 单元级（2000 次蒙特卡洛，随机 bf16 量级权重）：单层 FFN 输出差 mean 3.56e-3 / p99 5.24e-3 / max 7.26e-3。
- 传播级（40 层残差流，gain=0.9）：|Δlogits| 量级 **0.0516**；bf16 在 |logit|≈30 处步长 0.0625，
  半个步长 0.03125 → **0.0516 > 0.03125**。
- 判定：**存在改变 argmax 的可能，不能宣布等价**。差异与 bf16 自身量化噪声（相对 2^-9）同阶，
  既不能判"无害"也不能判"有害"——**必须真机逐层差分 + 最终 logits + 贪心/采样生成行为对比**
  才能准入。生产路径默认保留 `bf16(G⊙U)` 中间舍入；`down_premult` 的 fp32 寄存器消费作为
  可关闭的候选路径（`Q4_MOE_PREMULT=0` 回退）。
- 该结论是随机权重的量级估计，不是严格上界，不替代实测。
"""
    p.write_text(s)
    print("appended")

for d in ("/tmp", "/public/home/ac9nhstknb", "/public/home/ac9nhstknb/q4main"):
    try:
        t, u, f = shutil.disk_usage(d)
        print(f"{d}: total={t/2**30:.1f}G used={u/2**30:.1f}G free={f/2**30:.1f}G")
    except Exception as e:
        print(d, "ERR", e)
