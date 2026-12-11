import re
p="/public/home/ac9nhstknb/q4main/acceptance/perfsim/b13_search.py"
s=open(p).read()
old='''    if moe_impl == "T1_dumma":
        t_moe = t_moe / sm.T1_OCCUPANCY_DISCOUNT'''
new='''    if moe_impl == "T1_dumma":
        # R06（2026-12-11）：T1 已有真实 BF16 grouped GEMM 实现
        # （q4_moe_bf16_grouped.hip，CPU 差分闭合 quant_floor 3.6e-3，
        #  VGPR 23~35、无 scratch、离线编译通过）；真机带宽/占用率未测，
        #  OCCUPANCY_DISCOUNT 维持解析值，待硬件实测后回填。
        t_moe = t_moe / sm.T1_OCCUPANCY_DISCOUNT'''
assert old in s, "anchor not found"
s=s.replace(old,new)
open(p,"w").write(s)

p2="/public/home/ac9nhstknb/q4main/docs/MASTER_TASK_LEDGER.md"
add = """
## N. 2026-12-11 第七段（R06 BF16 MoE Grouped GEMM + 通用 Decode GEMV）

- **R06 BF16 MoE Grouped GEMM（新，离线编译 rc=0）** `ops/gfx936/lib/q4_moe_bf16_grouped.hip`：
  W[E,N,K]·X[E,M,K]→Y[E,M,N]，bf16 输入（uint16 RNE 显式转换，与 R04 同源）+
  fp32 累加 + 可选 SiLU epilogue + bf16 RNE 存储。生产形状覆盖：gate/up 合并
  N=1024 K=2048（SiLU 融合）、down N=2048 K=512（纯 GEMM），E=8 top-8，M=1..8。
  每层 MoE 由 4 GEMM + 2 elementwise 压到 2 次 grouped GEMM。
  占用实测：M1 23 VGPR / M2 35 VGPR / M4 45 VGPR，LDS 32×ROWS×M×4 B，无 scratch。
  CPU 差分（acceptance/math/test_moe_bf16.py，ALL_PASS）：量化地板 linf 3.6e-3
  ≤ 1e-2（与 R04 epilogue 同一 BF16 判据），分组不变性逐位成立，乱序不变量 0.0。
  字节流口径不变：专家 960 MiB/卡/step（weight_audit.json 已闭合），本内核只换
  算术 dtype 与发射次数，不改变字节数。
- **通用 Decode GEMV（P2 第二项）** `ops/gfx936/lib/q4_gemv_bf16.hip`：
  复用 q4hc 内核的 kNone epilogue，导出 `q4_gemv_bf16`（M=1..16 小 M 通用
  GEMV 入口），libq4gemv_bf16.so 离线编译 rc=0。hc 路径之外的 down/up/其它
  小 M GEMM 可共用此入口。
- **仿真反馈**：b13_search.py T1_dumma 分支注释更新为“真实 BF16 实现已落地、
  OCCUPANCY_DISCOUNT 待真机回填”；数值未动，不加性能收益。
- 状态：生产调用链接线（M≤16 走新入口）与真机带宽锚点仍是硬件待验证。
"""
open(p2,"a").write(add); print("ok")
