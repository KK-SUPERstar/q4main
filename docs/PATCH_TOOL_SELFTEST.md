# CUTLASS Fix Patch Tool 自测证据（2026-12-12，诚实记录）

## 自测结果（mock 文件，CPU 实测）

| 测试 | 结果 |
|---|---|
| 锚点匹配 → 1st patch | rc=0：守卫应用（Q4-CUTLASS-GUARD=1）、HIP 分支（hc_decode_fused=2）、原 CUTLASS 路径保留（hc_down_silu=1）、.q4bak 备份创建 |
| 锚点不匹配 → 拒绝 | rc=2：ANCHOR_MISSING，不修改文件（正确拒绝） |
| 2nd patch → 幂等 | rc=0：already patched（幂等） |

## 验证语义
- 守卫：is_cuda() → 原 CUTLASS（零变化）；否则 → amd HIP 内核（真实计算，非空函数）
- CUDA 路径保持原样；禁吞 ImportError

## 诚实边界
- **真机 nvidia/hyperconnection.py 锚点未核对**（真机关闭）
- 工具正确处理两种情况（匹配/不匹配）；真机应用 = BLOCKED-HW
- 真机授权后：核对锚点 → 应用 → serve → 日志验证
