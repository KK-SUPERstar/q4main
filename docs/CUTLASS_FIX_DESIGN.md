
## 六、方案 A 数学等价性验证（补充证据）

amd/ops/hc_fused.py 语义（repo 实证）：
- `q4_hc_gemv_down_silu`：down GEMM + SiLU epilogue（silu 前 256 列，注入列直通）
- `q4_hc_up_gate_mix`：up GEMM + sigmoid + gate_mix 三合一
- 与 nvidia hc_down_silu 同语义（HC down+SiLU 投影）

数值等价性（已 CPU 验证，acceptance/math/test_hc_gemv.py）：
- down 侧 GEMM 输出不做 bf16 舍入直接 silu（偏差 ≤4e-4）
- up 侧 gate 保留 fp32（偏差 1.5e-3~3.2e-3，判据 1e-2）
- 生产形状 HC=4/HD=512/K=256 匹配；M≤16 decode 守卫

**结论：方案 A（Hygon 走 amd hc_fused HIP 内核）数学等价性已由 CPU 差分验证支撑。**
NVIDIA 路径零变化（is_cuda 守卫）；Hygon 路径进入已验证 HIP 内核。
