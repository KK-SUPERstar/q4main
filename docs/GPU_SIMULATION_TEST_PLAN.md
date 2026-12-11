# GPU 仿真测试计划（GPU_SIMULATION_TEST_PLAN）+ L1-L3 自动化入口

## 一键回归入口
```bash
source tools/activate_q4math.sh
# L1 运行时仿真
$Q4PY acceptance/math/device_backend.py          # DeviceBackend 双后端全链路
# L2 内核功能
$Q4PY acceptance/math/kv_write_cpu_reference.py  # KV 写 7/7
$Q4PY acceptance/math/test_moe_bf16_indirect_cpu.py   # MoE 差分
$Q4PY acceptance/math/test_gemv_bf16_nt_cpu.py       # GEMV 差分
$Q4PY acceptance/math/z3_moe_indirect_proof.py      # Z3
$Q4PY acceptance/math/htest_new_kernels.py          # Hypothesis
# L3 架构模型
$Q4PY acceptance/math/roofline_per_operator.py
$Q4PY acceptance/math/mem_lifecycle_full.py
$Q4PY acceptance/math/mtp_adaptive_controller.py
# 门禁
$Q4PY tools/preflight.py py <script>
```

## KV Cache 算子缺失问题的仿真解决路径
1. 静态：flash_attn.py:1452 → _C_cache_ops（CUDA-only，R00 实证）
2. 替代：triton_reshape_and_cache_flash（flaggems impl:478 实证选择）
3. 接口：8/8 参数匹配（CPU 参考仿真验证）
4. 运行时：DeviceBackend.launch_kernel("kv_write") 端到端
5. 真机：HygonBackend（授权后）

## 失败自动定位
- 完整日志 + 失败输入保留（本 session 实测：T3/T6/bool/graph_id 四轮修复）
- Kernel 与调用路径记录（trace 数组）
- 差分报告 JSON + 版本 SHA256（git_sha 头）
