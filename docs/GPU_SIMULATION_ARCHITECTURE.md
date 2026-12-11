# GPU 仿真架构（GPU_SIMULATION_ARCHITECTURE，组合式三层）

## L1 GPU Runtime 仿真（DeviceBackend，不要求型号匹配）
```python
class DeviceBackend:
    allocate(shape, dtype)      # 设备内存（模拟字节+虚拟地址）
    launch_kernel(op, *args)     # kernel 发射（记录 op+args）
    graph_capture(fn) / replay  # v3 生命周期（dirty 状态机）
    stream/event/synchronize    # 流与同步
```
三后端：CPUReferenceBackend（真实数学）/ SimulatedGPUBackend（runtime 仿真）/
HygonBackend（真机占位，授权前 raise）。验证：vLLM 完整控制链路
（init/调度/KV 生命周期/算子分派/Graph）。

## L2 Kernel 功能仿真（CPU Reference + 可移植实现）
q4 内核 CPU 差分（MoE/GEMV/GDN/HC）+ KV 写 7/7（BF16 逐位/block/布局/
无效 slot/批量/双 Rank/全 cache）+ Z3 索引证明 + Hypothesis 属性。

## L3 架构性能仿真（Roofline 模型，需架构适配）
锚点：lm_head 1059.4 / MoE 825 / GDN 181.49 / elem 1220 GB/s；
R08 生命周期峰值 58.57 GiB；CU 队列 80.2%；MTP 控制器仿真。
**gfx936 微架构（CU/Wavefront/VGPR/LDS 实测行为）= 真机项。**

## 诚实分级
- CPU 功能验证 ✅（数值/边界/索引）
- GPU 架构模拟 ⚠️（Roofline 模型，非指令级）
- 框架运行时模拟 ✅（DeviceBackend 端到端）
- 真实硬件执行 ❌（真机授权后）
