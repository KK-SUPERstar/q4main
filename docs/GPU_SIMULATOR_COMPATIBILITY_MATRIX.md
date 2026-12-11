# GPU 仿真器兼容性矩阵（GPU_SIMULATOR_COMPATIBILITY_MATRIX）

| 验证层级 | 仿真方案 | gfx936 型号匹配要求 | 集群可得性 | 状态 |
|---|---|---|---|---|
| API/vLLM 调度 | CPU 进程仿真 | 不需要 | ✅ | PASS（真机 4 阶段实证）|
| PyTorch Dispatcher | torch CPU + custom op | 不需要 | ✅ | PASS（torch.ops.q4 验证）|
| HIP Runtime | DeviceBackend 模拟 | 不需要 | ✅ 自研 | PASS（内存/Stream/Event/Graph）|
| Kernel 功能正确性 | CPU Reference + 可移植实现 | 需兼容执行环境 | ✅ | PASS（q4 内核 CPU 差分）|
| KV Cache 读写 | CPU 参考 7/7 + DeviceBackend | 不需要 | ✅ | PASS（功能层）|
| MoE 路由索引 | CPU 差分+Z3+Hypothesis | 不需要 | ✅ | PASS |
| Graph 生命周期 | DeviceBackend graph_capture/replay | 不需要 | ✅ | PASS（状态机）|
| HSACO/ISA 执行 | 无仿真器 | 基本需要 | ❌ | **UNKNOWN→真机** |
| GPU 显存管理 | Roofline+R08 模型 | 需硬件模型 | ⚠️ 模型层 | PASS（模型）/真机（实测）|
| GPU 性能预测 | Roofline 锚点 | 需架构模型 | ⚠️ 模型层 | PASS（仿真预测）|
| BF16 TP2 实际性能 | 无 | 需要 | ❌ | **真机** |
| RCCL 双卡通信 | RCCL（真机）| 需要 | ❌ | **真机** |

**结论：软件栈全链路（API→调度→dispatcher→runtime→kernel→KV→sampling）
仿真通过；硬件级（ISA 执行/带宽/双卡通信）必须真机。**
