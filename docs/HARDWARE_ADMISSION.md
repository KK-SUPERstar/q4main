# 硬件准入报告（HARDWARE_ADMISSION，2026-12-12）—— 四态分类

> 用户验收标准：同一份生产调用链、同一套算子接口、同一组测试输入，
> CPUReferenceBackend 与 SimulatedGPUBackend 双通过；未实现功能明确检测。

## 一、四态分类总表

| 组件 | CPU 已验证 | Runtime 仿真通过 | GPU 架构待验证 | 真机待验证 |
|---|---|---|---|---|
| API/Scheduler | ✅（真机 4 阶段实证）| ✅（DeviceBackend trace）| — | — |
| PyTorch Dispatcher | ✅（torch.ops.q4 注册验证）| ✅（双后端 trace）| — | — |
| KV Cache 写入 | ✅（CPU 参考 7/7）| ✅（DeviceBackend kv_write）| ⚠️ triton gfx936 JIT | **真机：JIT 执行+双卡隔离** |
| MoE 间接索引 | ✅（差分+Z3+Hypothesis）| ✅（双后端指纹）| ⚠️ gfx936 指令执行 | **真机：dispatch+性能** |
| GEMV NT | ✅（差分）| ✅ | ⚠️ | **真机** |
| GDN conv+scan | ✅（数值）| ✅ | ⚠️ | **真机** |
| HC gemv | ✅ | ✅ | ⚠️ | **真机** |
| attention 计算 | ⚠️ reference fallback | ✅ | ⚠️ flash kernel | **真机：flaggems companion 安装后** |
| Graph v3 | ✅（生命周期 6/6）| ✅（capture/replay）| ⚠️ | **真机：GLIBCXX 解决+capture 实测** |
| Sampling | ✅ | ✅ | — | — |
| TP2 RCCL | ⚠️ 环境验证（双卡）| ✅（模拟）| — | **真机：真实通信** |
| 完整词表 E2E | ✅（248320，分块=全词表逐位）| ✅（DeviceBackend）| ⚠️ | **真机：真实权重+tokenizer+性能** |
| 带宽/吞吐/峰值显存 | ⚠️ Roofline 模型 | ⚠️ 模型层 | ⚠️ | **真机：S1-S5 实测** |

## 二、双后端验收证据（P0-A）

`acceptance/math/callchain_connectivity.json`：
- 同一链路（API→scheduler→dispatcher→DeviceBackend→KV写→decode→graph→sampling）
- 同一输入（seed 2026）
- CPUReferenceBackend 与 SimulatedGPUBackend 计算阶段指纹一致
  （hc_norm/moe_sum/token 三项）
- 未实现功能检测：HygonBackend stub raise、真实权重/tokenizer 标真机

## 三、已验证汇总（可复用无卡平台）

| 验证 | 证据 |
|---|---|
| 生产调用链连通 | callchain_connectivity（双后端）|
| KV 后端兼容 | kv_backend_compat（4 层）|
| Graph 生命周期+故障 | graph_lifecycle_fault（6 场景）|
| 完整词表数值路径 | fullvocab_e2e（248320，逐位）|
| 算子形状契约 | operator_shape_tests（16/16）|
| 全部 CPU 资产 | 45 commits，git fsck 0 error |

## 四、真机专项清单（仅硬件级）

1. triton_reshape_and_cache_flash gfx936 JIT 编译+执行
2. 双 Rank KV cache 隔离（TP2 内存分区）
3. gfx936 指令执行（q4 内核 HSACO）
4. flaggems companion（flaggems_vllm）安装后 attention 真实现
5. Graph capture（GLIBCXX 3.4.32 解决后）
6. RCCL 双卡真实通信
7. 真实权重加载 + 真实 tokenizer
8. S1-S5 性能（带宽/吞吐/峰值显存）

## 五、结论

**无卡研发验证平台：建成**（DeviceBackend 双后端 + 全套 CPU 资产 +
四态分类）。同一链路/接口/输入双后端通过已证明。
**真机测试重点**：ISA 执行、显存、带宽、Graph、双卡通信——
不再排查基础软件错误。
