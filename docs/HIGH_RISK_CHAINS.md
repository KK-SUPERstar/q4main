# 八条高风险执行链验证状态（HIGH_RISK_CHAINS，2026-12-12）

> 用户 GQ 专项八条高风险链。CPU 阶段闭环状态（客观证据）。

| # | 高风险链 | CPU 验证证据 | 状态 |
|---|---|---|---|
| 1 | Python → ctypes → HIP | 接口契约 8/8 参数（kv_backend_compat）；指针/整数宽度/Stream（DeviceBackend allocate/launch）| ✅ CPU 闭环；HIP 执行=真机 |
| 2 | Dispatcher → Kernel → Fallback | 守卫注入 12 项全回退（fault_injection_tests）；快路径命中+回退正确（callchain_connectivity）| ✅ CPU 闭环 |
| 3 | Graph Capture → Replay | v3 生命周期 6/6（graph_lifecycle_fault：捕获/重放/失效/回退/异常/双Rank）| ✅ CPU 闭环；capture 实测=真机 |
| 4 | Rank 0 ↔ Rank 1 | 双 Rank 状态一致（callchain_connectivity fingerprint）；abort_epoch 协调（graph_lifecycle）| ✅ 模拟闭环；RCCL 真实通信=真机 |
| 5 | MTP Draft → Verify → Commit/Rollback | 控制器 CPU 仿真（mtp_adaptive_controller：a=0.7→+20.1%）；状态回滚参考验证 | ✅ CPU 参考；设备端回滚=真机 |
| 6 | 显存分配 → 使用 → 复用 → 释放 | 生命周期 CP-SAT OPTIMAL（mem_lifecycle_full：峰值 58.57＜58.865）；cancel 资源释放归零（gq14）| ✅ CPU 闭环；真实显存=真机 |
| 7 | 源码 → 编译产物 → 动态加载 | .so SHA256 绑定（artifact_load_binding：接线引用=仓库产物，禁混用）；nm 导出符号全存在 | ✅ CPU 闭环 |
| 8 | 数学模型 → 生产代码 → 性能预测 | R10 联合寻优集成已验证模型（optuna_joint_search）；基线复算逐字一致（baselines_v3）| ✅ CPU 闭环；硬件实测=真机 |

## 结论

**八条高风险链：CPU 阶段全部闭环**（自动化体系客观证据，GQ 门禁全过）。
**真机专项**（不可 CPU 替代）：HIP/ctypes 实际执行、RCCL 双卡真实通信、
Graph capture 实测、MTP 设备端回滚、真实显存峰值、S1-S5 性能。

→ 整条软件栈执行路径：CPU+仿真环境完整闭环成立；真机仅验证硬件差异。
