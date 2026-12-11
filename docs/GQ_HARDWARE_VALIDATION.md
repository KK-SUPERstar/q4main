# GQ 硬件验证（GQ_HARDWARE_VALIDATION，四级独立）

| 级 | 验收 | 状态 | 证据 |
|---|---|---|---|
| L1 | CPU自动化 | **PASS** | GQ五层聚合 AGGREGATED: PASS（53a586a）|
| L2 | gfx936离线编译 | **PASS** | 4 .so 编译rc=0+SHA256+nm符号（GQ05/17）|
| L3 | 昆山DCU通用栈 | BLOCKED-HW | 需设备授权（Mini模型真机）|
| L4 | gfx936 BF16生产 | BLOCKED-HW | 需真机（完整权重+TP2+性能）|

**禁止低级别替代高级别**：L1/L2 PASS ≠ L3/L4 PASS（真机实测为准）。
