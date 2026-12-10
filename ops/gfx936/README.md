# gfx936 目标架构（生产目标）

当前状态：**PORTED**（可构建），未 HW_VERIFIED。

## 已有产物

| 文件 | 大小 | 说明 |
|---|---|---|
| `build/gemv_gfx936.o` | 86,288 B | `hipcc --offload-arch=gfx936` 编译 gemv_bench.hip，rc=0 |

构建命令（CPU 节点即可，不需真卡）：

```bash
source /public/software/compiler/rocm/dtk-26.10/env.sh
hipcc --offload-arch=gfx936 -O3 -std=c++17 -Igemv -c gemv/gemv_bench.hip -o build/gemv_gfx936.o
```

**离线编译成功只代表构建通过，不代表可执行。** 真卡必须重跑数值对拍与性能测试。

## 必须重测、不得沿用的 gfx906 参数

1. `gemv_dispatch.h` 的 `q4g_pick()` 阈值（`K<=512 → rows8` 等）——基于 64 CU / 15.98 GiB 实测。
2. 每 CTA 行数（row / rows4 / rows8）与线程数 256 —— 取决于 CU 数与 wavefront 宽度。
3. 官方 HBM 带宽、FP16 峰值 —— gfx936 规格不同，不得套用 gfx906 的 645 GB/s 与 26.5 TFLOPS。
4. 专家 offload 可行性结论 —— gfx906 的"重叠 1.5%、不可行"是 Gen3 PCIe 结论，gfx936 平台需按
   实际缓存命中率与 HBM 容量重新评估。

## 待办（取得真机后）

- [ ] 硬件自检：CU 数、HBM 容量、频率、NUMA
- [ ] 微基准：HBM 读写、H2D/D2H、launch 开销
- [ ] GEMV 真实形状重跑 + 重新定型阈值
- [ ] Grouped GEMM 真实形状重跑
- [ ] 与 gfx906 结果并列对比，写入 `ops/STATUS.md`
