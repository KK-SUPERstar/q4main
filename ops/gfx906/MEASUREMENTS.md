# gfx906 算子实测基线（Qwen4 真实形状）

硬件：gfx906 DCU，64 CU，15.98 GiB HBM，`gfx906:sramecc-:xnack-`。
工具链：DTK 26.10，hipcc 报 `dcc 26.04.0`（clang 17）。编译 `--offload-arch=gfx906`。
所有数字均为本机实测。未采集到的项目标 `UNMEASURABLE`，不做推算填充。

---

## 1. 测量口径（V2.0 六条修正）

**① 有效带宽的字节数定义**
GEMV 使用 `bytes = N*K*2`（权重，唯一主项）。`x` 为 `K*2` 且被全部 CTA 复用、常驻 L2；
`y` 为 `N*4`，仅为权重的 1/512。不计入。MoE 使用 `bytes = E*N*K*2`。
早期把 `x` 重复计入导致带宽虚高，已废弃。

**② 双 stream 的收益表述**
专家搬运双 stream 相对串行只重叠 1.5%，正确表述是"重叠比例 1.5%"，不是"1.015 倍加速"。
`copy:compute ≈ 11.8:1` 说明搬运主导，重叠上限被 PCIe 锁死。任何把 1.5% 写成加速比的说法不成立。

**③ FP16 理论峰值的依据**
本机未实测 FP16 峰值算力。26.5 TFLOPS 为厂商标称规格，标注 `SPEC-NOT-MEASURED`，
不作为实测吞吐的分母使用；GEMV 只报 GB/s，不报"峰值占比"。

**④ 冷启动 / 稳态必须分开**
同一条 kernel 在三种状态下差 5 倍，混用会得出错误结论：

| 状态 | 条件 | N=256,K=2048 实测 |
|---|---|---|
| 冷态 | 刚分配显存 / 大 buffer（970 MiB）刚被读空 | 40–45 µs（与 N、K 无关的平台） |
| L2 热态 | dW 刚被 memset 写过，前 1 MiB 在 L2 | 8.57 µs（高估） |
| 稳态 | 独立分配 + 20 次预热后测 | 8.0 µs（rows4，采用值） |

`v1` 在小 shape 上反复出现 45.1 µs 常数，已确认是"首次触碰新分配显存 + 低 CTA 并行"的冷态伪影，
不是带宽结果。本文件所有 GEMV 数据走"独立分配 + 20 warm + 9×20 median"。

**⑤ 局部算子 ≠ 端到端**
第 3 节的 2.958 ms 是 15 个线性层各执行 1 次的算子时间总和，
不含 attention、GDN 递归、MoE 调度、sampling。不得当作 decode 延迟或 tokens/s 使用。

**⑥ gfx906 结论不外推到 gfx936**
专家 offload 在 gfx906 + Gen3 PCIe 上不可行（第 5 节），这是总线结论，不是 gfx936 结论。
gfx936 有独立缓存层级与更大显存，必须按实际命中率重测后才能下判断。

---

## 2. 硬件基线

| 项目 | 实测 | 方法 |
|---|---|---|
| HBM D2D copy | 645 GB/s | rocm-bandwidth-test，256 MB |
| HBM copy kernel | 661 GB/s | 自研 copy kernel |
| HBM read | 721 GB/s | 自研 read kernel |
| HBM write | 644 GB/s | 自研 write kernel |
| H2D pinned | 12.97–13.78 GB/s | 4–256 MB 扫 |
| D2H pinned | 14.01–14.14 GB/s | 同上 |
| H2D pageable | 11.40 GB/s | 同上 |
| 双向 pinned | 24.43 GB/s | 同时 H2D+D2H |
| Kernel launch | 3.04 µs | 空 kernel，hipEvent |
| NUMA GPU→CPU | node1=20，node0/2/3=36 | 拓扑距离 |
| 频率 / 功耗 / 温度 | UNMEASURABLE | rocprof 后处理缺 python3 且硬编码 `/opt/dtk-26.04.2/bin/rocminfo` |
| PMC 硬件计数器 | UNMEASURABLE | 同上，`rocprof --stats` 无法出数 |

---

## 3. FP16 GEMV（定型结果）

`y[N] = W[N,K] · x[K]`，FP16 输入，FP32 累加。三种 kernel 由 `gemv_dispatch.h` 按形状选择：

- `row`：1 行/CTA，256 线程
- `rows4`：4 行/CTA，每行 64 线程
- `rows8`：8 行/CTA，每行 32 线程

| shape | N | K | impl | ms | GB/s |
|---|---|---|---|---|---|
| lm_head | 248320 | 2048 | row | 1.3317 | 763.75 |
| embed_tokens | 248320 | 2048 | row | 1.3317 | 763.78 |
| moe_gate_up | 1024 | 2048 | rows4 | 0.0175 | 239.47 |
| moe_down | 2048 | 512 | rows8 | 0.0085 | 247.97 |
| moe_router | 256 | 2048 | rows4 | 0.0080 | 131.05 |
| shared_gate | 512 | 2048 | rows4 | 0.0110 | 189.93 |
| shared_down | 2048 | 512 | rows8 | 0.0082 | 256.46 |
| attn_q | 8192 | 2048 | row | 0.0555 | 604.09 |
| attn_kv | 512 | 2048 | rows4 | 0.0111 | 189.24 |
| attn_o | 2048 | 4096 | row | 0.0348 | 482.36 |
| gdn_qkv | 8192 | 2048 | row | 0.0508 | 660.10 |
| gdn_z | 4096 | 2048 | row | 0.0290 | 578.75 |
| gdn_out | 2048 | 4096 | row | 0.0319 | 525.65 |
| hc_up | 8192 | 256 | rows8 | 0.0106 | 395.62 |
| hc_down | 256 | 8192 | rows4 | 0.0173 | 241.90 |
| **合计** | | | | **2.9577** | |

对照 hipBLAS（`hipblasGemmEx`，m=1，同形状同进程）：**26.8232 ms**。
比值为 **9.07×**（仅线性层算子之和，见口径⑤）。

数值正确性：FP32 参考对拍，最大绝对误差 ≤ 8.8e-5，最大相对误差 ≤ 6.8e-7，无 NaN/Inf。

**定型规则的来源**（实测，非经验值）：
- `K ≤ 512` → rows8：每行只 512 B，row 路径每 CTA 仅 32 线程有效，`hc_up` 从 43.5 µs 降到 10.6 µs
- `K < 1024` / `N ≤ 512` / `N ≤ 1024 且 K ≤ 2048` → rows4
- 其余 → row：N 大时并行度主导，lm_head 到 763.75 GB/s（超过 D2D copy 645，接近 read 721，符合读多写少特征）

资源占用（`hipFuncGetAttributes`）：row 21 regs/128 B LDS；rows4 20 regs/32 B；rows8 23 regs/32 B。

---

## 4. MoE Grouped GEMM（真实 TP1 形状）

每层 top-8 专家，E=8。权重按真实 header：`gate_up [1024,2048]`（4 MiB/专家）、`down [2048,512]`（2 MiB/专家）。

**gate_up（8×[1024,2048]，32 MiB）**

| M | 逐次 launch | fused rows1 | fused rows4 | 最优 GB/s |
|---|---|---|---|---|
| 1 | 105.1 µs | **51.1 µs** | 73.1 µs | 656 |
| 2 | 194.7 | **64.1** | 106.1 | 523 |
| 4 | 375.2 | 114.6 | **83.9** | 400 |
| 8 | 730.2 | 239.9 | **195.2** | 172 |

**down（8×[2048,512]，16 MiB）**

| M | 逐次 launch | fused rows1 | fused rows4 | 最优 GB/s |
|---|---|---|---|---|
| 1 | 124.7 µs | 67.6 | **32.8** | 511 |
| 2 | 238.6 | 79.1 | **41.9** | 400 |
| 4 | 466.0 | 143.9 | **60.1** | 279 |
| 8 | 912.3 | 282.4 | **100.9** | 166 |

单次融合 vs 逐专家 launch：gate_up M=1 **2.06×**，down M=1 **3.80×**。
正确性：fused 与 loop 逐元素比对 `maxAbsErr=0, relErr=0`；资源 23 regs / 32 B LDS。

M≥8 时带宽掉到 170 GB/s 一档，是行数超过 SM 并行度后的尾效应，属已知边界，不再强行优化。

---

## 5. 专家权重传输流水线（gfx906 结论：不可行）

真实单专家 6 MiB（gate_up 4 + down 2），top-8 = 48 MiB/层，40 层 = 1.875 GiB/token。
H2D pinned 13.0 GB/s → 单 token 搬运 144 ms，双 stream 重叠仅 1.5%。
`copy:compute ≈ 11.8:1`。结论：**gfx906 + Gen3 上按 top-k 搬专家不可行**，已停止在同一方案上继续搜索。
该结论仅对 gfx906 成立（口径⑥）。

---

## 6. 复现

```bash
# 编译（CPU 节点，不占 DCU）
source /public/software/compiler/rocm/dtk-26.10/env.sh
hipcc --offload-arch=gfx906 -O3 -std=c++17 -Igemv -o bin/gemv_disp gemv/gemv_bench.hip -lhipblas
hipcc --offload-arch=gfx906 -O3 -std=c++17 -o bin/moe_grouped moe/moe_grouped.hip
# 运行（Job Array 一次提交，见 ops/gfx906/scripts/run_array.sbatch）
```

gfx936 目标编译（仅证明可构建，不代表可执行）：
```bash
hipcc --offload-arch=gfx936 -O3 -std=c++17 -Igemv -c gemv/gemv_bench.hip -o build/gemv_gfx936.o
```
产物 86,288 B，`rc=0`。**PORTED，未做 HW_VERIFIED。**
