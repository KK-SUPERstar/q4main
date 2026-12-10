# 第五轮：Wave32/Wave64 全仓库审计、Router 精度定论、MTP verify 失败分析

2026-12-09。平台 gfx906（wave64）+ DTK 26.10，编译在 login01 CPU 节点。

---

## 一、Wave32/Wave64 专项审计

### 1.1 扫描结果

在 `ops/` 与 `vllm/` 全量扫描六类模式：`>>5`、`&31`、`0xffffffff`、
`__shfl*`、`__ballot`、`warpSize`、提前 `return`。命中集中在 7 个 `.hip/.h` 文件，
Python/Triton 侧无命中（Triton 的 `tl.arange(0,32)` 是逻辑形状，不映射到硬件
wave 边界，安全）。

### 1.2 判定：三类，不能一刀切

**（A）合法的逻辑 32 线程子组 —— 17 处，不改**

`lane = tid & 31` / `warp = tid >> 5` 用来把 block 切成若干"每组 32 线程"的
逻辑单元，**归约走 shared memory**（`red[warp][lane]` 或 `smem[lane]`），
从不调用 `__shfl`。逻辑组边界与硬件 wave 边界无关，因此在 wave64 上正确。

涉及：`gdn_ops.hip` decode v2（`j = jb*32 + lane` 是列索引，归约靠
`lkv[warp][lane]`）、`gemv_bench.hip`、`gemv_dispatch.h`、`qsa_ops.hip`
indexer 的列索引。

**（B）合法但依赖隐式性质 —— 12 处，已显式化**

`for (off = 16; off > 0; off >>= 1) v += __shfl_down(v, off);` 后接
`if (lane == 0)` 取结果。这在 wave64 上正确，因为 `off` 最大 16，
归约链路覆盖 0..31，lane 0 得到本段 32 个的和、lane 32 得到 32..63 的和，
恰好等于两个逻辑组各自的结果。

**但它正确得"侥幸"**：`__shfl_down(v, delta)` 的第三参数 width 缺省等于
warpSize（64），语义是"64 段内下移"。一旦有人把 off 改成 32 起，或把组的
宽度改成 16，结果立刻错而不报错。

处置：全部补上显式 width，语义不再依赖 off 的上界。

```c
- v += __shfl_down(v, off);
+ v += __shfl_down(v, off, 32);
```

共 21 处（`gemv_bench` 6、`gemv_dispatch.h` 3、`moe_grouped` 3、
`expert_pipe` 2、`fuse_ops` 3、`qsa_ops` 4）。`gdn_ops` 0 处（它本来就用
shared memory 归约）。

**（C）错误的硬件 warp 假设 —— 3 个 kernel，已删除**

`qsa_ops.hip` 旧的 `qsa_attn_warp` / `qsa_attn_split_warp` / `qsa_attn_merge_warp`：

```c
int w = (blockIdx.x*blockDim.x + threadIdx.x) >> 5;   // 一个 wavefront 算出两个 w
if (w >= total) return;                                // 半个 wavefront 退出
p = __shfl_sync(0xffffffffULL, p, 0);                  // 却声明 64 lane 全在
```

这是 0x1016 的直接原因。三个 kernel 与其整段调用一起删除，注释保留原因，
指向 `qsa/attn64.hip`。**不留在 #if 0 里**——留着只会有人再打开。

### 1.3 另一处边界：`lkv[8][32]`

`gdn_ops.hip` 的 `__shared__ float lkv[8][32]` 隐含"逻辑 warp 数 ≤ 8"，
即 `blockDim ≤ 256`。当前调用是 256，安全；若有人改成 512 就静默越界。
已在审计报告中列为**待加固项**，不建议现在改（会改变已验证的 kernel 布局）。

### 1.4 回归验证：修补没有改变数值

同一批作业重跑 4 个受影响的可执行文件：

| 程序 | 关键指标 | 修补前 | 修补后 |
|---|---|---|---|
| `gdn_ops` decode v2 | maxAbsErr | 5.96e-08 | **5.96e-08** |
| `gdn_ops` decode v2 | 时间 | 53.8 µs | **53.8 µs** |
| `moe_grouped` M=1 fused | 时间 / 带宽 | 51.1 µs / 656 GB/s | **50.9 µs / 659.7 GB/s** |
| `moe_grouped` 对拍 | maxAbsErr | 0 | **0** |
| `fuse_ops` hc | maxAbsErr | 0 | **0** |
| `fuse_ops` router | maxAbsErr | 7.45e-08 | **7.45e-08** |

数值与性能都在噪声内，显式 width 是纯语义加固。

---

## 二、Router：FP32 路径完胜，half2 路径应废弃

上一轮我用 `__hmul2` 换带宽，把误差从 3.58e-07 抬到 7.28e-04。本轮补上
fp32 FMA 路径与四类边界输入，结论推翻了那个权衡。

| 输入 | 实现 | 时间 | maxAbsErr | top-8 错几个 |
|---|---|---|---|---|
| random | fp32_fma | **8.02 µs** | 1.99e-06 | 0 |
| random | half2_mul | 8.03 µs | 1.95e-03 | 0 |
| **near_equal** | **fp32_fma** | **8.00 µs** | **4.21e-06** | **0** |
| **near_equal** | **half2_mul** | 8.04 µs | 2.00e-03 | **7** |
| top8_boundary | fp32_fma | 8.00 µs | 1.99e-06 | 0 |
| top8_boundary | half2_mul | 8.06 µs | 1.95e-03 | 0 |
| extreme | fp32_fma | 7.97 µs | 3.11e-07 | 0 |
| extreme | half2_mul | 8.10 µs | 8.37e-02 | 0 |

三件事：

1. **fp32 不比 half 慢**（8.00 vs 8.03 µs，差 0.4%，噪声内）。
2. **near_equal 输入下 half 路径选错 7 个专家（共 8 个）**。误差 2e-3 足以
   让原本相差 1e-4 的 logits 换序。这不是精度问题，是**路由崩溃**。
3. extreme 输入（一行全 30.0、一行全 0）half 误差 8.37e-02，fp32 是 3.11e-07。

原因很直接：瓶颈在权重读取（权重是 fp16，读多少字节是固定的），不在乘加。
用 half 乘不减少任何字节，只损失精度。**上一轮的"精度换带宽"是个假权衡。**

处置：`b03.router_v2` 的实现改为 `dot_fp32`，速度不变、精度回到 1e-06 量级；
`half2_mul` 路径在注册表里标 REJECTED，理由写清"同速但 near_equal 下错 7/8"。

---

## 三、MTP verify：模板化失败，原因与正确方向

上一轮的判断是"运行时 `acc[q]` 溢出到 local memory，模板化就能到 4-6×"。
本轮把 K 做成模板参数，**结果更慢**：

| K | 上一轮(运行时下标) | 本轮(模板+LDS) | 变化 |
|---|---|---|---|
| 1 | 2023 µs | 2385 µs | −18% |
| 2 | 3283 µs | 4409 µs | −34% |
| 4 | 5738 µs | **15042 µs** | **−162%** |
| 8 | 10544 µs | **55243 µs** | **−424%** |

模板化本身是对的（`acc[K]` 确实进了寄存器），**错的是我同时把 X 搬进了 LDS**。

分析：结构是"一个 CTA 算一个输出行"，共有 248320 个 CTA。每个 CTA 都要读
完整的 X（K 行）。K=8 时是 32 KB × 248320 = **7.9 GB 的重复读**。原本从
L2 读（32 KB 装得下 4 MB 的 L2），加 LDS 之后变成"每个 CTA 先花一次
全局读填充 32 KB LDS，再从 LDS 读 K 次"——LDS 带宽低于 L2，且 32 KB 动态
共享内存把 occupancy 压到 1 CTA/CU。两头变差。

**正确结构不是行并行，是"输出行分块 × X 常驻"**：

```
grid = ceil(N / TILE)
每 CTA:  X[K][KK] 一次性装 LDS (K=8 时 32 KB)
         循环 TILE 行, 每行流式读 W (4 KB), 算 K 个点积
```
LDS 填充次数从 248320 次降到 N/TILE 次（TILE=32 时 7760 次），X 的重复读
降 32 倍；W 的读取代价不变（本来就要读满 970 MiB）。理论上 K=8 应接近
970 MiB / 645 GB/s ≈ 1.5 ms，即 8× 摊销。

**这是下一轮第一优先，也是 MTP 能不能成立的前提。** 本轮不做，因为
它要重写 kernel 的循环结构而不是改参数，且必须重测 TILE 与 occupancy 的
交互。在拿到 ≥3× 之前，MTP 不接线——这一点没有松动。

---

## 四、N-gram：38.15 GiB 装不下 15.98 GiB，缓存/预取不能被跳过

用户明确要求不要因为局部查表快就取消缓存与预取。本轮补了真实规模与传输：

**容量**：128 shard × 305 MiB = **38.15 GiB**，设备 **15.98 GiB**，`fits = 0`。

**H2D 传输**：

| 数据量 | pageable | pinned |
|---|---|---|
| 305 MiB | 28.03 ms / 11.41 GB/s | 24.67 ms / 12.97 GB/s |
| 1 GiB | 93.59 ms / 11.47 GB/s | 82.63 ms / 12.99 GB/s |

全表 38.15 GiB 按 13 GB/s 需要 **50 分钟**。预加载整表在架构上不成立。

**查表本身（单 shard 全随机 id）**：

| N | 时间 | 带宽 | ns/行 | 行/µs |
|---|---|---|---|---|
| 1 | 4.39 µs | 0.06 GB/s | 4394 | 0.2 |
| 64 | 4.96 µs | 3.30 GB/s | 77.5 | 12.9 |
| 512 | 6.45 µs | 20.32 GB/s | 12.6 | 79.4 |
| 4096 | 8.47 µs | 123.8 GB/s | 2.1 | 483.7 |
| 16384 | 24.06 µs | 174.3 GB/s | 1.5 | 681.0 |

N≥4096 才进入带宽区（123–174 GB/s）；N≤64 全是 launch 下限。
投机解码每步只需 K+1 ≤ 9 个 id，**查表开销 4.4–5.0 µs，可忽略**。

**这恰好说明不能靠"查表便宜"来删掉传输层**：贵的是把表弄到卡上（50 分钟
或每步 H2D），不是查。可行方案只剩三条，都还没验：
- 表留 host，按需把命中行的 256 B 用 pinned 缓冲传到 device（K=9 时 2.3 KB ≈ 0.2 µs）
- 按访问热度把少数 shard 常驻（需要真实 trace，本轮没有）
- 分片轮转 + 计算重叠

---

## 五、QSA indexer：数据被修正，出现分派阈值

删除错误 attn kernel 后重跑，小 B 的数值与上一轮差 4 倍（24 µs → 5.6 µs）。
上一轮那组 24 µs 的平坦曲线是该次运行的产物，本轮复现不出来；
现在 T=1 的曲线随 B 单调上升，符合预期，**以本轮为准**。

| T | B | v1 | v2 | 谁快 |
|---|---|---|---|---|
| 1 | 512 | **5.6 µs** | 8.6 µs | v1 |
| 1 | 1024 | **7.0 µs** | 9.1 µs | v1 |
| 1 | 4096 | 17.1 µs | **14.4 µs** | v2 |
| 1 | 8192 | 29.7 µs | **22.2 µs** | v2 |
| 32 | 8192 | 805.5 µs | **459.3 µs** | v2 |

**B < 2048 用 v1，B ≥ 2048 用 v2**。上一轮把"T=1 全是 launch 下限"当成结论，
掩盖了这个分派点。

T=32/B=8192 v2 = 459.3 µs / 584 GFLOP/s，与上一轮 462.3 / 581 一致。

---

## 六、本轮卡时

| 作业 | 内容 | 卡时 |
|---|---|---|
| 130662380 | 数组 7 任务（verify / router / ngram / 4 项回归） | 约 45 s |
| 累计 | | **≈255 s = 0.0708 DCU·h** |

编译零卡时。队列已清空。

---

## 七、下一轮

1. **MTP verify 改成"输出行分块 × X 常驻 LDS"**，测 TILE ∈ {16,32,64}，目标 K=8 ≥ 3×。
2. GDN decode CTA 扩展（32 → 64 CTA）与 Chunked Prefill。
3. QSA key-parallel（每 lane 一个 key，免跨 lane 归约）。
4. n-gram 的 host 侧按需行传输实现与实测。
5. 注册表接入 vLLM 启动路径 + `note_call` 埋点。
6. gfx936 目标编译覆盖本轮修补的 6 个文件。
