# 第七轮：收口轮（gfx936 上机前最后一代 gfx906）

平台 gfx906 / DTK 26.10 / warp64 / 64 CU / 15.98 GiB。全部数字为实测。

## 1. 本轮新增收益

| 模块 | 前 | 后 | 倍数 | 关键改动 |
|---|---|---|---|---|
| GDN decode | 53.8 µs (v2) | **29.9 µs (v3)** | **1.80×** | 列块拆到多 CTA，grid 32→128，把闲置的一半 CU 用上 |
| MTP verify K=4 | 5.393 ms | **1.689 ms** | **3.19×** | 权重常驻 VGPR，X 按 K 行拼接，Q4 分批 |
| MTP verify K=8 | 10.941 ms | **3.534 ms** | **3.10×** | 同上，分两批 4+4 |
| GDN conv1d | 254.2 µs (T=1024) | 254.2 µs | 1.00× | 三个候选全部不如 v1，**保持 v1** |

GDN decode v3 的带宽 142.10 GB/s，是 v2 的 1.80 倍，maxAbsErr 8.94e-08。
根因不是算法，是并行度：v2 只发 32 个 CTA，64 个 CU 一半空转。

## 2. MTP verify 四结构对照（同权重、同输入、同 fp64 参考）

| 实现 | K | 时间 | GB/s | 对 per-token | regs | scratch |
|---|---|---|---|---|---|---|
| per_token | 1 | 1.379 | 737.8 | — | — | 0 |
| per_token | 4 | 5.393 | 754.4 | 1× | — | 0 |
| per_token | 8 | 10.941 | 743.7 | 1× | — | 0 |
| regx T32 Q2 | 2 | 1.555 | 1308 | 2.70× | 73 | 0 |
| regx T64 Q4 | 4 | **1.689** | 2408 | **3.19×** | 103 | 0 |
| regx T32 Q4 | 8 | **3.534** | 2302 | **3.10×** | 108 | 0 |
| regx T32 Q8 | 8 | 4.887 | 1665 | 2.24× | 181 | 0 |
| tile(LDS) T32 | 8 | 6.459 | 1260 | 1.69× | 169 | 0 |
| wave16 T64 | 4 | 5.203 | 782 | 1.04× | 256 | 84 |
| wave16 T64 | 8 | **24.275** | 335 | **0.45×** | 256 | **1172** |

三条结论：

1. 上一轮"模板化后慢 5 倍"是行并行结构让 248320 个 CTA 各重读 K 行 X，
   K=8 时重复读 7.9 GB。改成按 K 行拼接、权重留 VGPR 后，冗余消失。
2. `hipFuncGetAttributes` 实测 scratch 除 wave16 外全为 0，模板化确实消除了溢出。
3. wave16 每 wave 4 行、16 lane 一行，scratch 涨到 1172 B，K=8 慢到 24.3 ms。
   这是"不能只看源码推断寄存器"的实证：源码上看不出任何问题。

K=8 的正解是分两批各 4（3.534 ms），不是把 Q 提到 8（181 regs，occupancy 减半，4.887 ms）。

## 3. 官方基线：不可用

`hipblasGemmEx` 与 `hipblasHgemm` 在所有 K 上返回 `status=3 INVALID_VALUE`。
之前报的"5 µs 且结果正确"是 dO 保留了旧数据的假象。**本版本 + gfx906 上官方 GEMM 基线不存在**，
记为 UNMEASURABLE，MTP 对照只保留 per_token / tile / regx 三种自研结构。

## 4. MTP 状态槽（六场景）

环形 9 槽，`slot=(cur+t)%9`，回滚 = 槽索引复用，零拷贝零 kernel。

| 场景 | 漂移 |
|---|---|
| 全拒 | 0.0 |
| 部分 2/4 | 1.19e-07 |
| 全接受 4/4 | 4.77e-07 |
| 部分 3/8 | 2.38e-07 |
| 全接受 8/8 | 7.15e-07 |
| 连续 8 轮混合 | 2.38e-06 |

槽寻址成本：K=1 −3%、K=2 +9%、K=4 +15%、K=8 +24%（工作集离开 L2）。
显存：2.00 MiB/槽/层 × 9 × 30 = **540 MiB 常驻，增量 480 MiB，占 15.98 GiB 的 3.3%**。

## 5. N-gram：修正上一轮的计算错误

38.15 GiB @ 12.97 GB/s = **3.16 秒**。上一轮写的"约 50 分钟"把 GB/s 当 MB/s 用了，错 950 倍。

host 侧随机查表实测：N=1 50.3 ns、N=9 8.9 ns/行、N=64 5.2 ns/行、N=512..16384 稳定 4.6–5.1 ns/行。
投机解码每步只需 K+1 ≤ 9 个 id，host 查表可忽略；贵的是把表弄到卡上，且 38.15 GiB 装不进 15.98 GiB。
**不能因为"查表便宜"删掉缓存与预取方案**——那解决的是另一个问题。

## 6. 生产接线

三个 `.so`，双架构（gfx906 + gfx936）编译，同一进程内 dlopen 三者并逐个调用，实测：

```
{"dlopen":{"gemv":1,"gdn":1,"moe":1}}          // 三个库全部加载成功
{"dlsym":{"gemv":1,"gdn":1,"conv":1,"moe":1}}  // 四个符号全部解析
{"op":"gemv","N":248320,"K":2048,"rc":0,"impl":0,"ms":1.3326,"gbps":763.3,"maxAbsErr":7.041e-07}
{"op":"gdn_decode","block":128,"rc":0,"ms":0.0293,"gbps":145.07,"maxAbsErr":1.863e-08}
{"op":"gdn_decode","block":256,"rc":0,"ms":0.0534,"gbps":79.53,"maxAbsErr":1.490e-08}
{"op":"moe_fused","E":4,"N":1024,"K":2048,"M":1,"rc":0,"ms":0.0282,"gbps":595.0,"maxAbsErr":2.565e-06}
{"done":true}
```

三点值得看：

1. **`impl` 字段证明 dispatch 真的在选路**，不是硬编码。K=2047 被 pick 拒绝返回 -1，不硬跑。
2. **两个 GDN 数值一致**：块 128（v3 split=4）29.3 µs / 145.07 GB/s，块 256（v2）53.4 µs / 79.53 µs。
   与直接编译版本（29.9 / 53.8 µs）对得上，说明 `.so` 封装没有引入漂移，1.80× 的结论在库形态下成立。
3. **moe_fused 595 GB/s**：这是 E=4 的小规模冒烟，真实 256 专家时是 51.1 µs / 656 GB/s。

`.hip` 用 `#ifndef Q4_LIB_MODE` 包住 main，`.so` 侧 `#define Q4_LIB_MODE 1` 后 include 同一份源码，不复制不漂移。
调用链：registry 门控 → dispatch 选路 → launch → rc==0 才 `note_call`。

## 7. 注册表状态

18 项。gfx906 启用 11 项，**gfx936 启用 0 项**——理由是 bench 数据来自 gfx906，无该架构验收记录。
`Q4_OPT_FORCE_OFF` 永远优先且不被后续验收覆盖；`Q4_OPT_FORCE_ON` 拒绝 REJECTED/EXPERIMENTAL 并点名。
`assert_effective()` 只认 `enabled 且 calls>0`。

**诚实说明**：目前只有 gemv / gdn_decode / moe 三条链有计数落点，其余 8 项仍是
"enabled but never called"。不得当作已接入。

## 8. 本轮未做（明确记录）

- QSA Key-parallel / 分块归约 / 矩阵指令路线：未开始，只修正了 indexer 的 B 阈值分派。
- GDN Chunked Prefill、in_proj_qkv channel-major 布局：未开始。
  后者是 conv1d 卡在 66 GB/s 的真正原因（布局上限），属上游 GEMM 决策。
- MTP draft head、真实接受率、端到端：留 gfx936。
- N-gram NUMA 绑核分支：程序接受参数但未实际绑核。
- Router half2 已在 near-equal logits 下选错 7/8，保留为 REJECTED 证据，不再优化。

## 9. 卡时

本轮 login 节点编译零卡时；DCU 作业 5 个，累计约 300 s ≈ 0.083 DCU·h。
清理 6 个 97 MB core dump（582 MB）。
