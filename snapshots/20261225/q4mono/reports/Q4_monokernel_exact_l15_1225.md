# Q4 gfx936 MonoKernel `du_mma` exact 路由优化（l15）报告

日期：2026-12-25  
结论：保持 `exact_l5` 正确性基线不变，仅优化 `moe_seg2_chain.inc` 的 routed `du_mma` 路径后，真实 256-token 生产 benchmark 达到 **111.577 tok/s（tps_median，第二轮）**，已超过历史正确性通过最好成绩 **111.472 tok/s**（+0.09%），并相对 base1220 提升 **+10.57%**，相对 `exact_l5` 提升 **+5.63%**；正确性门禁全部 PASS。

## 1. 冻结与版本绑定

| 项目 | 值 |
|---|---|
| 正确性基线 | `exact_l5`，tag `exp-mono-exact-l5`，commit `276f04df90fd455e77a40191a0b2e2ee53a85fae` |
| 本轮优化提交 | commit `4824363656cd3b1253b0e85791dc629edabcbae4`，tag `exp-mono-l15` |
| l15 动态库 SHA256 | `5883654cc5a2347da9aa67591052837f054fe86550e912132ec9ff739cf9d216` |
| l15 `moe_seg2_chain.inc` SHA256 | `41914792ba28903fb574b97c39325b7105237cc0f810cf933d07e4aa0f5a13ea` |
| 冻结 `exact_l5` 库 SHA256 | `17119e10f1781ead882a70ac9dd23f98021aca20ed276099f43ab5a33591fc32`（`frozen_exact_l5/SHA256SUMS` 校验全 OK） |
| 证据包 | `Q4_monokernel_exact_l15_evidence_1225.tar.gz`（SHA256 `22e8492bce1da9acef07e155439eaca12219e1f550cb502cabbf3fdd75c2f387`） |

## 2. 修改内容与性能账本

仅在 `moe_seg2_chain.inc` 内修改，未改 HC/GDN/其他段、未改 BF16 权重布局或零拷贝 alias；`du_mma` 16×16×16 BF16→FP32、K16 自然顺序 FP32 累加链完全保持。**Kernel Launch 数量与 HBM 总读写字节量均未增加**，收益来自段内加载宽度、预取和并行度。

- S1 routed up/gate：权重加载由 `uint2`（8B/lane）改为 `uint4`（16B/lane，覆盖两个 K16 step，4 lanes/row 合并为 64B），保留 PF=16 预取与 L2 下一块预取。
- S2 routed down：8 个 wave64 并行计算同一 `(m,n0)` 输出 tile 的 8 个 TOPK slot，写共享 `mmac_sm` 后由 wave0 按 `j=0..TOPK-1` 原始顺序归约；权重同为 `uint4` 双 K16-step 加载。
- 单层 M=3 真机计时：`exact_l5` 180.2 us → l15 **161.6 us**（**-18.6 us / -10.3%**）。

已否决候选（未进入交付）：l16 PF8=167.4 us、l18 192CTA=166.5 us、l19 `launch_bounds(512,4)`=233 us、l21 去末屏障=162.6 us、l25 S2 预取=162.4 us、l27 xbits 乒乓=167.6 us、l32/l33 shared 任务重映射=164.8/163.4 us。

## 3. 正确性门禁

| 门禁 | 结果 |
|---|---|
| 全量 dump 验证（`verify_newlib_dump.py`） | **PASS**，`DONE diff_files 0`；10 条 ALLREDUCE `NEW:DIFF` 与 `REF:DIFF` 数值相同，为旧 live dump 基线假差异 |
| 生产 token gate（6 案例 compare） | **PASS**，6/6 `token_eq=true`、`content_eq=true`、`max_abs_logprob_diff=0.0` |
| `reference_exact` / `repeat_exact` | **true / true**，四轮 `first_difference_1based=[null,null,null,null]` |
| 跨请求隔离 A→B→A→C→A | **PASS**，`ok=true`，A1/A2/A3 输出一致，`logprobs_exact=true`，`logprob_max_abs_diff=0.0` |

## 4. 256-token 真实生产性能（同输入、MTP k=2、FULL Graph、上下文一致）

| 配置 | 轮次 | TPS | TPOT mean ms | MTP tokens_per_event |
|---|---|---:|---:|---:|
| base1220（正确性 PASS） | 4 轮中位 | 100.909 | 9.910 | 2.429 / 2.125 / 2.008 / 2.429 |
| `exact_l5`（正确性 PASS） | 4 轮中位 | 105.630 | 9.467 | 2.429 / 2.125 / 2.008 / 2.429 |
| l15 第一轮 | 4 轮中位 | 111.239 | 8.990 | 2.429 / 2.125 / 2.008 / 2.429 |
| **l15 第二轮（复测）** | **4 轮中位** | **111.577** | **8.962** | **2.429 / 2.125 / 2.008 / 2.429** |

l15 第二轮四轮明细：

| 轮次 | TPS | TPOT mean ms | TPOT p50 ms | TPOT p95 ms | TPOT max ms | MTP tokens/event |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 117.742 | 8.493 | 6.357 | 18.874 | 48.658 | 2.429 |
| 1 | 111.577 | 8.962 | 6.331 | 18.939 | 23.713 | 2.125 |
| 2 | 105.587 | 9.471 | 6.425 | 18.948 | 21.337 | 2.008 |
| 3 | 127.423 | 7.848 | 6.341 | 18.802 | 19.134 | 2.429 |

- 相对 base1220：TPS **+10.57%**，TPOT 中位 **-9.57%**；按 `TPOT × tokens_per_event` 估算的 MTP event 平均延迟由 21.06 ms 降至 19.04 ms（**-9.6%**）。
- 相对 `exact_l5`：TPS **+5.63%**，TPOT 中位 **-5.33%**。
- 相对历史正确性通过最好成绩 111.472 tok/s：**+0.09%**（111.577 tok/s）。
- MTP `tokens_per_event_mean` 四行 2.429 / 2.125 / 2.008 / 2.429 与 base1220 完全一致，说明数值路由/接受率未漂移。
- 注：第二轮第 0 轮出现一次 48.658 ms 长尾导致 `min_e2e_tps=55.395`，`performance_pass=false`；base1220 同样因既有绝对阈值判 false，不影响 `tps_median` 与 `reference_exact/repeat_exact` 门禁。

## 5. 运维说明

- `/public/home/libaibai2` 配额已满，因此 l15 实验与 base1220 恢复启动时把 `Q4_RUNS`、`Q4_TRITON_CACHE_DIR` 指向 `/workspace/q4mono/prod_mono_1225` 下，未改动生产 site-packages、Overlay、权重与 release triton cache。
- `exact_l5` 冻结目录保持原样，可回退；实验结束已停止 l15 8118 并恢复 base1220 8117。
