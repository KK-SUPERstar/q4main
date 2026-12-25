# Q4 BF16 TP2 全链路 Profiling（l15，2026-12-25）

## 0. 结论（先看这 6 行）

- 采集对象是当前生产实验版本 **l15**（commit `4824363` / tag `exp-mono-l15`，`libq4layersplit_optl15.so` SHA256 `5883654c…d216`），BF16 真实权重、TP2、MTP K=2、`FULL_DECODE_ONLY`、max_len 8192、单请求。
- 干净性能基线仍是 **111.577 tok/s / TPOT 8.962 ms / E[tokens]=2.125**；本轮新采 27 个稳态 FULL Graph decode 步账本，GPU 中位 **19.044 ms/step**（target 15.825 + sample 3.056），tp0 host wall **17.439 ms**（p90 17.860）。
- 200 tok/s 的硬预算：E=2.125 时 step 必须 **≤10.625 ms**，E=2.429 时 **≤12.145 ms**。也就是说 GPU 至少再砍 **~8.4 ms**，同时 host 也必须从 17.44 ms 砍到 **≤10.6–12.1 ms**；**只砍 GPU 最多被 host 卡在 ~122 tok/s**。
- 当前 target 每层 408.2 µs = **MoE 融合核 157.5 µs（38.6%）+ 非 MoE 250.7 µs（61.4%）**，每层 23.2 个 device 事件。l15 只融合了 MoE，非 MoE 侧仍是 889 个 device 事件/40 层的串行碎片（815 kernel + 74 DtoD）。
- **口径更正（重要）**：`hc_moe_kernel` 的 157.5 µs/层并不全是 MoE，它由 `peer（若启用）→ HC MLP 36.5 µs → grid barrier 4.7 µs → moe_seg2_body ≈118 µs` 组成（只读 clock64 探针实测，见 §4 P0-A 表）。MoE 子段内 **S1 routed 41.2 µs（~50.3 MB→1.22 TB/s，已达 lm_head 1.25 TB/s 同级）**、S2 routed 26.7 µs（~0.94 TB/s）、S1 shared 7.0 µs（~0.9 TB/s），核心权重流式已接近硬件上限；真正串行损耗是 **top-k 14.8 µs（12.5%，单行 8 轮 64-lane shuffle 依赖链）**、**S1 后 barrier/尾差 13.1 µs**、Phase A+barrier 6.2 µs。旧报告把整核 157.5 µs 全算 MoE 得到的 0.48 TB/s / 3.85 ms 机会作废；修正后 MoE 子段现实回收约 **1.0–1.5 ms/40 层**，加 shared/router 权重复用及流式下限理论最多 **~1.8–2.0 ms**，不是 3.85 ms 的单点机会。
- 第二个必须同步解决的结构瓶颈是 **host 第二道墙**：图前纯 CPU ~6.6 ms（attn_metadata 3.21 + prepare_inputs 1.72 + …），sample_host 6.08 ms；GPU 任何超过 1.6 ms 的收益都会先撞到 host。

---

## 1. 采集口径与可复现性

| 项 | 值 |
|---|---|
| 服务 | l15 overlay `Q4_MONO_MODE=hybrid Q4_MONO_SEGMENTS=moe Q4_MONO_HYBRID_MAX_M=4`，端口 8118，`runs_l15/single100.CZVbjRaA` |
| 干净基线 | `bench_exp_l15_r2.json`：`tps_median=111.577`，`tpot_mean_median=8.962`，`reference_exact=true`，`repeat_exact=true`，4 行 `tokens_per_event_mean=2.429/2.125/2.008/2.429` |
| 稳态账本 | 热开 `$RUN/ledger/RECORD`，`bench_tpot_dist.py --n 128` 采 255 条 step 记录；本报告取 seq 220–246 共 27 条 `full_cg=True, m=3` 稳态步（tp0/tp1 各一份） |
| 单步 trace | 同开 `RECORD+PROF`（只开 PROF 不会触发，profiler 入口受 recording() 门控），`--n 32` 触发第 248 步 M=3；生成 `mtp_step_trace_tp0_pid374960.json` / `tp1_pid374961.json`；导出后本次服务 health 仍 200，随后已停 l15 |
| Trace 扰动校验 | trace target busy 16.327 ms vs ledger target_gpu 15.825 ms（+3.2%）；whole busy 19.65 vs ledger 19.04（+3.2%）。**绝对性能只认干净 bench + ledger；结构归因用 trace** |
| 证据目录 | 本地 `profiling_l15_1225/`，分析脚本 `analyze_l15_prof.py`，结构化结果 `l15_profiling_summary.json` |
| DRAM/PMC | 本容器无 `rocprof`（只有 `hipprof`，且已知绝对时延失真、需重启包进程），**硬件 DRAM counter 未采**；文中 MoE/head 带宽为配置权重字节/实测时间推导，已明确标注为估算而非 PMC |

---

## 2. 全链路 GPU 账本（l15，稳态中位，ms）

来源：`step_tp0_pid374960.jsonl` seq220–246；tp1 GPU 与 tp0 一致（19.046 vs 19.044）。

| 层级 | 项 | ms | 占 step |
|---|---|---:|---:|
| **步 GPU** | `step_gpu_ms` | **19.044** | 100% |
| ├ execute | `exec_gpu_ms` | 15.985 | 84.0% |
| │ └ target 40 层 | `target_gpu_ms` | **15.825** | 83.1% |
| │ └ 图前/图后小核 | exec − target | 0.160 | 0.8% |
| ├ sample | `sample_gpu_ms` | **3.056** | 16.0% |
| │ ├ verify/head/AllGather/reject | sample − propose − commit | 0.586 | 3.1% |
| │ ├ propose（MTP 2 次 draft） | `propose_gpu_ms` | 2.448 | 12.9% |
| │ │ ├ draft0 | `draft0_gpu_ms` | 1.251 | 6.6% |
| │ │ └ draft_next | `draft_next_gpu_ms` | 1.155 | 6.1% |
| │ └ commit | `commit_gpu_ms` | 0.022 | 0.1% |
| └ event 闭环差 | step − exec − sample | 0.003 | 0.0% |

**逐步 event 区间 = TPOT × E[tokens] = 8.962 ms × 2.125 = 19.04 ms，与账本闭合。**

### 2.1 target 40 层细分（trace tp0；busy 16.327 ms，929 kernel+74 memcpy）

| 类别 | calls | ms | 占 target | 关键观察 |
|---|---:|---:|---:|---|
| **HC_MLP+MoE_fused** (`hc_moe_kernel`) | 40 | **6.300** | **38.6%** | 每层均值 157.5 µs；含 HC MLP+barrier+MoE 整段（按旧 clock64 比例估算 MoE 子段 ~111 µs、HC MLP+barrier ~47 µs，待精测） |
| **Dense_GEMV** (`q4gemvsk::*`) | 203 | **3.798** | **23.3%** | `mk<4>` 2.886（122 次，23.7 µs）+ `fused_cg<4>` 0.913（81 次，11.3 µs）+ 少量 `mk<1>` 等 |
| **RCCL** (`ncclDevKernel_Generic_4`) | 81 | **1.917** | **11.7%** | 每层 2 次 allreduce，均值 23.67 µs，单流串行 0 重叠 |
| **QSA_core** | 60 | 0.956 | 5.9% | sparse 0.440/10（44.0 µs）+ select 0.207/10 + prepare/merge/mqa/expand/fill 小核 |
| **GDN_core** | 120 | 1.015 | 6.2% | delta 0.511/30（17.0 µs）+ conv 0.179/30 + gated_norm 0.163/30 + cat 0.162/30 |
| **HC** | 122 | 0.657 | 4.0% | `_hc_silu` 0.223/41 + `_hc_gate_mix` 0.216/41 + `_hc_combine_norm` 0.212/39 + combine；均 ~5.4 µs 地板 |
| **Other_MiscPyTorch** | 229 | 1.283 | 7.9% | 其中 `elementwise_kernel_manual_unroll` 190 次 1.062 ms（~5.6 µs/次），其余 ~39 个 tiny 核 |
| **DtoD memcpy** | 74 | 0.400 | 2.4% | 均值 5.41 µs/次，全串行 |
| **合计** | **929 events** | **16.327** | 100% | 每层 23.23 个 device 事件，平均 408.2 µs/层 |

### 2.2 内核粒度分布（target）

| 时长区间 | calls | 合计 ms | 占 target busy |
|---|---:|---:|---:|
| ≤6 µs | **492** | **2.679** | 16.4% |
| 6–12 µs | 103 | 0.798 | 4.9% |
| 12–30 µs | 253 | 4.926 | 30.2% |
| 30–100 µs | 41 | 1.625 | 10.0% |
| >100 µs（仅 hc_moe 40 个） | 40 | 6.300 | 38.6% |

- target 内 kernel 间空隙合计只有 **0.0008 ms**：FULL Graph 已经把发射间隙压干净，问题不是“图内发射空泡”，而是 **595/929（64%）个 ≤12 µs 的碎片核共 3.48 ms**，每个都付 ~5.4 µs 地板与串行尾延迟。
- 整步 1137 个 device 事件（kernel+memcpy）/步；整步 busy 19.65 ms（含 trace +3.2% 扰动）：MoE 6.524、Dense GEMV 4.847、RCCL 2.132、Other 1.923、QSA 1.166、GDN 1.015、HC 0.711、DtoD 0.486、target head 0.408、draft argmax 0.344、HtoD/DtoH 0.097。

### 2.3 sample / MTP 段（trace tp0）

| 段 | events | busy ms | span ms | 说明 |
|---|---:|---:|---:|---|
| head + verify | 20 | 0.561 | 0.623 | target lm_head 408.0 µs（1 核）；AllGather 45.3 µs；拒绝/接受/状态回写 11 小核 |
| draft0 | 78 | 1.325 | 1.593 | body 含 1 个 `hc_moe` 112.2 µs + QSA/HC/GEMM；head `mk<1>` 404.6 µs + `max_kernel` 166.7 µs + post |
| draft1 | 72 | 1.233 | 1.264 | body 同构；head `mk<1>` 404.5 µs + `max_kernel` 166.2 µs + post |
| **sample 合计** | 170 | ~3.12 | 3.48（trace span，含小间隙） | ledger clean `sample_gpu=3.056 ms`；propose 2.448 + verify/commit/head 0.608 |

**MTP 结构事实**：每次 event 要读 3 次 lm_head 权重（target 1 次 0.408 ms + draft 2 次 0.405 ms = **1.22 ms 纯权重流式**），再加两次 draft argmax 0.344 ms。draft0/draft1 每步只有 1 层却各拆成 72–78 个 kernel；两次 draft 总计 2.448 ms。

---

## 3. Host 第二道墙（tp0，稳态中位）

来源：`step_tp0` exec_host_intervals / sample_host；tp1 host 明显更快（exec_host 9.79 vs 11.11，sample_host 5.53 vs 6.08），tp0 是 host 关键 rank。

| 项 | ms | 备注 |
|---|---:|---|
| **host wall（exec_begin→sample_end）** | **17.439**（p90 17.860） | 只比 GPU 19.044 少 1.605 ms |
| exec_host | 11.106 | 与 GPU target 重叠 |
| ├ 图前纯 CPU（请求/输入/metadata/embeds） | **~6.6** | prepare_inputs 1.720 + prepare_attn 0.493 + preprocess_state 0.239 + slot_mappings 0.102 + attn_metadata 3.207 + input_embeds 0.523 + model_inputs 0.213 + 小项 ~0.10 |
| ├ target 调用（含等待/同步） | 4.330 | `run_fullgraph` 含 `sync_prev_onload` 依赖等待，不是纯 CPU 计算 |
| └ 其他尾部 | ~0.17 | kv_finish 等 |
| sample_host | **6.083** | 与 GPU sample/draft 重叠但仍接近串行墙 |
| ├ verify_host | 2.593 | 对应 GPU verify 0.537 |
| ├ propose_host | 1.877 | 对应 GPU propose 2.448（draft0+next） |
| ├ head_host | 0.498 | 对应 GPU head 0.485（基本是阻塞等待） |
| ├ commit_host | 0.368 | |
| └ 未细分 | 0.744 | 上轮报告中 ≥1.67 ms 黑洞已部分收敛，仍有 0.74 ms |
| **builder 细分（tp0）** | | g0s/g0b GDN 0.38×2、g1B/g2B 0.17×2、g3s/g3b PLE 0.36×2、g4s/g4b QSA 0.47×2、g5s/g5b QSA 0.47×2（约 10 次 builder 串行） |

**含义**：即便 GPU target 被重构到 10 ms，只要 host 的图前准备 + sample CPU 路径仍是 17.44 ms，端到端也只能到 **~122 tok/s**（2.125/17.44 ms）。200 tok/s 必须把 host wall 同步压到 ≤12.1 ms（若 E 仍 2.125 则 ≤10.6 ms）。

---

## 4. 结构性增长点（按“真实耗时 × 可回收上限”排序）

### P0-A｜HC_MLP+MoE 整核内部相位拆分与结构优化（整核 6.30 ms；MoE 子段 ~4.6 ms；可回收 ~1.8–2.0 ms）

> **口径更正（2026-12-25 二次实测）**：`hc_moe_kernel` 是“peer_allreduce（若启用）→ HC MLP → grid barrier → MoE/Shared”整段核，不是纯 MoE。随后用只读 clock64 探针构建（`opt_phase_build`，不改生产代码）实测单层 M=3 各相位 cycles；按同核 clean 162.3 µs 校准（约 1327 cycles/µs）折算如下。旧报告把整核 157.5 µs 全算到 MoE 权重上得到的 0.48 TB/s / 3.85 ms 机会作废，以本表为准。

| 相位（单层 M=3，cta0 tid0 时间线） | cycles | 折算 µs | 占 moe_subsegment |
|---|---:|---:|---:|
| HC MLP（`hc_seg_body`） | 48,500 | 36.5 | —（不在 moe body 内） |
| HC MLP→MoE barrier | 6,256 | 4.7 | — |
| peer 段（隔离测试 disabled，仅开销） | 3,852 | 2.9 | — |
| **MoE body 合计** | **156,792** | **118.2** | **100%** |
| ├ S0 router logits | 5,450 | 4.1 | 3.5% |
| ├ 第一个 grid barrier | 3,510 | 2.6 | 2.2% |
| ├ **S0b top-k + 第二个 barrier** | **19,600** | **14.8** | **12.5%** |
| ├ **S1 routed up/gate（768 wave64 tiles，~50.3 MB 权重）** | **54,700** | **41.2** | **34.9%** |
| ├ S1 shared up/gate（6.3 MB 实读） | 9,300 | 7.0 | 5.9% |
| ├ **S1 后 barrier 等待（含 CTA 内 wave 尾差）** | **17,400** | **13.1** | **11.1%** |
| ├ S1b SwiGLU + mailbox | 2,920 | 2.2 | 1.9% |
| ├ S2 Phase A shared down | 4,700 | 3.5 | 3.0% |
| ├ S2 Phase A 后 barrier | 3,560 | 2.7 | 2.3% |
| └ S2 Phase B routed down（384 tasks，~25.2 MB） | 35,500 | 26.7 | 22.6% |

**关键判断（与旧版不同）**：
- S1 routed 读 ~50.3 MB / 41.2 µs ≈ **1.22 TB/s/rank**，已与 lm_head 的 1.246 TB/s 同级；S2 routed ~25.2 MB / 26.7 µs ≈ 0.94 TB/s；shared ~0.9 TB/s。**核心权重流式本身已接近硬件流式上限**，旧“MoE 权重只有 0.48 TB/s、靠改流式回收 3.85 ms”的判断不成立。
- 真正的结构损耗是**串行相位、grid barrier 等待和 top-k 串行**：top-k 14.8 µs（12.5%）只在 CTA0 前 M 个 wave64 执行；S1 后 barrier 等待 13.1 µs（11.1%）；Phase A+barrier 6.2 µs；S0/S1 等 barrier 合计 >22 µs/层。即使把权重复用（shared/router 重读 ~8.6 MB）全去掉，按 1.25 TB/s 也只省 ~6.9 µs/层。
- 修正后可回收区间：把 MoE 子段从 ~118 µs 压到 ~95–100 µs（去掉 top-k 串行~10 µs、S1 barrier 尾差~8–10 µs、Phase A/其他串行~4–5 µs），40 层回收 **~0.7–0.9 ms**；若再把 shared/router 权重复用~8.6 MB 并逼近 head 带宽，乐观到 ~85 µs/层，回收 **~1.3–1.5 ms**；按理论流式下限 ~64 µs/层，绝对上限 **~1.8–2.0 ms**。200 tok/s 必须 GPU 多段 + host 多线叠加，单靠 MoE 不够。

**已做的单层 A/B（同一真实权重、同输入、同 seed；每项先过 out/ro/inj/eid/wt 位级一致）**：

| 候选（均保持数值 exact，`out/eid/wt` 位级与 l15 全一致） | kernel_us_M3 | 相对 l15 | 结论 |
|---|---:|---:|---|
| l15 基线（同日两跑） | 161.4 / 162.6 | — | 基准 |
| S2 Phase A 融合进 Phase B（删一次 barrier） | 160.8 / 161.2 | −0.6~−1.8 µs | 净收益很小；shared down 移入 Phase B 串行段抵消了删 barrier 的 6.2 µs |
| top-k 分散到 CTA0..M-1（每 token 一个 wave64） | 161.7 | 0~+0.3 µs | 无收益：瓶颈是单行 top-k 自身 13 µs，不是 3 行并行度 |
| shared up/gate 映射到 routed 空闲 wave64 | 165.3 | +3.9 µs | 更慢：s1s 从 9.2k→0.13k cycles，但 s1bar 20.6k→27.7k，共享任务与 routed 争用 CTA/CU 资源，S1 总关键路径不变 |
| top-k 模板展开 `router_topk_wave64<8>` | 163.0 | +1.0 µs | 无收益 |
| top-k 选择改为共享内存 rank-count（无 shfl 迭代） | 237.7 | +75 µs | 位级 exact 但严重变慢（256×4 串行 compare/load 在单 CTA 波前上代价高） |

**进一步定位 top-k 13 µs 的根因**：只读 probe 把 top-k 拆成 softmax/selection 两段，selection（8 轮迭代 argmax，每轮 5–6 级 64-lane shuffle×2 字段）约 11k cycles；改成 32-lane warp×8 专家仍 11k cycles，说明是**依赖 shuffle 链的延迟**而非宽度或数组 spill。下步若继续优化 top-k，要用**无长依赖链的排序/选择网络或切到 32 线程并行归约 + 更少轮次**，而不是简单换 lane 布局。整核其它相位（S1 41 µs、S2 27 µs、S1bar 13 µs）已经接近权重流式极限，单层 port 核想拿 10+ µs 必须来自 top-k/barrier/相位重叠的结构改变。

### P0-B｜非 MoE 全层跨段融合：929 个 kernel/40 层 → 每层 1 个持久化块（可回收 1.5–2.5 ms）

- l15 只融合了 MoE segment；target 非 MoE 仍有 **889 个 device 事件/40 层（815 个其他 kernel + 74 次 DtoD memcpy，22.2 个/层）**，busy 10.027 ms，其中：
  - 595 个 ≤12 µs 小核共 3.48 ms（64% 的 kernel 数）；492 个 ≤6 µs 占 2.68 ms；
  - DtoD 74 次 0.40 ms；HC 6 个小核/层 0.66 ms；GDN/QSA 小核 + other elementwise 1.06+...
- 方向：沿用已通过验证的 GDN/QSA/HC/MoE 计算段，按层组织为 **GDN→HC→MoE** 与 **QSA→HC→MoE** 两类持久化/融合块，把中间量（xn/lora/qkvz/conv_out/norm_out/H/gu）留在片上或减少全局往返，目标每层 23.2→≤4 个 device 事件、单步 device 事件 1137→≤300。
- 保守估算：小核固定地板/尾延迟减少 1.5–2.5 ms + DtoD 0.3–0.4 ms；与 MoE 流式重构叠加后 target 可进入 10–11 ms 区间。必须保留 GDN 状态/QSA/PLE/MTP verify-commit 的生产链路与正确性门禁。

### P0-C｜Host 并行化/提前一截：200 tok/s 的必要条件（需回收 ~6.8 ms）

- 现状 host wall 17.44 ms：图前纯 CPU 6.6 ms 在每次 target 图前串行执行；sample CPU 6.08 ms 与 draft GPU 只部分重叠（实际仍形成 17.44 的墙）。
- 方向（与 GPU 改造并行推进，不要等 GPU 完成再动）：
  1. **下一步 metadata/prepare 提前一截**：在 GPU 执行当前 target/draft 图期间构建下一步的 attn_metadata（g0–g5 约 3.2 ms）、prepare_inputs（1.72 ms）、slot mappings，双缓冲后把 6.6 ms 图前 CPU 藏进 GPU 窗口；
  2. **sample CPU 瘦身/异步化**：verify_host 2.59 ms（CPU 侧拒绝/回写与 DtoH 同步）、propose_host 1.88 ms、未细分 0.74 ms；目标是只在 GPU draft/verify 窗口内保留必要依赖，砍掉冗余 Python/小算子编排；
  3. tp0/tp1 图前偏斜 1.92 ms（tp0 11.11 vs tp1 9.79 host，metadata 3.21 vs 2.35）虽不直接缩短 tp0 关键流，但消除偏斜可降低 tp1 在首 NCCL 的 1.37 ms 等待与多请求吞吐损失。
- 量化目标：host wall ≤12.1 ms（E=2.429 口径）或 ≤10.6 ms（E=2.125 口径）；每轮同时记录 GPU 23.2→? 与 host 17.4→? 两条曲线，避免“GPU 白省”。

### P1-D｜MTP 尾段融合与接受率（sample 3.06 ms，可回收 1.0–1.7 ms；E 提升等价再放宽 2.6 ms 预算）

- draft0/draft1 各只有 1 个 MTP layer，却分别 78/72 个 kernel，合计 busy 2.56 ms；draft 两次 argmax 0.344 ms 与 heads 0.809 ms 串行。
- 结构动作：把 MTP draft 层做成整层融合核（对齐已完成的 QSA/HC/MoE 逻辑），把 argmax 并入 head epilogue，预期 body 从 1.2–1.3 ms 降到 0.6–0.8 ms，总计回收 1.0–1.7 ms。
- 接受率：当前四行 `E[tokens]=2.429/2.125/2.008/2.429`（均值约 2.25，r2 median 2.125）；同一 E=2.125 下 200 tok/s 要 10.63 ms，而 E=2.429 下预算为 12.15 ms（**等效 +1.52 ms 预算，约 2.6 ms 吞吐折算**；相对 2.125 预算 10.63→12.15 多 1.52 ms）。提升接受率/减少拒绝重采样是可叠加的结构方向，但必须保持 greedy/采样验证语义不变。

### P1-E｜RCCL 1.92 ms 串行暴露（先做小规模 overlap 试点，潜在 0.8–1.5 ms）

- 81 次 `ncclDevKernel_Generic_4`：23.67 µs/次 ×81 = 1.917 ms，占 target 11.7%；每层 2 次 allreduce 存在真实数据依赖，不能直接合并成一次。
- 只能从“不暴露在关键路径”下手：双流/分块重叠、在 allreduce 等待窗口插入下一层可提前的局部投影（若依赖允许）、或重排 HC/MoE 内部顺序让独立计算与通信并行。历史上通信重叠实验收益不稳定，建议先用单层/单请求 A/B 小试，确认 ≥0.5 ms 真实收益再扩全链；**不要此刻大改**。

### 不可作为主线的项（数据支持）

- `du_mma` 局部微调：l15 已把整核 180.2→161.6 µs；纠正口径后 MoE 子段约 0.79 TB/s/rank（head 1.25 TB/s 的 64%），剩余差距要靠 shared/routed 融合、相位重叠与权重复用，不在 fragment/FMA 顺序上抠零点几微秒。
- lm_head 权重流式：target head 0.408 ms 已达 ~1.25 TB/s/rank，属硬件带宽上限；只能避免额外读（如 MTP 结构/head 次数），不能靠重排大幅降低。
- 逐 token 追求“理论上更完美”的跨层调度而不先把 host/launch 结构改掉：会被 17.44 ms host 墙吃掉收益。

---

## 5. 200 tok/s 路径预算（基于本轮实测）

| 情景 | E[tokens] | 预算 step | 现 GPU 19.04 缺口 | 现 host 17.44 缺口 | 可组合回收（保守-积极） |
|---|---:|---:|---:|---:|---|
| 当前吞吐 111.577 | 2.125 | 19.04 ms（实测） | 0 | 0 | — |
| 200 tok/s，E=2.125 | 2.125 | **10.625 ms** | **−8.42 ms** | **−6.81 ms** | MoE 1.6–1.9 + 全层融合 1.5–2.5 + MTP 1.0–1.7 + RCCL 0.8–1.5 = 4.9–7.6 ms（保守–积极）；E=2.125 下偏紧，需接近积极端并把 host 压到 ≤10.6 |
| 200 tok/s，E=2.429 | 2.429 | **12.145 ms** | **−6.90 ms** | **−5.29 ms** | 同上；接受率改善本身多 1.52 ms 预算，GPU 到 ~11.4–14.1 ms 时需靠 E 提升/全融合到位才能达 200 |
| 理论上限（E=3.0 全接受） | 3.0 | 15.0 ms | −4.04 ms | −2.44 ms | 即使 E=3 也仍需结构优化，不能靠 MTP 单独达标 |

---

## 6. 下一阶段执行顺序（建议直接照此开工）

1. **冻结本轮 profiling 证据**：`profiling_l15_1225/`（两份 trace、两份 step jsonl、干净 benchmark JSON、ledger JSON、分析脚本/摘要 JSON、本报告、tar.gz）。
2. **P0-A 单层 phase split + S2 shared/routed 融合（最先做）**：先建 clock64 只读 profiling 构建量出 HC MLP/barrier/router/S1/S2 各相位；同时实现 S2 Phase A shared down 融合进 routed down 的空闲 8 个 wave64（删除一次 grid barrier），保持 `dot_splitk_cg_row<1,256>` 与 `j=0..7` combine 原算术顺序。单层真实权重 M=3 先要求 exact_frac=1.0 再比耗时；以整核 157.5→约135–140 µs 为第一阶段门，后续再评估 shared/router 跨 M 复用。
3. **P0-C host 提前一截（与 P0-A 并行）**：先把下一步 attn_metadata/prepare_inputs 双缓冲藏进 GPU 窗口，目标 host wall 17.44→≤12.5；否则 GPU 降到 ~16 ms 后总吞吐被 host 锁死。
4. **P0-B 非 MoE 全层融合**：先接入已验证的 GDN/QSA/HC 段，再替换 l15 仅 MoE 的 overlay；目标 23.2→≤4 device 事件/层、device 事件 1137→≤300、DtoD ≤0.1 ms/步。
5. **P1-D MTP tail**：draft 全层融合 + argmax 并进 head epilogue；逐 token 门禁 + E[tokens] 四轮复测。
6. **P1-E RCCL overlap 小试**：只有上述落地后仍有 >1 ms 缺口再做，且先做单层 A/B，不达标即回退。
7. **每一融合段完成后立刻真实生产 A/B**：同输入/同 MTP K=2/同 FULL Graph/同上下文，记录 TPS、TPOT、event latency、E[tokens]/接受率，并更新跨段账本：显存读写量、Kernel Launch、同步次数、真实耗时、正确性（reference_exact/repeat_exact/跨请求隔离/token gate）。

> 注：本轮未继续任何 du_mma 局部微调，未改生产代码/库；base1220 8117 已恢复为稳定服务（见最终健康检查）；l15 8118 已停。
