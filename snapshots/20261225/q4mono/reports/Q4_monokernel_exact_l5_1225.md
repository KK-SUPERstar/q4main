# Q4 MonoKernel exact_l5：数值语义修复与真实生产验收报告（2026-12-25）

## 一、结论

**正确性已恢复，且真实生产端到端吞吐高于 base1220。**

- MonoKernel 第二核（HC MLP → MoE/Shared 半段）现以 **exact_l5 / moex14** 接入 `exp_mono_prod` 生产 overlay（`Q4_MONO_MODE=hybrid Q4_MONO_SEGMENTS=moe`，FULL_DECODE_ONLY，真实 BF16 权重，TP=2，MTP num_speculative_tokens=2）。
- 全量 **328 dump 本地中间量 / 层输出 EXACT**（`DONE diff_files 0`）；生产 6/6 token gate 与 base1220 逐 token、逐 logprob 一致（`max_abs_logprob_diff=0.0`）；跨请求状态隔离 PASS。
- 256-token 生产 benchmark：`reference_exact=true`、`repeat_exact=true`，`tps_median=105.63`（base1220 100.909，**+4.68%**），`tpot_mean_median=9.467 ms`（base 9.91 ms，**-4.47%**）；四行 MTP `tokens_per_event` 与 base1220 完全一致（2.429 / 2.125 / 2.008 / 2.429），未再出现数值漂移导致的接受率变化。
- 相对旧 `exact_l4`（moex7，38.237 tok/s）**提升 2.76 倍**；相对旧 fast 实验库 117.476 tok/s 仍低约 10.1%，差距已定位为 exact `du_mma` 权重加载/置换路径的约 40.7 us/层（M=3）单层开销。
- 严格 `performance_pass` 标志仍为 **false**（`e2e < n*0.010` 且含首请求 TTFT 的窗口阈值；base1220 四行同样全为 false），属于端到端时延阈值而非正确性失败，未隐藏。

## 二、冻结信息

| 项目 | 值 |
|---|---|
| 本地 Git commit | `276f04df90fd455e77a40191a0b2e2ee53a85fae`（`hc_seg.inc`、`moe_seg2_chain.inc`） |
| 冻结目录（远程） | `/workspace/q4mono/prod_mono_1225/frozen_exact_l5/` |
| 动态库 | `libq4layersplit_moex14.so` |
| 动态库 SHA256 | `17119e10f1781ead882a70ac9dd23f98021aca20ed276099f43ab5a33591fc32` |
| `moe_seg2_chain.inc` SHA256 | `4b3590c971917b24ab4ff8d560ed65e6c011bedf44a8321a8f469c6b8d98e5e8` |
| `hc_seg.inc` SHA256 | `7f852748dcd18c9649d17fd56e2030ae83e8a1bc5fb69ac68a8ff3ea59dd0d6e` |
| `mono_layer_split.hip` SHA256 | `459544036901f4da7ee8550d42bab07b8086725ce4d3373ccf482d793c39b700` |
| `mono_runtime.cuh` SHA256 | `1d6425eb47de86ffdde3b836731d1c32811d06d620a1c557b512ca3fb679d6ff` |
| `gdn_seg1_m_chain.inc` SHA256 | `af018d5db6632c6b6c94cdd5e108bd042c51995db9597573140bdf863f4c5024` |
| 证据包 | `Q4_monokernel_exact_l5_evidence_1225.tar.gz`，SHA256 `67f7e1c87803b0cab21b7b278f0ebaae32680c8d9df341fb15c5f22ca48580c9` |

核心修复保持不变：`hc_seg.inc` 的 HC S2 用 `__fmul_rn` + 内联 asm 屏障 + `__fadd_rn` 阻断 dcc 隐式 FMA；`moe_seg2_chain.inc` 的 routed up/gate/down 使用与 FlagGems `tl.dot` 等价语义的 `du_mma`（16×16×16 BF16→FP32，K16 顺序链式 FP32 累加），通过合并 `uint2` 加载 + `__shfl(..., src_lane, 64)` lane 置换直接构造 fragment，不改变任何算术顺序。

## 三、正确性门禁（原始证据在证据包内）

| 门禁 | 结果 | 原始证据 |
|---|---|---|
| 全量单层/多层中间量 dump（r0/r1 × L0..L40 × c0..c3，328 文件） | **PASS**：本地字段 `: EXACT`，`DONE diff_files 0` | `frozen_exact_l5/verify_newlib_l5_all.log`、`verify_moex14_all.log` |
| 生产 6 案例 token gate（short_greeting / count_1_100 / code_step / long_output_256 / token86_regression / long_context_retrieval） | **PASS**：`ok=true`，6/6 `token_eq=true, content_eq=true, max_abs_logprob_diff=0.0`；输出 SHA 与 base1220 recheck 完全一致 | `token_gate_exp_exact_l5_compare.json`、`token_gate_exp_exact_l5.log` |
| 跨请求状态隔离 A→B→A→C→A | **PASS**：A1/A2/A3 token/content/logprob 完全一致（`logprob_max_abs_diff=0.0`），`XREQ_RC=0`，`ok=true`；A 输出与 base 参考一致 | `cross_request_isolation_l5.json`、`cross_request_isolation_l5.log` |
| 256-token `reference_exact` | **PASS**（4/4 行 `first_difference_1based=[null,null,null,null]`） | `bench_exp_exact_l5.json` |
| 256-token `repeat_exact` | **PASS**（row0 与 row3 token 序列 SHA 同为 `59f6f81d3b64a0477d636ec7dacaeeb26b5d279f564982bbd8dee9415b8bd4ec`） | 同上 |
| 严格 `performance_pass` | **FAIL**（阈值见第六节；base1220 同样全 false） | 同上 |

说明：`verify_newlib_l5_all.log` 中有 10 行 `ALLREDUCE ... NEW:DIFF / REF:DIFF`，是脚本拿新 mono local sum 对比旧 moex5 live dump 的已知基线假差异；NEW 与 REF 两侧 `got/ref/neq` 完全相同，且最终判据 `out_local: EXACT` 与 `DONE diff_files 0` 全部通过。

## 四、真实生产 benchmark（256 token，完整 FULL Graph + MTP，`bench.sh --verify exact_l5 256`）

### 4.1 汇总对比

| 指标 | base1220（既有基准） | 旧 fast 实验（117.476） | 旧 exact_l4（moex7） | **exact_l5（moex14）** |
|---|---:|---:|---:|---:|
| `reference_exact` | null（另 audit true） | **false**，首差 45/10/3/45 | true | **true** |
| `repeat_exact` | true | true | true | **true** |
| `tps_median` | 100.909 | 117.476 | 38.237 | **105.630（+4.68% vs base）** |
| `tpot_mean_median` ms | 9.910 | 8.512 | 26.152 | **9.467（-4.47% vs base）** |
| `pertok_p50_worst` ms | 7.015 | 6.113 | 18.594 | **6.765** |
| `pertok_p95_worst` ms | 21.007 | 18.261 | 55.593 | **20.139** |
| `min_e2e_tps` | 81.073 | 87.430 | 33.963 | **73.670**（row0 冷首请求 TTFT 1.358 s 拉低） |
| `performance_pass` | false | false | false | false |

### 4.2 逐行明细（相同输入、相同 MTP 配置、FULL Graph、相同上下文长度）

| row | 实现 | TPS | TPOT ms | p50 ms | p95 ms | event gap p50/p95 ms | tokens/event（MTP 接受） | TTFT ms | e2e TPS | 输出一致性 |
|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| 0 | base1220 | 115.217 | 8.679 | 7.007 | 20.922 | 20.981 / 21.237 | 2.429 | 542.41 | 92.898 | — |
| 0 | **exact_l5** | **120.489** | **8.300** | 6.718 | 19.947 | 20.088 / 20.390 | **2.429** | 1358.49 | 73.670 | identical to base |
| 1 | base1220 | 100.909 | 9.910 | 7.014 | 20.986 | 20.986 / 21.170 | 2.125 | 499.17 | 84.592 | — |
| 1 | **exact_l5** | **105.630** | **9.467** | 6.735 | 20.139 | 20.073 / 20.479 | **2.125** | 511.08 | 87.514 | identical to base |
| 2 | base1220 | 95.637 | 10.456 | 7.015 | 21.007 | 20.973 / 21.230 | 2.008 | 491.21 | 81.073 | — |
| 2 | **exact_l5** | **99.494** | **10.051** | 6.765 | 20.133 | 20.081 / 20.574 | **2.008** | 460.97 | 84.656 | identical to base |
| 3 | base1220 | 115.518 | 8.657 | 7.009 | 20.935 | 20.992 / 21.462 | 2.429 | 498.27 | 94.611 | repeat of row0 |
| 3 | **exact_l5** | **119.795** | **8.348** | 6.730 | 20.000 | 20.099 / 20.632 | **2.429** | 502.85 | 97.280 | repeat of row0 |

- 四行 TPS 相对 base 分别 +4.6% / +4.7% / +4.0% / +3.7%，TPOT 分别 -4.4% / -4.5% / -3.9% / -3.6%；event gap p50 中位数 20.085 ms vs base 20.984 ms（-4.28%）。
- 四行 MTP `tokens_per_event` 与 base 完全相同；旧 fast 的 2.525/2.161/2.056/2.525 是错误 token 路径下的接受率，不可作为正确性收益比较。
- row0 首请求 TTFT 1358 ms 是 mono 路径冷首请求延迟（旧 fast 1036 ms、旧 exact_l4 1388 ms 同样存在），使 row0 e2e 与 `min_e2e_tps` 偏低；base 的 row0 为 542 ms，不含该单次开销。其余三行 e2e TPS 均高于 base（+3.45% / +4.42% / +2.82%）。

### 4.3 生产路径命中证据

- 运行中 `/proc/<api_server pid>/environ` 实测：`Q4_MONO_MODE=hybrid`、`Q4_MONO_SEGMENTS=moe`、`Q4_MONO_SPLIT_LIB=/workspace/q4mono/prod_mono_1225/frozen_exact_l5/libq4layersplit_moex14.so`、`Q4_MONO_HYBRID_MAX_M=4`、`Q4_PORT=8118`。
- 服务启动日志见证据包 `server_boot_l5.log`；FULL_DECODE_ONLY、`speculative_config={'method':'mtp','num_speculative_tokens':2,'use_local_argmax_reduction':True}`、TP=2。
- 四行一致的端到端增益与离线 moex14 单层结果互相印证；若回退纯 Modular，不可能同时得到逐位一致的 token gate 与全部四行 +3.7%~+4.7% 的 TPS 提升。

## 五、单层与优化账本（每项只改 exact routed `du_mma` 路径，算术语义不变）

| 版本 | 改动 | 单层 M=3 耗时 | 结论 |
|---|---|---:|---|
| exact_l4 / moex7 | 初版 exact（共享内存转置 + LDS matrix load + per-K 屏障） | 1042.6 us | 正确性 PASS，性能否决 |
| moex8 | 8 个 wave buffer、单 pass 替代 4 轮串行、`uint2` 合并加载 + sB 转置 | 386.8 us | 保留思路 |
| moex8b | strided CTA 任务映射 + CTA 屏障 | 491.8 us | 否决 |
| moex9 | `__syncthreads()` 换 wave barrier | 342.8 us | 保留 |
| moex10 / moex11 | K 预取 PF=4 / PF=8 | 266.3 / 261.6 us | PF=8 保留 |
| moex12 | strided 任务映射 + wave barrier + PF8 | 206.4 us | 保留 |
| moex13 | 直接按 du_mma fragment lane 布局 global 加载（跨半 wave 合并访存差） | 231.6 us | 否决 |
| **moex14（exact_l5，交付）** | 合并 `uint2` 加载（每行 32B 连续）+ `__shfl(..., src_lane, 64)` 置换构造 `matrix_b`；`matrix_a` 仅 row0 非零 4 lane 直读；去掉 shared A/B、LDS matrix load 与 per-K wave barrier | **180.3 us** | **采用** |
| moex15 | double-buffer shared N×K + `matrix_b col_major` 免转置 | 184.4 us | 否决 |
| moex16 | `uint4` 2-step staging 到 padded shared stride40 | 262.7 us | 否决 |

- 单层分形状（moex14）：M1 113.7 / M2 145.2 / M3 180.3 / M4 211.5 us；旧 fast prod 对照 88.7 / 116.7 / 139.6 / 170.1 us。
- moex14 归因（M3）：noboth 77.6 us；nos2 144.3 us（S2≈36 us）；nos1 114.3 us（S1≈66 us）；旧 fast routed 段约 61.9 us，exact 路由段约 102.6 us，差约 40.7 us/层。
- 本次修改不改变 Kernel Launch 总数（仍是单层一次 hybrid split kernel 调用，段内 8 wave）；不减少也不增加 HBM 权重读取总量，减少的是段内串行轮次、shared/LDS 流量与 per-K 同步次数（moex14 相比 moex7 去掉全部 shared A/B 与 LDS matrix load、per-K wave barrier）。未重新采集硬件 profiler 的 DRAM 流量与 RCCL 计数：**NOT TESTED（本轮）**。

## 六、`performance_pass=false` 说明与未完成项

- `bench_tpot_dist.py` 判定条件为 `slowest < 1.28 && e2e < n*0.010 && wall_ms < decode_n*10`。n=256 时要求每行 `e2e < 2.56 s`；exact_l5 row0 e2e=3.475 s（冷 TTFT 1.358 s）、row1 2.925 s、row2 3.024 s、row3 2.632 s（e2e_tps 97.28 略低于 100），且 row2 `min_window128_tps=89.848` 对应 slowest>1.28 s。**base1220 四行同样全部 false**（e2e_tps 92.9/84.6/81.1/94.6，均低于 100），该标志不是相对 base 的验收，而是绝对时延阈值。
- 与旧 fast 实验 117.476 tok/s 的约 10.1% 差距尚未消除；需要 profiler 证据后决定是否继续压 exact routed 段（候选方向：跨 tile 的权重预取复用、2-K-step 合并加载等，均未验证，未在本轮扩大范围）。
- 未重新执行纯 Decode 硬件 trace（Kernel Launch、RCCL、DRAM 流量、关键路径逐项计数）；未独立统计 MTP 接受率的更细事件分布，仅使用 benchmark 原生 `tokens_per_event_mean` 与 event latency 字段。
- 旧实验 117.476 tok/s 仍仅作实验成绩（`reference_exact=false`），不进入交付口径。

## 七、服务状态与恢复

- 测试完成后已停止 `exp_mono_prod` 8118（exact_l5，复查 `8118/health=000`），并执行 `/workspace/q4mono/prod_mono_1225/restore_base.sh` 恢复 base1220 到 8117；**2026-12-25 11:04:58 实测 `http://127.0.0.1:8117/health` 返回 200**，日志出现 `Application startup complete`。base1220 稳定版本未被修改。
- exact_l5 冻结目录、切换脚本、全部日志与 benchmark 原始 JSON 均保存在远程 `/workspace/q4mono/prod_mono_1225/`，证据包已拉回本地并随本报告交付。