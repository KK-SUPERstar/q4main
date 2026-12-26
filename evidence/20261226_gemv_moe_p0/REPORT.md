# GEMV mode=4 无损 Dispatch 全模型验证与 MoE P0 消融报告（2026-12-26）

> 分支：`q4/mono-runtime-v1-production-integration-20261226`
> 前置提交（含 Host AR Guard 本地未推送提交）：`d2f0d43adb80c40ccdb3e54200d902ecd0300553`（补丁见 `patches/d2f0d43-host-ar-timeout-guard.patch`）
> 测试窗口：Window 5（18:44–19:08）；25 小时实例硬上限 `2026-12-26 20:44:23`，全部测试与生产基线恢复已于 **19:07:47** 前完成（远早于上限）。

## 1. 结论速览
- **P0 Dense GEMV `mode=4` 在完整 40 层模型上取得真实、可复现、位精确的端到端净收益**：
  - 冻结 A1 基线 **127.381 TPS**（TPOT 7.850 ms）、窗口前同机基线 127.343 TPS、恢复后 A2 基线 **127.377 TPS**（TPOT 7.851 ms）。
  - 候选 `mode=4` 两次独立启动/运行 B1 / B2 为 **132.179 / 132.148 TPS**（TPOT 7.565 / 7.567 ms）。
  - B1−A1 = **+4.798 TPS**，B2−A2 = **+4.771 TPS**（候选均值相对 A2 提升 **+3.758%**，TPOT 净降约 **0.285 ms**）。
  - 精度/稳定性门禁全部通过：B1/B2 `reference_exact=true`（4 行全对冻结参考 `first_difference_1based=[null,null,null,null]`）、`repeat_exact=true`、`performance_pass=true`；`gate_sweep` `ok=true`（`all_prefix_exact=true`、`repeat_ref_exact=true`）；跨请求隔离与 abort/slot 复用 `cross_request_api` `ok=true`。
- **不是微基准幻觉，且候选真实被加载执行**：
  - Worker `maps` 显示两个 TP Worker（pid 212741 / 212742）各 4 段映射 `libgemv_opt_r3.so`；`server.log` 有 `[gemv_opt_r3] pid=212741/212742 first_call mode=4`（见 `results/full_w5/cand_maps_evidence.txt`）。
  - 同事件数行（排除 MTP 接受率差异）decode wall 净减少 65–80 ms（详见 `results/ROW_BY_ROW_COMPARISON.json`），折合约 **0.60–0.63 ms/event**，与微基准 200 次代表 GEMV 净省 **0.7208 ms**（3.3066 → 2.5858 ms）高度一致。
- **MoE Fused（`hc_moe_kernel`）两轮消融未找到净正收益候选**（见第 4 节），官方生产 `.so` 从未被修改，测试结束后生产已按原快照恢复并复测通过 A2。

## 2. 端到端 A/B/A 数据表（256 tokens，BF16，TP2，MTP K=2，`--strict`）

> **口径提示**：表中 `tps_median` 为 **decode-only TPS（不含 TTFT）**，`tpot_mean_median` 为按输出 token 摊薄的平均 decode 时间（`wall_ms/decode_n`）前三行中位数。精确统计协议见下方 **2.1 节**；`tps` 与含 TTFT 的 `e2e_tps`（本组约 101–117 TPS）不可混用。

| 测试 | tps_median | tpot_mean_median (ms) | 4 行 TPS | reference_exact | repeat_exact | performance_pass |
|---|---:|---:|---|---|---|---|
| A1 冻结基线 | 127.381 | 7.850 | [145.181, 127.381, 120.622, 145.622] | true | true | true |
| A_pre 窗口前基线 | 127.343 | 7.853 | [144.972, 127.343, 120.516, 145.415] | true | true | true |
| B1 候选 mode=4 | 132.179 | 7.565 | [150.602, 132.179, 125.193, 150.987] | true | true | true |
| B2 候选 mode=4 | 132.148 | 7.567 | [150.976, 132.148, 125.174, 151.071] | true | true | true |
| A2 恢复基线复测 | 127.377 | 7.851 | [144.532, 127.377, 120.582, 145.525] | true | true | true |

### 2.1 统计协议说明（审计修订补充，2026-12-26）

外部审计指出：A1 的 4 个 TPS `[145.181, 127.381, 120.622, 145.622]` 按普通数学中位数计算为 `136.281`，与表中 `tps_median=127.381` 不一致。经直接核对压测脚本源码与本轮原始 JSON，真实原因如下（**不是下中位数，也不是统计实现错误**）：

1. `bench_tpot_dist.py` 默认 `PROMPTS` 为 **3 个 prompt**：`["The first ten prime numbers are", "The history of artificial intelligence began", "中国的首都是"]`；运行顺序为：
   `rows = [run(p, a.n) for p in prompts]`（生成 Row 0、1、2 三个正式测量行），随后 `rows.append(run(prompts[0], a.n))`（末尾追加 Row 3，即 Row 0 同一 prompt 的重复校验行）。
2. 脚本计算方式为：`"tps_median": round(statistics.median(r["tps"] for r in rows[:-1]), 3)` —— **排除末尾 repeat 行，对前 3 行正式测量值取标准数学中位数**：
   - A1：`median([145.181, 127.381, 120.622]) = 127.381`（Row 3 `145.622` 仅用于 `repeat_exact` 比对，因此其数值与 Row 0 相近）。
   - B1：`median([150.602, 132.179, 125.193]) = 132.179`；B2：`median([150.976, 132.148, 125.174]) = 132.148`；A2：`median([144.532, 127.377, 120.582]) = 127.377`。
3. `w5_summary.json` 中的 `tps_rows` 由 `summarize_w5.py` 导出**全部 4 行（含 repeat 行）**，所以直接对列出的 4 个数字求中位数会得出不同结果。
4. `tps` 指标定义为 `(n - 首token时累计token数) / (末token时间 - 首token时间)`（不含 TTFT 的 decode-only 吞吐）；含 TTFT 的端到端吞吐为 `e2e_tps`（A1 四行分别为 102.649 / 101.756 / 103.836 / 113.744 TPS，B1 为 105.276 / 105.02 / 107.466 / 116.445 TPS）。`performance_pass` 仅为速度阈值标志（128-token 滑窗 < 1.28 s、端到端与 decode 时间预算），不代表数值一致性；数值一致性以 `reference_exact` / `repeat_exact` 为准。
5. 压测脚本快照已随本轮同步入仓：[scripts/bench_tpot_dist.py](scripts/bench_tpot_dist.py)；原始四轮结果 JSON 亦已全部同步至本目录 `results/`：
   - [A1 基线](results/A1_baseline_frozen_256.json) · [B1 候选](results/full_w5/cand_B1.json) · [B2 候选](results/full_w5/cand_B2.json) · [A2 恢复基线](results/post_w5_base_A2.json) · [窗前基线 A_pre](results/pre_window3_baseline_256.json)

### 逐行同事件数对照（基线均值 A1/A2 vs 候选均值 B1/B2）
- Row 0: events=[106, 106, 106, 106]，decode_wall 基线 1760.4 ms → 候选 1691.1 ms（净 -69.3 ms，均 -0.6534 ms/event）。
- Row 1: events=[121, 121, 121, 121]，decode_wall 基线 2001.9 ms → 候选 1929.4 ms（净 -72.5 ms，均 -0.5989 ms/event）。
- Row 2: events=[128, 128, 128, 128]，decode_wall 基线 2114.4 ms → 候选 2037.0 ms（净 -77.4 ms，均 -0.6045 ms/event）。
- Row 3: events=[106, 106, 106, 106]，decode_wall 基线 1751.7 ms → 候选 1688.4 ms（净 -63.3 ms，均 -0.5968 ms/event）。

说明：表中前 3 行（Row 0/1/2）对应上述 3 个固定 prompt，第 4 行（Row 3）是第 0 个 prompt 的 repeat 复现行（tokens/event 同为 2.429、事件数同为 106），因此第 0 与第 3 行的高 TPS 接近，并非“4 种独立负载的周期分布”。本轮 `A1/A2/B1/B2` 在四行上的 `events` 完全相同（分别为 `[106,106,106,106]`、`[121,121,121,121]`、`[128,128,128,128]`、`[106,106,106,106]`），即**所有候选收益均发生在事件数完全相等的前提下**（纯每事件提速，不依赖增加或减少事件数，也不依赖提高 MTP 接受率）。

## 3. GEMV mode=4 设计、适用形状与无损证明

### 3.1 命中形状（微基准 200 次加权：3.3066 → 2.5858 ms，省 0.7208 ms）
| shape | K | N | rs | 基线 µs | mode4 µs | 40层内每层调用次数（trace） |
|---|---:|---:|---:|---:|---:|---:|
| attn_hc_down | 8192 | 272 | 8 | 12.65 | 9.82 | 40 |
| attn_hc_up | 256 | 8192 | 1 | 12.00 | 10.71 | 40 |
| gdn_qkvz | 2048 | 6144 | 1 | 34.47 | 26.44 | 30 |
| gdn_ba | 2048 | 64 | 8 | 6.38 | 4.99 | 30 |
| attn_out_proj | 2048 | 2048 | 1 | 18.99 | 13.23 | 40 |
| qsa_qkv | 2048 | 4608 | 1 | 24.48 | 21.85 | 10 |
| qsa_index_qk | 2048 | 640 | 4 | 9.08 | 7.41 | 10 |

`mode=14`（按 `K,N,rs` 查表选最优 mode）预计 2.5848 ms，相对固定 `mode=4`（2.5858 ms）仅多省 **0.0010 ms**，故最终选择固定 `mode=4` 作为唯一变量进入全模型验证（见 `results/r3_choice.json`）。Round-3 模式 6–13（LDS 共享 A / 持久网格等）全部逐位精确但耗时更慢（LDS barrier 开销抵消收益），未采用；`mode=5`（UB8）寄存器压力大幅倒退，淘汰。

### 3.2 位精确安全边界（源码不变量）
- 命中条件：`M<=4` 且 `rs in {1,2,4,8}` 等受支持配置；其余 shape、`rs` 或 `M>4` 一律回落 `q4_gemv_bf16_nt_splitk_fused_cg_orig`。
- 与已证伪的 `Q4_DISPATCH_M3` / split 修改严格区分：`mode4` **不改** `plan_split` / `real_split` / `kper`，不改变 lane→K 归属、FP32 舍入顺序或 `zz` 递增跨 split 累加顺序。
- 仅改变同线程寄存器装载批量化（编译期精确 `MCAP` 与 `CW=2/1` 预载 `uint4`），`acc[m][0]`、`acc[m][1]`、`acc2` 仍按递增 `i` 顺序累加；warp shuffle 树 `(16,8,4,2,1)` 与 `a0+a1` 顺序原样保留；模板 `HC_DOWN=false` 与生产原路径一致。
- 微基准逐位矩阵：M=1..4 × 4 随机种子、7 主 shape + 边界 K/N（含非 8 倍数 N=100/68、非整齐 K=2050/4104 等）及 Graph 回放，mode4 输出与生产原函数 0 bit 差异。

## 4. MoE Fused (`hc_moe_kernel`) 消融结论与死路记录（避免重复试错）

合成权重 Graph 基线：M=1 / M=2 / M=3 约 **95.99 / 118.88 / 148.60 µs/层**（生产 trace 均值约 142 µs/层 × 39 次 ≈ 5.54 ms/event，占 Target 39.3%）。所有候选在 M=1..4 均逐位一致，但性能：

| 候选方向 | 代表实现 | M=3 耗时/结论 | 归因与后续判断 |
|---|---|---|---|
| S1 展开 + S2 `w4s` 预读 (`c2_hc`) | `patches/moe_c2_hc.diff` | ~146.6 µs（省 ~1.48 µs/层，39 层约 0.058 ms） | 唯一微正收益，但全模型收益过小且重排风险大，未进入全模型测试 |
| dot 按 z 独立归约 (`c1_dot`)、barrier volatile (`c3_bar`) | `moe_base` 对比 | 变化 <0.6 µs/层 | 不敏感，瓶颈不在 ALU dot 或 barrier 指令本身 |
| `s_sleep` 调优 barrier 自旋 | sleep(64) | 4.01 µs vs 原 1.50 µs | 变慢，死路 |
| 零 shuffle 直接 fragment 加载（`ns_s1`/`ns_pb`/`ns_both` 等 4 组） | `patches/moe_ns_both.diff` | M1/2/3 退化至 102.6/144.2/182.0 µs（M3 每 39 层倒退约 +1.97 ms） | 原 shuffle 把合并连续的 `uint4` 读重排为 fragment；改直读后按 `drow*HIDDEN` 跨 16 行散列，破坏 HBM 合并访存，**严禁再走打散合并访存省 shfl 的路** |

MoE 后续可行研究方向（未上机、不计收益）：
1. 保持 warp 内 `uint4` 合并读，把跨行 fragment 重排放到 **LDS**（用少量 LDS bank 冲突代价替代全局内存离散访存），或在 wave64 0..2 活跃映射结构上重构 S1（当前 240 CTA × 8 wave64 槽位对 768 任务存在负载/并行映射不均）。
2. 小 M MoE 理论下限：MoE 权重访存占绝对主导，需先实测真实有效 HBM 带宽（接近 1.2 TB/s 天花板后再谈算法压缩；未达带宽顶前优先消除访存合并损失与 CTA 尾波）。

### 工具教训（避免重蹈覆辙）
- 在加载多个候选 `.so` 的进程中用非 `static __device__` 外部符号数组 `q4_prof_ts` 做 MoE 阶段计时，会受跨模块符号/地址别名与残留值污染（读出 `[4294967299,1,...]` 异常值），即使设备端拷贝辅助函数拷出也不可靠；`results/microbench_r3.json` 中 `moe_phase_profile.ok=false` 为已知旁路失效，不影响 GEMV 与全模型门禁结论。后续若需阶段计时，使用**宿主显式传入的设备指针 buffer**。

## 5. 产物、哈希、复现与回滚

- 实测候选二进制：`libgemv_opt_r3.so`（大小 631408 B，SHA256 `e19cc237cf0081aab2a7f88d6591ab9f4fa08897ba223e9d310afd08a0c702c4`；二进制不入 git，构建命令见 `runtime/gemv_opt/build_gemv_opt.sh`，CPU 编译 `nice -n 10 hipcc -O3 --offload-arch=gfx936 -shared -fPIC -std=c++17` 无 spill/error）。
- 源码哈希见 `SHA256SUMS.txt`；源码与构建脚本位于 `runtime/gemv_opt/`。
- 生产启用方式（临时改环境变量重启，不改生产 `.so` 文件）：
  `Q4_GEMV_SPLITK_SO=<libgemv_opt_r3.so 路径>`、`Q4_GEMV_OPT_MODE=4`、`Q4_GEMV_SPLITK_FUSED=1`、`Q4_GEMV_SPLITK_CG=1`。
- 回滚方式：去除上述 4 个环境变量并按基线快照重启；当前测试结束后的生产服务**已经恢复为未启用候选的原始基线**（A2 = 127.377 TPS）。
- 复现窗口脚本：`scripts/run_window5.sh`（内置 `EXIT trap`：无论成功、失败或脚本提前退出，均执行 `stop.sh` → 等 GPU fd 清零 → 按基线快照恢复生产并复测 A2，最多两轮恢复尝试）。本窗口在真实运行中验证了 trap 恢复路径（窗口 2 MoE 空指针崩溃、窗口 1 路径错误均数秒内停候选并自动恢复生产）。
- 完整测试在本轮全部完成后 commit & push；200 TPS 目标未达成（当前 127.683 为正式对外基线，本轮 mode=4 实测中位约 132.15–132.18 TPS 作为候选成果留档，尚未并入默认生产配置）。

---

> **2026-12-26 文档审计同步说明**：① 本报告早期版本正文中的 Row 1“候选多 1 次事件”与“4 次请求不同周期分布”表述已按 `ROW_BY_ROW_COMPARISON.json` 及原始 JSON 更正为一致事件数说明；② 本报告此前未同步到 GitHub 的原始 A1/A2/B1/B2 JSON、`gate_sweep`、跨请求隔离结果、微基准 JSON、`run_window5.sh` 等复现脚本、`patches/d2f0d43-host-ar-timeout-guard.patch` 与 `gemv_opt.hip` 现已全部同步到本分支证据目录（纯新增，未改动已有文件字节）；③ Tag `v0.1.0-rc.1`（原始提交 `99dd54bc`）及 Pre-release 已成功发布；④ 本报告的统计口径已同步收录进统一文档 [`docs/BENCHMARK.md`](../../docs/BENCHMARK.md)。
