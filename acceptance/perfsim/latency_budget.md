# Qwen4-35B-A3B 端到端解码延迟预算（BW1000 / gfx936，TP2，BF16，单用户 decode）

- 目标 SLO：**100 tok/s = 10.0 ms/token**（单用户 decode）。
- 上下文代表值 L=2048；三档假设见 `predictions.md`；机器可读表：`latency_budget.json`。
- 口径标注：**实测引用** / **实测反推** / **解析推算** / **N/A（无依据）**。每个数字附来源。
- 硬件峰值口径：算力保守基线 245 TFLOPS 双卡（用户指令）；profile YAML 实测最高 314.56 TFLOPS 并列保留。
- HBM 带宽：**copy ceiling 1.35 TB/s，`hc_combine_norm` 实测 1.22 TB/s = 90% 达成**（BoltOPs 官方 gfx936 实测，BW151 2026-09-20）。注意这是 copy ceiling，不是 HBM spec 标称带宽；YAML 内仍无 bandwidth 字段。交叉锚点：G4 大矩阵 GEMV 990.53 / 1191.94 GB/s（非峰值）。

## 0. 主约束先行：MoE 单步耗时（实测表插值，不用 245 TFLOPS 解析值）

BoltOPs 官方 gfx936 Fused MoE 实测表（E256/N512/K2048/topk8/BF16，CUDA Graph 计时，µs）：

| M | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 1024 | 4096 | 16384 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| µs | 47.5 | 69 | 106 | 178 | 285 | 466 | 575 | 665 | 932 | 1612 | 4260 |

- 按 MTP 平均接受 2.25 token/step：**验证步** M=4（40 层 ×106 µs = 4.240 ms）+ **草稿** 1 层 MTP head（1 层 ×47.5 µs = 0.0475 ms；MTP drafter 不是 40 层，草稿不乘 40），折算每接受 token **(4.240+0.0475)/2.25 ≈ 1.906 ms**。
- **单 MoE 一项占 10 ms 预算的 19%**；小 M 下矩阵核利用率天然极低（见 §2），带宽与 launch 主导。
- 口径修正记录：早期草稿误把草稿步按 40 层全模型乘 47.5 µs（得 2.73 ms），已按 v0 锚点口径改为草稿 1 层；差异来源：`perf_budget_v0.md §1`（MTP drafter 1 层）。
- 交叉印证：M=4096 反推 `8×2M×4×8 FLOP / 1612 µs ≈ 13 TFLOPS`，仍远低于峰值，**即使 M=4096 MoE kernel 仍受带宽限制**。
- 注：active 参数口径（3B 营销 vs 本仓逐层形状 ≈1.13B）缺口见 README 清单 #E2；本表为当前唯一 decode M=1/4 MoE 实测基准。

## 1. 逐项预算表（typical 档；逐档数值见 JSON）

| # | 模块 | 耗时(ms) | 依据类型 | 来源 | 是否瓶颈 |
|---|---|---:|---|---|---|
| 1 | MoE grouped GEMM（verify 40 层 M=4 + draft 1 层 M=1，按接受 2.25 折算） | 1.906 | 实测引用 | BoltOPs 官方表：M=1 47.5 µs、M=4 106 µs；验证 40 层 + 草稿 1 层 ÷2.25；见 §0 表 | 是（单项占 19%） |
| 2 | MoE 算力定性（小 M 利用率） | 0.0 | 实测反推 | M=1 ~1.4 TFLOPS、M=4 ~2.5 TFLOPS；带宽/launch 主导，非算力（见 §2） | 否 |
| 3 | QSA 投影权重流（10 层） | 0.378 | 解析推算 | 形状解析 Wq/Wk/Wv/Wo，TP2 分片；带宽档位同行 1 | 否 |
| 4 | QSA KV 读取（top-512 block 稀疏选块） | 0.008 | 解析推算 | KV=4.19 MiB/token@L=2048（2 KV 头/卡 1 头、dim 256、BF16）；选块收益与选块路由开销 **N/A 未实测** | 否 |
| 5 | GDN 权重流（30 层） | 1.510 | 解析推算 | ROOF §3.5 24.0 MiB/层/卡包络；解析 envelope 64 MiB 待真机核对 | 次瓶颈 |
| 6 | GDN 递归态读写（固定状态，无 KV） | 0.129 | 解析推算 | ROOF §3.5：conv 24 KiB + ssm 1.0 MiB FP32/层；状态 dtype FP32（config `mamba_ssm_dtype`） | 否 |
| 7 | lm_head 权重流（H→V_p 词表分片） | 1.017 | 解析推算 | ROOF §3.3 485.0 MiB；单 token 最大一次性权重流；G4 gemv 代理 | 次瓶颈 |
| 8 | N-gram host 表侧流（host→device） | 0.030 | N/A | 表 20B 参数 / BF16 41 GB 驻 host；单次 PCIe 往返 20–50 µs 为任务口径锚点；传输字节数、PCIe 代际 **N/A**；必须流水/预取 | 否（串行化则升级，见 §3） |
| 9 | Kernel launch（1218 次/step） | 6.090 | **解析假设（未实测）** | 次数：fusion_opportunities.md §1.7 静态推算 10×31 + 30×30 + 8 = **1218**；单次 5 µs 为假设档位。6.090 恰为 1218×5 µs 的结果，属模型输入的算术后果，**不得引用为 launch 实测开销**；rocProfiler 实测待真机 | **是（第一大项）** |
| 10 | 逐元素（RMSNorm / SiLU / residual add） | 0.300 | N/A | YAML `non_gemm` 原始锚点见下；decode 侧吞吐 **N/A**；0.25 ms/算子固定下界来自训练 harness 含同步，不可直接当 decode launch 成本 | 否 |
| 11 | TP2 AllReduce（80 次/step） | 0.800 | N/A | 消息 4096 B/token；G5 rccl.json：1MB 0.1277ms/8.21 GB/s、64MB 93.06、256MB 107.41；4 KiB 小消息延迟未实测，档位解析推算 | 次瓶颈（不确定性最大） |
| 12 | Gated residual 4-stream（rank-256 门控） | 0.100 | N/A | 4 streams × rank-256（任务 E）；无实测，0.1 ms 解析占位 | 否 |
| 13 | Sampling（top-p / argmax 248320 词表） | 0.100 | N/A | 采样内核无实测；0.1 ms 解析占位；lm_head 算力已单列 | 否 |
| 14 | MTP 草稿验证（1 层 3 位置，**不计入生成速度**） | 4.000 | N/A | vLLM B300 FP8 参考：4 positions ≈ 4 ms（不可直接搬）；本仓 MTP 实测 N/A；接受率单列 | 排除项 |

### 1.1 MoE 实现三档假设（Job 1397930 闭环，`triton_gfx936_codegen_probe.md`）

| 档 | 路径 | 证据 / 静态参数 | MoE 耗时 | 标注 |
|---|---|---|---:|---|
| **T1** 自研 DUMMA | `ops/gfx906/src/gemm/gemm_dumma.hip` | IR 层 33 个 `llvm.amdgcn.mmac` 调用点；llc 静态 `v_mmac` 5（动态 32 次）；VGPR **243** / SGPR 90 / LDS 18944 B / spill 0；驻留 3 wave/SIMD = **30% 占用**（roofline §4.1/§4.2） | N/A（无本仓实测 µs；带宽模型受 30% 占用折扣） | 解析推算；真机 `waves_per_eu` 待补 |
| **T2** Triton HCU | 生产默认 backend：`vendor_patches/vllm_fl/ops/fused_moe`，CachedOp→vllm_fl，Triton/FlagGems | Job 1397930：HCU Triton 3.6.0 + 海光 fork clang-18 离线编译 gfx936 成功，LLIR 5 / amdgcn 4 个 `v_mmac` | N/A（无本仓实测 µs；默认走 T3 同型表模型） | 解析推算 |
| **T3** 海光官方库 | hipBLAS / BoltOPs（gfx936 有实测） | §0 全 M 实测表；M=1 47.5 µs、M=4 106 µs（E256/N512/K2048/topk8/BF16，CUDA Graph） | **1.906 ms**（验证 40 层 + 草稿 1 层 ÷2.25） | 实测引用（上游官方）；JIT/routing/shuffle 不计时 |

> T1 的 VGPR 243 是占用率杀手：静态推算仅 3 wave/SIMD（30%），tighter 预算下可能 1 wave（10%）；搜索矩阵已在 T1×wave16 组合上标注无并发余量。T2 为生产正式路径；T3 表是当前唯一可引用的 decode M=1/4 MoE 实测基准。

**typical 合计（不含 MTP，T3 表口径）：11.354 ms/token → 88.08 tok/s（单用户）。** 此处只给单用户速度：TP2 两卡执行同一模型、服务同一请求，产出仍是一份 token 流，**不构成 ×2 的聚合吞吐**。三档完整数值见 `predictions.md §1` 与 `latency_budget.json`。

### 1.2 与 v0 初始锚点（`acceptance/reports/perf_budget_v0.md`）逐项对照

| 模块 | v0 锚点（µs/步） | 本模型（typical，ms/步） | 差异来源 / 口径 |
|---|---:|---:|---|
| MoE（verify M=4） | 40×106 = 4240 | 4.240 验证 + 0.048 草稿，÷2.25 = 1.906 | 同源 S1 表；本模型按接受率折算到单 token |
| MTP 草稿（1 层） | ~200（M=1 47.5×2~3 + indexer） | 0.0475（仅 M=1 47.5，indexer N/A） | v0 含 indexer 与 ×2~3 冗余；本模型未计 indexer，标 N/A |
| GDN 30 层 | 30×70 ≈ 2100 | 1.007（权重流模型） | 真实形状 HV=32；BoltOPs S2 实测 HV=16，state 流量精确 ×2；v0 的 ×1.6~2 按 2 取定；本模型走带宽模型，未用 S2 µs 直读；×2 后 GDN 项待真机复核 |
| QSA 10 层 | 10×30 ≈ 300 | 0.378（权重流模型） | BoltOPs `qsa.md` 实测表：M=4 opt **22.9 µs**（gfx938/TP4 目标 shape，非 gfx936/TP2，仅作锚点）；10×22.9=229 µs |
| Gated residual 40 层 | 40×12 ≈ 480 | 0.100（占位 N/A） | 小 GEMM 实测 N/A；v0 按 N=256 粗估 |
| N-gram 侧流 | ~150 | 0.030 | v0 按 PCIe 预取；本模型往返 30 µs 占位，字节数 N/A |
| TP2 通信 | ~600 | 0.800 | v0 历史 RCCL 待回填；本模型用 G5 小消息延迟档位 |
| 采样 + 调度 + launch | ~800 | 6.090 launch + 0.300 逐元素 + 0.100 采样 | 分歧最大项：v0 假设 HIP Graph 后 launch ≤0.8 ms；本模型典型档 launch 6.09 ms（1218×5µs），未达 graph 后水平 |
| **单步合计** | **≈ 8870 µs → 254 tok/s 上限** | **11.354 ms → 88.08 tok/s** | 分歧集中在 launch/通信假设；以本模型为准，v0 为优化后上界锚点 |

## 2. 算力定性：小 M 矩阵核利用率极低，带宽/launch 主导

- BoltOPs 表反推实测算力：**M=1 ~1.4 TFLOPS、M=4 ~2.5 TFLOPS**；M=4096 ~13 TFLOPS。对照双卡峰值 245 TFLOPS，利用率 < 1%（小 M）到 ~5%（M=4096）。
- 因此 decode 下 **瓶颈是权重流带宽 + launch/调度，不是算力**；用 `2×active_params / 245 TFLOPS × MFU` 反推 decode MoE 耗时是错的，已改为按 §0 实测 M-µs 表插值。
- 交叉印证：M=4096 仍仅 ~13 TFLOPS，说明即使大 M，MoE kernel 仍受带宽限制（ROOF §3.1 AI≈1.0，memory-bound）；算力峰值口径取 profile 上界 314.56 TFLOPS 也不改变归类。

## 3. N-gram 侧流：必须流水/预取的边界

- 基准情形：每 token 一次 host→device 查表结果往返，20–50 µs（任务口径），单列 0.02–0.05 ms，不致命。
- **致命情形**：若逐层串行化（40 层各一次往返），按 30 µs/次 → 1.2 ms/step；按 50 µs → 2.0 ms/step，在 10 ms SLO 内占 12–20%，且与权重流抢 PCIe/调度窗口。
- 边界结论：N-gram 查表必须在 draft/prefill 窗口预取、与 decode 计算流水重叠；每 token 串行往返 > 50 µs 即进入危险区。传输字节数与 PCIe 代际 **N/A**，需真机 `hipMemcpy` 事件计时补测。

## 4. Kernel launch 硬结论

- 静态推算 **1218 次/step**（10 QSA×31 + 30 GDN×30 + 全局 8，fusion_opportunities.md §1.7，非 profiler 实测）。
- 敏感性：单次 launch 3 / 5 / 8 / 20 µs → 3.65 / 6.09 / 9.74 / 24.36 ms。
- **硬结论：要满足 10 ms/step，留给 1218 次启动的预算只有 10 − 5.264 = 4.736 ms，即单次平均 < 10000−5264 / 1218 ≈ 3.889 µs**（其余计算与通信按典型档 5.264 ms 固定）。裸 launch（无图捕获）在 gfx936 上通常数十 µs 量级，**HIP Graph（图捕获/重放）是必需项，不是优化项**；persistent kernel 与逐层融合是把单次 launch 压到该量级的配套手段。
- **敏感性（只动 launch，其余不变）**：launch 0.8 ms → 10/(0.8+5.264) ≈ **165.0 tok/s**；launch 2.0 ms → 137.7 tok/s；launch 4.736 ms → 100 tok/s。要突破 200，必须同时压其余计算与通信，或靠 MTP 提高每轮有效输出 token。

- MTP drafter 一层未计入 1218；若开启，drafter 一层再增 ≈ 31 次 launch（推算，fusion_opportunities.md §1.7 注）。

## 5. 逐元素算子锚点（YAML `operators.non_gemm`，训练侧 harness）

| 算子 | elements | mean_ms | 标注 |
|---|---:|---:|---|
| vision_deepstack_add | 294,912 | 0.282 | 小规模恒定开销 |
| vision_merger_gelu | 663,552 | 0.267 | 同上 |
| vision_deepstack_add | 1,474,560 | 0.295 | 同上 |
| vision_gelu | 2,479,104 | 0.245 | 同上 |
| vision_residual_add | 663,552 | 0.262 | 同上 |
| gated_delta_rule | 2.1e9 | 8.174 | 规模化吞吐参考 |
| gdn_causal_conv1d | 2.5e7 | 4.223 | 规模化吞吐参考 |
| gdn_qk_l2norm | 4.2e6 | 1.047 | 规模化吞吐参考 |
| swiglu_activation | 5.0e7 | 3.482 | 规模化吞吐参考 |
| residual_dropout_add | 1.7e7 | 0.477 | 规模化吞吐参考 |
| rope | 2.1e7 | 0.838 | 规模化吞吐参考 |
| mtp_final_norm | 1.7e7 | 0.731 | 规模化吞吐参考 |

> 0.245–0.295 ms 的单次固定开销下界来自训练 harness（含每算子同步），**不能直接当作 decode 的 launch/算子成本**；它是本专项唯一可引用的逐元素实测锚点。规模化条目给出的有效吞吐（任务口径：norm ~5–25 M elem/s、swiglu ~14.45 M elem/s）单位标注存在内部矛盾，未用于反推 decode 效率（见缺口 #E1）。

## 6. 真机/容器环境前置条件（验收清单）

来源：`acceptance/reports/triton_gfx936_codegen_probe.md`（Job 1397930）。

1. **编译器**：公开版 DTK clang-17 不认识 3 个 HCU 专属 `-mllvm` 参数，编不了 Triton HCU；**必须用海光 fork clang-18**（`$DTK/aillvm/bin/clang-18`）。公开 clang-17 路径不得作为验收环境。
2. **动态库路径**：`LD_LIBRARY_PATH` 必须含 `$DTK/.hyhal/rocm_smi/lib`（`librocm_smi64.so.2`）；另需 `$DTK/hip/lib`（`libgalaxyhip.so.5`、`libMIOpen.so.1`）与 `$Q4LIBS`（`libmsgpackc.so.2`）。
3. **ROCM 目录名**：Triton `path_to_rocm_llvm` 要求 `ROCM_PATH` 目录名恰为 **`/opt/dtk`**（bind `$DTK:/opt/dtk`）；改名/软链到其他路径会导致 clang 查找失败。
4. 容器复用：sandbox 一次解包（约 67 s）复用，禁止逐条 exec sif（9 分钟/条）。
5. 待真机补测：HBM 峰值带宽、decode 逐元素吞吐、4 KiB 小消息 RCCL 延迟、MTP 接受率、T1/T2 实测 MoE µs 与 `waves_per_eu`。

## 7. TP2 通信

- 每层 attn 后 + MoE 后各一次 AllReduce，共 80 次/step；消息 2048×BF16 = 4096 B/token。
- G5 实测锚点（RCCL 2.22.3，双卡，`evidence/20261211-003656-G5/rccl.json`）：1MB 0.1277 ms / 8.21 GB/s；64MB 0.7211 ms / 93.06；256MB 2.4992 ms / 107.41。
- **4 KiB 级小消息延迟 N/A**；decode 通信处于延迟受限区，档位 5/10/20 µs/次为解析推算。通信-计算重叠（comm overlap）是把该行藏入临界路径的唯一手段，见搜索矩阵开关。
