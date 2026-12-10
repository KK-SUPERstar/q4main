# A06 gfx936 ISA 静态审计报告（生产口径 -O3 修正基线）

- 离线审计作业：Slurm Job `1397824`（`[REDACTED_CLUSTER]`，`--gres=none --cpus-per-task=8 --mem=24G`，Elapsed 00:00:40，COMPLETED 0:0，MaxRSS 47884K），q4main HEAD `b153e53`。
- 生产构建源：`/public/home/ac9nhstknb/qwen4_vllm`（HEAD `05dcde6`）；`q4main/ops/` 为副本。
- 编参对齐 `tools/build_ops.sh`：`-O3 -std=c++17 -fPIC -shared`（设备 IR 发射取 `-O3 -std=c++17 -fPIC` 子集；`-shared` 为宿主链接位，不作用于设备 IR）。
- 机器可读清单：`acceptance/reports/hsaco_manifest.json`；生产库解包证据：`acceptance/evidence/hsaco_gfx936/production_libq4moe.json`。
- 口径：本报告为离线静态编译/反汇编结论（CPU/仿真已验证）；真实吞吐、占用率、数值正确性**待真机验证**。
- **静态计数口径警示**：本报告及 manifest 中 `inst_total`、`v_mmac`、`v_mfma`、`ds_` 等均为**静态快照参考值**。静态条数受 llc 循环重卷（re-roll）/展开、代码生成路径与优化级别影响，**不同内核/不同构建之间不可比，不能用作矩阵核利用率或性能指标**；利用率只能由真机动态发射量 / FLOP 折算判定。

## 0. 基线修正说明（相对旧 P3/-O0 审计）

旧离线审计有三处口径缺陷，曾把矩阵核与指令数系统性低估，本次已全部修正：

1. **优化级别**：旧器未带 `-O`，`#pragma unroll` 不生效；本次与生产一致走 `-O3`。
2. **地址正则大小写**：旧 `ADDR_RE=[0-9a-f]` 只认小写，凡地址注释含 `A–F` 大写的指令行被整行丢弃。同一 `gemm_dumma` 对象实测：小写匹配 511 条，大小写不敏感匹配 1597 条。本次改 `[0-9a-fA-F]`。
3. **矩阵核关键词**：旧器只统计 `v_mfma`；gfx936 的 DCU 方言是 `v_mmac`，本次主统计 `v_mmac`，并补 `v_pk_fma`/`v_pk_mul`/`v_dot`/`v_mac` 桶。

> 旧 `-O0` 基线（24 源 / 109 内核 / 32845 指令）与中间态 `-O3`（25 源 / 110 内核 / 24875 指令 / 静态 mmac=5）均受上述缺陷影响；静态 5 还叠加了 llc 重卷因素，**不代表矩阵核利用率，也不再作为性能依据**。

## 1. 离线套件总览（修正后）

| 指标 | 数值 |
|---|---:|
| 纳入审计 `.hip` 源 | 25 |
| 编译/审计通过（clean） | 25 |
| 失败源 | 0 |
| 仅宿主驱动（host-only） | 2：`gemm/gemm_bench.hip`、`lib/q4ops_smoke.hip` |
| 设备内核总数 | 110 |
| 反汇编解码指令总数 | 72500 |
| `v_mfma`（标准 ROCm mAI） | 0（静态参考值） |
| `v_mmac`（DCU 矩阵核） | 静态 32（参考值），全部来自 `gemm/gemm_dumma.hip`；IR 层调用点 32 + 1 声明 = 33，矩阵核被使用；静态条数非利用率指标 |
| `v_pk_fma`（打包 FMA） | 286（静态参考值） |
| `v_pk_mul`（打包乘） | 304（静态参考值） |
| FMA 家族（`v_fma`+`v_fmac`） | 474（静态参考值） |
| `v_dot*` / `v_mac` | 0 / 0 |
| `ds_*`（LDS 访存指令） | 2188（静态参考值；归类见 §4.2） |
| `global_load*` | 938（静态参考值） |

> 套件内 `v_mmac=32` 是离线两段式 llc 保留展开的静态快照；生产/重卷代码生成路径静态条数可能为个位数。两者都不参与利用率判断。矩阵核使用与否以 IR 调用点为准（DUMMA 探针 IR 32 个 mmac 调用点）。

## 2. 生产库实测（libq4moe.so，解包 `.hip_fatbin`）

> 这是已交付的 registry 候选二进制，不是本次离线新编译产物；数据来自已解包的 `$HOME/moe_dev.s`（未重新解包）。

| 项 | 值 |
|---|---:|
| 解包内核数 | 9（1 × `gemv_m1` + 8 × `moe_fused<bits,batch>`） |
| 解码指令总数 | **2874** |
| `v_pk_fma_f32`（矩阵乘承载指令） | **74 条，占 2.57%** |
| `v_pk_mul_f32` | 74 条，占 2.57% |
| `v_pk_add_f32` | 140 条，占 4.87% |
| `v_mmac` / `v_mfma` / `v_dot*` / `v_mac` | **0 / 0 / 0 / 0** |
| 签名 | **FP16（`__half`）** |

**一句话答案：生产 `libq4moe.so` 的 2874 条指令中，矩阵乘由 `v_pk_fma_f32` 承担（74 条，2.57%），叠加 74 条 `v_pk_mul_f32`；未使用任何矩阵核（`v_mmac`/`v_mfma` 均为 0）。**

### 2.1 正确性风险（比性能更严重）

- `libq4*.so` 三个候选库（gemv/moe/gdn）内核签名全部为 `__half`（FP16）。**在 BF16 模型下若经 registry 启用，输入解释错配即为数值错误**，不能当作可用的 BF16 优化路径。
- 这些库在 registry 中为候选（`b01.gemv_dispatch` / `b04.moe_grouped` / `b05.gdn_decode`），`default_policy=AUTO`，但 gfx936 验收记录 `correct=False / stable=False / perf_ok=False`（"gfx936 hardware run not performed"），**当前不在生产默认执行路径上**。
- 生产 MoE 默认路径是 vLLM `vendor_patches/vllm_fl/ops/fused_moe`（CachedOp → vllm_fl dispatch，Triton/FlagGems），与 `libq4*.so` 候选是两条独立路线。

## 3. 逐源结果（按指令数降序）

路径角色：`registry-candidate` = 对应 `libq4*.so` 候选库；`implementation-component` = 候选库背后的设备实现组件；`offline-only` = 未入 registry 的离线探针。

| 源 | 路径角色 | 签名 | 内核 | 指令 | mmac | pk_fma | pk_mul | FMA族 | ds | 最大VGPR | 最大SGPR | LDS(B) | 私有段(B) | VGPR溢出 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mtp/verify_multi.hip | implementation-component | fp16 | 20 | 39243 | 0 | 0 | 0 | 0 | 1042 | 256 | 85 | 32 | 304 | 72 |
| fuse/fuse_ops.hip | implementation-component | fp16 | 7 | 5130 | 0 | 8 | 8 | 144 | 125 | 59 | 69 | 128 | 0 | 0 |
| gdn/gdn_ops.hip | implementation-component | fp16 | 7 | 3449 | 0 | 51 | 18 | 57 | 53 | 74 | 72 | 2048 | 400 | 0 |
| lib/q4moe_api.hip | registry-candidate | fp16 | 9 | 3254 | 0 | 74 | 74 | 0 | 210 | 127 | 61 | 256 | 0 | 0 |
| moe/moe_grouped.hip | implementation-component | fp16 | 9 | 3254 | 0 | 74 | 74 | 0 | 210 | 127 | 61 | 256 | 0 | 0 |
| lib/q4gdn_api.hip | registry-candidate | fp16 | 6 | 3024 | 0 | 51 | 18 | 51 | 35 | 74 | 70 | 2048 | 400 | 0 |
| diag/router_diag.hip | implementation-component | fp16 | 4 | 2082 | 0 | 0 | 0 | 2 | 83 | 59 | 70 | 4096 | 0 | 0 |
| qsa/attn64.hip | implementation-component | fp16 | 3 | 1855 | 0 | 0 | 0 | 100 | 52 | 105 | 86 | 0 | 0 | 0 |
| gemv/gemv_bench.hip | implementation-component | fp16 | 8 | 1751 | 0 | 16 | 16 | 0 | 71 | 59 | 64 | 128 | 0 | 0 |
| gemm/gemm_dumma.hip | offline-only | bf16 | 1 | 1597 | 32 | 0 | 0 | 0 | 70 | 243 | 90 | 18944 | 0 | 0 |
| mtp/verify_tmpl.hip | implementation-component | fp16 | 4 | 1374 | 0 | 0 | 60 | 0 | 80 | 63 | 56 | 8192 | 0 | 0 |
| moe/moe_mlp.hip | implementation-component | fp16 | 5 | 1312 | 0 | 0 | 0 | 75 | 17 | 57 | 68 | 14336 | 0 | 0 |
| ple/ple_mtp.hip | implementation-component | fp16 | 7 | 1233 | 0 | 0 | 4 | 43 | 0 | 44 | 58 | 0 | 0 | 0 |
| diag/router_fp32.hip | implementation-component | fp16 | 3 | 942 | 0 | 0 | 4 | 0 | 36 | 80 | 60 | 1024 | 0 | 0 |
| lib/q4gemv_api.hip | registry-candidate | fp16 | 3 | 593 | 0 | 6 | 6 | 0 | 26 | 59 | 61 | 128 | 0 | 0 |
| diag/router_v2.hip | implementation-component | fp16 | 2 | 526 | 0 | 0 | 4 | 0 | 39 | 63 | 60 | 1024 | 0 | 0 |
| qsa/qsa_ops.hip | implementation-component | fp16 | 2 | 434 | 0 | 4 | 4 | 0 | 14 | 47 | 62 | 32 | 0 | 0 |
| bench/bw_bench.hip | implementation-component | unknown | 4 | 390 | 0 | 0 | 0 | 0 | 0 | 46 | 54 | 0 | 0 | 0 |
| mtp/fc_rows.hip | implementation-component | fp16 | 2 | 354 | 0 | 0 | 12 | 0 | 13 | 45 | 55 | 4096 | 0 | 0 |
| moe/expert_pipe.hip | implementation-component | fp16 | 1 | 221 | 0 | 2 | 2 | 0 | 12 | 59 | 61 | 128 | 0 | 0 |
| ple/ngram_transfer.hip | implementation-component | fp16 | 1 | 213 | 0 | 0 | 0 | 0 | 0 | 43 | 58 | 0 | 0 | 0 |
| mtp/state_v2.hip | implementation-component | fp16 | 1 | 174 | 0 | 0 | 0 | 2 | 0 | 64 | 58 | 0 | 0 | 0 |
| ple/ngram_host.hip | implementation-component | fp16 | 1 | 95 | 0 | 0 | 0 | 0 | 0 | 47 | 52 | 0 | 0 | 0 |
| gemm/gemm_bench.hip | implementation-component | fp16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| lib/q4ops_smoke.hip | implementation-component | fp16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## 4. 寄存器压力与溢出

### 4.1 VGPR 最高的内核

| VGPR | SGPR | 指令 | LDS(B) | 私有段(B) | VGPR溢出 | 源 / 内核 |
|---:|---:|---:|---:|---:|---:|---|
| 256 | 85 | 2126 | 0 | 304 | 72 | verify_multi `v_regx<i8><32><8>` |
| 243 | 90 | 1597 | 18944 | 0 | 0 | gemm_dumma `gemm_bf16_dumma_kernel` |
| 224 | 85 | 2055 | 0 | 0 | 0 | verify_multi `v_regx<i8><32><4>` |
| 224 | 85 | 2055 | 0 | 0 | 0 | verify_multi `v_regx<i8><16><4>` |
| 221 | 78 | 1052 | 0 | 0 | 0 | verify_multi `v_regx<i4><32><4>` |
| 221 | 78 | 1051 | 0 | 0 | 0 | verify_multi `v_regx<i4><64><4>` |
| 156 | 83 | 1974 | 0 | 0 | 0 | verify_multi `v_tile<i8><32/16>` |
| 142 | 83 | 6470 | 0 | 0 | 0 | verify_multi `v_wave16<i8><128>` |

- **溢出告警**：`v_regx<i8><32><8>` 达到 VGPR 上限 256，`vgpr_spill=72`、私有段 304 B；其余高 VGPR 内核 `vgpr_spill=0`。
- `gemm_bf16_dumma_kernel` VGPR 243 / SGPR 90，未溢出；距 256 上限仅 13 VGPR，扩大分块/累加器前需复核寄存器预算。
- 套件私有段最大 400 B（gdn_decode 系列），远低于 32 KiB 告警阈值。

### 4.2 LDS 使用

| LDS(B) | 源 / 内核 |
|---:|---|
| 18944 | gemm_dumma（128×128 分块，单份 A/B 经 LDS 暂存，非双缓冲） |
| 14336 | moe_mlp `mlp_fused` |
| 8192 | verify_tmpl 4 实例 |
| 4096 | router_diag `topk8_par`、fc_rows `fc2_row` |
| 2048 | gdn_decode 系列、fc_rows `fc1_row` |

gfx936 每工作组 LDS 上限需在真机/平台手册最终核实；当前最大 18944 B，未见越界迹象。

**`ds_` 计数与 LDS 归类说明**：离线两段式反汇编里 DUMMA 探针的共享内存访问走 `ds_read`/`ds_write`（70 条 `ds_`）；在其他代码生成路径下，共享内存引用也可能被 lowering 成 `flat_load`/`flat_store` 形式，此时 `ds_` 计数读为 0。**`ds_=0` 是地址空间发射形式的代码生成选择，不代表"LDS 未使用"或访存路径退化**，不能据此判定为缺陷；是否真正使用 LDS 应以源码 `__shared__` 声明与 IR `addrspace(3)` 为准。

## 5. 访存宽度与标量退化（静态）

- 套件 `global_loads=938`；加载以 `flat_load_dword(x2/x4)`、`global_load_dwordx4`、`flat_load_ushort` 混合，半精度仍有单元素 `ushort` 搬运。
- 算术侧：生产/离线套件的打包乘加集中在 `v_pk_fma_f32`/`v_pk_mul_f32`/`v_pk_add_f32`；`v_dot2/v_dot4`、`v_pk_fma`（f16/bf16 打包）、`v_mac` 全部为 0。
- 矩阵核 IR 调用仅出现在 `gemm_dumma` 一条离线 GEMM 探针上；生产 `libq4*.so` 未用任何矩阵核。静态 `v_mmac` 条数不作为利用率判据。
- 以上为静态特征；是否构成带宽/算力瓶颈需真机 profiling（待真机验证）。

## 6. 给后续优化的优先线索

1. **`mtp/verify_multi.hip`**：单源 39243 条（占套件 54%），含唯一 256-VGPR 溢出内核，首要寄存器/指令膨胀目标。
2. **`gemm/gemm_dumma.hip`**：唯一在 IR 层发出 mmac 调用的探针，离线快照 VGPR 243 / LDS 18944 B；扩展前先核预算。注意它已降级为候选实现，主线矩阵能力优先复用 BoltOPs 已覆盖范围，不重复造轮；静态寄存器/指令数为参考值，真实占用率需真机 profiling。
3. **gdn_decode 系列**：指令密集、私有段 400 B、LDS 2048 B，向量载聚合与 LDS 分块可优先优化。
4. **正确性前置**：`libq4*.so` 为 FP16 签名，BF16 模型下不得启用；任何候选库接入前先补 dtype 匹配与 gfx936 验收记录。
