# A06 矩阵核专项结论（gfx936：DCU `v_mmac`，标准 `v_mfma` 不可用）

- 离线审计基线作业：`1397824`（[REDACTED_CLUSTER]，8C/24G，COMPLETED 0:0，40s），q4main HEAD `b153e53`；生产仓 `/public/home/ac9nhstknb/qwen4_vllm` HEAD `05dcde6`。
- 重卷证据作业：`1397913`（[REDACTED_CLUSTER]，8C/24G，COMPLETED 0:0，4s），复核 llc 各优化级别下静态 `v_mmac` 条数。
- 生产库证据：`acceptance/evidence/hsaco_gfx936/production_libq4moe.json`（解包 `$HOME/moe_dev.s`，未重新解包）。
- 口径：IR 调用点 / 反汇编 / 内置 lowering 为**离线静态已验证**；真实吞吐、占用、数值正确性**待真机验证**。

> **静态计数口径警示（务必先读）**：本报告所有 `inst_total`、`v_mmac`、`v_mfma`、`ds_` 等均为**静态快照参考值**，不是性能或利用率指标。静态指令条数受 llc 循环重卷（re-roll）/展开、代码生成路径与优化级别影响；**不同内核、不同构建之间不可直接比较，更不能用作矩阵核利用率指标**。矩阵核是否被使用、利用率高低，只能由真机上的动态发射量 / FLOP 折算判定（见 §5.5）。

## 0. 一句话结论

**生产 `libq4moe.so` 的 2874 条指令中，矩阵乘由 `v_pk_fma_f32` 承担（74 条，占 2.57%），`v_mmac`/`v_mfma`/`v_dot`/`v_mac` 全部为 0；该库是 FP16（`__half`）签名的 registry 候选，未通过 gfx936 验收、不在生产默认路径上。** gfx936 后端不开放标准 ROCm `v_mfma`；DCU 自有矩阵方言为 `v_mmac`。自研探针 `gemm_dumma.hip` 在 IR 层确实发出了 mmac 矩阵核调用（矩阵核被使用），但其静态 `v_mmac` 条数只是代码生成快照，**不能用来判断矩阵核利用率是否达标**。

---

## 1. 生产库实测（硬口径，二进制解包）

| 项 | 值 | 证据 |
|---|---:|---|
| 解包内核数 | 9（1 `gemv_m1` + 8 `moe_fused<bits,batch>`） | production_libq4moe.json |
| 解码指令总数 | **2874** | 同上 |
| `v_pk_fma_f32`（矩阵乘承载） | **74（2.57%）** | 同上 |
| `v_pk_mul_f32` | 74（2.57%） | 同上 |
| `v_pk_add_f32` | 140（4.87%） | 同上 |
| `v_mmac` / `v_mfma` / `v_dot*` / `v_mac` | **0 / 0 / 0 / 0** | 同上 |
| 签名 | **FP16（`__half`）** | 符号名 `PK6__half` |
| `libq4moe.so` sha256 | `5e650aaa…105bfe51` | 同上 |

### 1.1 正确性风险（优先级高于性能）

- 三个候选库 `libq4gemv/libq4moe/libq4gdn.so` 内核签名全部为 `__half`。**BF16 模型下若 registry 启用，输入按 FP16 解释即数值错误**；在补齐 dtype 匹配与 gfx936 验收记录前，不得作为 BF16 优化路径上线。
- registry 记录：`b01.gemv_dispatch` / `b04.moe_grouped` / `b05.gdn_decode`，`default_policy=AUTO`，但 gfx936 验收 `correct=False / stable=False / perf_ok=False`（"gfx936 hardware run not performed"）。**当前不在生产默认执行路径**。
- 生产 MoE 默认路径：vLLM `vendor_patches/vllm_fl/ops/fused_moe`（CachedOp → vllm_fl dispatch，Triton/FlagGems），与 `libq4*.so` 候选相互独立。BoltOPs（HYGON-AI/BoltOPs）已按 gfx936 实测调好且 `fused_experts` 与 vLLM `fused_experts_impl` 逐参数对齐，可直接对接该调用点；自研 `gemm_dumma.hip` 已降级为候选实现，不重复造 BoltOPs 已覆盖的轮子。

## 2. (a) gfx936 后端到底有没有标准 MFMA？

### 2.1 特性声明（`llc -mattr=help`）

```
gfx936-insts   - Additional instructions for GFX936.
mai-insts      - Has mAI instructions.                          # 标准 ROCm mAI / v_mfma
mmop2-insts    - Has v_mmac_f32_16x16x16_f16 / v_mmac_f32_16x16x16_bf16 / ...
mmop3-insts / mmop64-insts / mmop-insts - 其余 DCU MMAC 变体
bowen-mls / hcu-mls - matrix_load_b8 / matrix_load_b16
```

`mai-insts` 不在 gfx936 默认指令集包内；DCU 矩阵能力由 `mmop2/mmop3` + `matrix_load` 提供。

### 2.2 llvm-mc 实测汇编（`-triple=amdgcn-amd-amdhsa -mcpu=gfx936`）

```
v_mfma_f32_16x16x16_f16 v[0:3], v[4:7], v[8:11], v[0:3]
  error: instruction not supported on this GPU            [rc=1]
v_mfma_f32_32x32x8_f16 ...
  error: instruction not supported on this GPU            [rc=1]
v_mmac_f32_16x16x16_f16 ...
  error: invalid operand for instruction                 [rc=1]   # 特性已开，操作数契约不符
v_dot2_f32_f16 v0, v1, v2, v3                            [rc=0]
v_dot4_i32_i8  v0, v1, v2, v3                            [rc=0]
```

- `v_mfma` 报 not supported；`v_mmac` 报 invalid operand（特性在、操作数布局不符）。对照组 `v_mmac` 在 gfx906/gfx90a/gfx942 上均 not supported，印证 mmop2 为 gfx936（DCU）专属。
- 强制叠加 `-mattr=+mai-insts` / `+gfx90a-insts` 后 `v_mfma` **仍被拒**，说明门禁深于特性开关，标准 mAI 无法靠加选项在 gfx936 打开。

### 2.3 内建门控（DTK 头文件 / BuiltinsAMDGPU.def）

- `$Q4DTK/include/du_mma.hpp:67`：`#define __DU_MMA_F32_16x16x16BF16(a,b,c) __builtin_amdgcn_mmac_f32_16x16x16bf16((a),(b),(c))`（`__gfx936__` 分支）。
- 后端内建名：`llvm.amdgcn.mmac.f32.16x16x16bf16`（及 `16f16` 变体），对应汇编 `v_mmac`。
- 预处理器实测 gfx936 目标 `__gfx936__=1`、`__AMDGCN_WAVEFRONT_SIZE=64`。

## 3. (b) llvm-mca 是否有 gfx936 调度模型？

**没有。** 同一段 100 条 `s_nop` 程序在 gfx936/gfx90a/gfx942 上给出完全相同的通用回退：

```
Dispatch Width 1   uOps Per Cycle 0.99   IPC 0.99   Block RThroughput 1.0
```

无 gfx936 专属流水线宽度/资源表；离线不能用 mca 估真实周期/占用，此类判断必须真机 profiling。注意 mca 三元组参数为 `--mtriple=amdgcn-amd-amdhsa`（非 `-triple`）。

## 4. (c) 旧审计 `v_mfma=0` / mmac 计数偏低的根因归类

| 候选 | 判定 | 证据 |
|---|---|---|
| (i) 源码没用矩阵核 | **部分成立** | 110 个离线内核中 109 个为朴素 FMA/规约；仅 `gemm_dumma` 一条离线探针在 IR 层发出 `v_mmac`；生产 `libq4*.so` 矩阵乘走 `v_pk_fma_f32`。 |
| (ii) 调了 mfma 内置但后端静默退化 | **不成立** | 后端对 `v_mfma` 编译/汇编期显式报错拒绝；`v_mmac` 内建可正常 lowering（探测内核、DUMMA 探针），无静默退化。 |
| (iii) 语法/编译选项问题 | **不成立** | 两段式 `-emit-llvm`→`llc` 流程可用；`v_dot2/v_dot4` 同选项可汇编；强制 `+mai-insts` 仍被拒。 |
| (iv) gfx936 后端不暴露标准 MFMA | **成立** | `mai-insts` 不在 gfx936 包；MC 拒绝标准 `v_mfma`；叠加特性仍拒绝。 |

**旧"矩阵核未使用"表象的直接成因是审计口径错误**：旧器 `-O0` 未展开、地址正则只认小写十六进制（大写 `A–F` 指令行被丢弃）、且只匹配 `v_mfma`。需特别强调：修正后离线套件里出现的静态 `mmac=32` 只是**静态快照参考值**，不代表矩阵核利用率；真实状态为 **(i) 覆盖率极低 + (iv) 标准 mAI 未开放**，既非静默退化，也非选项语法错误。

## 5. (d) `gemm_dumma` 有界诊断

### 5.1 标准 `v_mfma`：本目标不可用，主路径不要尝试

标准 ROCm mAI（`v_mfma_f32/i32/f64`、bf16/fp8 mAI）在 gfx936 + DTK 26.04 上无法汇编/lowering；换写法、换 `-mattr` 均不能解除。

### 5.2 IR 层：矩阵核确实被使用（证据链）

诊断对象：`ops/gfx906/src/gemm/gemm_dumma.hip`（`gemm_bf16_dumma_kernel`）。IR 取自离线基线作业工作目录 `$HOME/q4work/a06-manifest-1397824/gemm_gemm_dumma.ll`。

| IR 项 | 数值 | 证据 |
|---|---:|---|
| `llvm.amdgcn.mmac` 调用点（`tail call contract …`） | **32** | IR 行 1225–1292，连续直线块，内层 kk/i/j 循环在 IR 已展开 |
| `llvm.amdgcn.mmac` `declare` 声明 | **1** | IR 行 1317 |
| mmac 引用总数（调用点 + 声明） | **33** | 探测脚本 `reroll_probe.py` 复核：`call_sites=32, declares=1, total=33` |
| 外层 K 循环 | 保留为运行时循环 | 循环头 `%409`（preds `%945,%19`），累加器经 phi 跨迭代传递；32 个 mmac 调用位于循环体内 |

**结论：IR 层矩阵核被实际调用，矩阵核不是摆设。** 内层 4×4 累加片 × 2 个 kk(K/16) 步在 IR 已展开；外层 `k0`（按 BK=32 分块）仍为运行时循环。

### 5.3 静态反汇编：条数是代码生成快照，不是利用率指标

离线两段式工具链（`clang++ -emit-llvm` → `llc -march=amdgcn -mcpu=gfx936`）重卷作业 `1397913` 复核各 llc 优化级别：

| llc 级别 | 静态指令数 | 静态 `v_mmac` | `ds_` | flat_load | flat_store |
|---|---:|---:|---:|---:|---:|
| default | 1597 | 32 | 70 | 0 | 0 |
| `-O0` | 5992 | 32 | 72 | 0 | 0 |
| `-O1` | 1639 | 32 | 72 | 0 | 0 |
| `-O2` | 1597 | 32 | 70 | 0 | 0 |
| `-O3` | 1597 | 32 | 70 | 0 | 0 |

- 离线两段式下，静态 `v_mmac=32`（16 个累加片 × 2 个 kk 步）在各优化级别均被 llc 保留展开；外层 `k0` 循环仍为回边（反汇编 `0x10E4` `s_cbranch_scc1`），32 条静态 mmac 随外层循环在运行时重复执行。
- **生产/rolled 代码生成路径实测静态 `v_mmac=5`**：llc 把内层循环重卷（re-roll）后，循环体保留 1 条 mmac，运行时按循环次数重复发射；该数字来自生产构建口径，离线两段式未能复现。静态 5 与静态 32 都**只是代码生成快照**：同一份代码在不同代码生成路径/优化级别下静态条数可在个位数到数十之间变化，**与矩阵核利用率无关，不能作为"达标"判据**。
- 历史上旧器把静态 5 归为正则丢行造成的假象，这一口径不再沿用：5 与 32 的差异主要是重卷/展开与统计口径问题，旧器同时还存在大小写地址正则漏统；两类问题都不构成源码缺陷。

### 5.4 `du_mma_sync` 是否 noinline（文件:行 + 宏原文）

- 声明宏：`$Q4DTK/include/du_mma.h:13` 与 `$Q4DTK/include/du_mma.hpp:8`
  ```cpp
  #define __DU_MMA_DEVICE_DECL__ static __device__ __inline__
  ```
- 全部 `du_mma_sync` / `du_load_matrix_sync` / `du_store_matrix_sync` 重载均带该宏；两个头文件内**不存在** `noinline`、`__attribute__((noinline))`、`__forceinline__` 任何字样（grep 全空）。
- 内联实测：离线反汇编 DUMMA 内核只出现 1 个函数符号，mmac 指令全部位于该内核符号内，没有独立的 mmac outlined 克隆。弱内联 `__inline__` 在本场景已生效。

**诊断结论：未发现 noinline/内联阻断，也没有需要在源码侧修复的内联问题。** 静态 mmac 条数是 llc 重卷/展开的正常代码生成行为，**不需要改 `gemm_dumma.hip` 或 DTK 头文件**；若真机上观察到 outlined 调用，再评估 `__forceinline__` 或显式展开 fragment 数组 + `#pragma unroll` 预算（当前无需此步）。

### 5.5 正确的性能度量方式（替代静态计数）

**静态指令数/静态 mmac 条数不能衡量"加速"。** 对比两条路径必须按**动态执行量**与 **FLOP 折算**：

- **FMA 回退路径**（128×128 分块）：动态执行 `128×128×K` 次标量 FMA，每次 FMA ≈ 2 FLOP；块级 FLOP ≈ `2 × 128 × 128 × K`。
- **DUMMA 矩阵核路径**：4 个 wave；每个 wave 每个 kk(K/16) 步发射 **16 次 mmac**（4 fa × 4 fb），每个 BK=32 块 2 个 kk 步 = 32 次/wave/块；沿 K 维度共 `K` 次 mmac/wave。一次 16×16×16 mmac = 4096 MAC = **8192 FLOP/wave**。
- 指令侧折算参考：一次 `v_pk_fma_f32` ≈ 2 FLOP/线程×lane；一次 16×16×16 mmac = 8192 FLOP/wave。**两条路径按动态 FLOP 折算的比值才是"加速比"**；该比值必须在真机上用周期、发射量或 FLOP 计数器实测，离线静态条数不参与折算。

**DUMMA 真正要优化的目标**（不是去凑静态 mmac 条数）：

1. **K 循环软件流水线**：LDS 双缓冲、下一块 A/B 载入与当前块 mmac 重叠，隐藏访存延迟。
2. **`ds_read` 搬移与 `waitcnt` 平衡**：减少 `s_waitcnt` 过度停顿，按依赖分组放行。
3. **LDS bank conflict**：聚合 `dwordx2/x4` 宽载，消除分片冲突。
4. **tail / 边界处理**：非 64 倍数形状当前回退 FMA；尾块的载入/写回向量化与掩码处理。

### 5.6 过渡优化路线（不依赖矩阵核，可先行）

1. **点积指令**：`v_dot2_f32_f16`、`v_dot4_i32_i8` gfx936 可汇编，可作小通道聚合点积过渡（数值/吞吐待真机）。
2. **打包算术**：生产已用 `v_pk_fma_f32`/`v_pk_mul_f32`/`v_pk_add_f32`；f16/bf16 `v_pk_fma` 可用性待后端/头文件确认。
3. **访存向量化**：减少单元素 `ushort` 搬运，聚合 `dwordx2/x4` 宽载，压低标量地址计算。
4. **矩阵核接入**：主线优先对接 BoltOPs 已覆盖的 `fused_experts`；自研 DUMMA 仅作候选，扩分块前先核 VGPR/LDS 预算（离线快照：VGPR 243 / SGPR 90 / LDS 18944 B）。

## 6. 待真机验证清单

- [ ] `gemm_bf16_dumma_kernel` 及 mmac 变体在真实 gfx936 DCU 上的数值正确性（bf16 输入、fp32 累加、fp32 输出；容差见 `acceptance/checks_a06/dumma_shapes.json` 与 `ref_gemm_dumma.py`）。
- [ ] 真机周期、`waves_per_eu`、占用率、动态 mmac 发射量、LDS bank 冲突；mca 无调度模型，离线不可替代。
- [ ] `matrix_load_b8/b16`、`ds_read_m*` 矩阵访存的合法寄存器布局与接入方式。
- [ ] DTK 是否提供 MMAC 封装头/库；裸内置 ABI 目前仅 f32x8 与 bf16 16×16×16 一路在离线打通。
- [ ] `libq4*.so` FP16 签名在 BF16 模型下的错配风险复测；任何 registry 启用前补齐 dtype 匹配与 gfx936 验收记录。
- [ ] 全部离线结论未加载真实模型权重；真机按 `dumma_shapes.json` 对齐/负向/K 边界用例集中执行。
