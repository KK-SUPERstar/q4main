# A06 矩阵核专项结论（gfx936：DCU `v_mmac`，标准 `v_mfma` 不可用）

- 离线审计作业：`1397824`（[REDACTED_CLUSTER]，8C/24G，COMPLETED 0:0，40s），q4main HEAD `b153e53`；生产仓 `/public/home/ac9nhstknb/qwen4_vllm` HEAD `05dcde6`。
- 生产库证据：`acceptance/evidence/hsaco_gfx936/production_libq4moe.json`（解包 `$HOME/moe_dev.s`，未重新解包）。
- 口径：MC/反汇编/内置 lowering 为**离线静态已验证**；真实吞吐、占用、数值正确性**待真机验证**。

## 0. 一句话结论

**生产 `libq4moe.so` 的 2874 条指令中，矩阵乘由 `v_pk_fma_f32` 承担（74 条，占 2.57%），`v_mmac`/`v_mfma`/`v_dot`/`v_mac` 全部为 0；该库是 FP16（`__half`）签名的 registry 候选，未通过 gfx936 验收、不在生产默认路径上。** gfx936 后端不开放标准 ROCm `v_mfma`；DCU 自有矩阵方言为 `v_mmac`，目前仅在离线探针 `gemm_dumma.hip` 中出现 32 条，尚未进入任何生产库。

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

## 4. (c) 旧审计 `v_mfma=0` / mmac=5 的根因归类

| 候选 | 判定 | 证据 |
|---|---|---|
| (i) 源码没用矩阵核 | **部分成立** | 110 个离线内核中 109 个为朴素 FMA/规约；仅 `gemm_dumma` 一条离线探针用了 `v_mmac`；生产 `libq4*.so` 矩阵乘走 `v_pk_fma_f32`。 |
| (ii) 调了 mfma 内置但后端静默退化 | **不成立** | 后端对 `v_mfma` 编译/汇编期显式报错拒绝；`v_mmac` 内建可正常 lowering（探测内核实测 1 条、DUMMA 内核实测 32 条），无静默退化。 |
| (iii) 语法/编译选项问题 | **不成立** | 两段式 `-emit-llvm`→`llc` 流程可用；`v_dot2/v_dot4` 同选项可汇编；强制 `+mai-insts` 仍被拒。 |
| (iv) gfx936 后端不暴露标准 MFMA | **成立** | `mai-insts` 不在 gfx936 包；MC 拒绝标准 `v_mfma`；叠加特性仍拒绝。 |

**旧"矩阵核未使用"表象的直接成因是审计口径错误**：旧器 `-O0` 未展开、地址正则只认小写十六进制（大写 `A–F` 指令行被丢弃）、且只匹配 `v_mfma`。修正后离线套件 `mmac=32`、生产库 `pk_fma=74`。真实状态为：**(i) 覆盖率极低 + (iv) 标准 mAI 未开放**，既非静默退化，也非选项语法错误。

## 5. (d) 可操作结论与 `gemm_dumma` 有界诊断

### 5.1 标准 `v_mfma`：本目标不可用，主路径不要尝试

标准 ROCm mAI（`v_mfma_f32/i32/f64`、bf16/fp8 mAI）在 gfx936 + DTK 26.04 上无法汇编/lowering；换写法、换 `-mattr` 均不能解除。

### 5.2 DCU `v_mmac` 路径：编译期已打通

- 探测内核 `acceptance/gpu_offline/mmac_probe.hip`：`__builtin_amdgcn_mmac_f32_16x16x8f32` → 1 条 `v_mmac_16x16x8_f32`（VGPR 64 / SGPR 54 / scratch 128 B）。
- `gemm_bf16_dumma_kernel`（`ops/gfx906/src/gemm/gemm_dumma.hip`）实测（HEAD `b153e53`）：

| 项 | 值 |
|---|---:|
| 指令总数 | 1597 |
| `v_mmac_f32_16x16x16_bf16` | 32（4×4 累加片 × 2 个 K=16 步） |
| VGPR / SGPR | 243 / 90 |
| LDS | 18944 B |
| 私有段 / VGPR 溢出 | 0 B / 0 |
| wavefront | 64 |

### 5.3 `du_mma_sync` 是否 noinline（文件:行 + 宏原文）

- 声明宏：`$Q4DTK/include/du_mma.h:13` 与 `$Q4DTK/include/du_mma.hpp:8`
  ```cpp
  #define __DU_MMA_DEVICE_DECL__ static __device__ __inline__
  ```
- 全部 `du_mma_sync` / `du_load_matrix_sync` / `du_store_matrix_sync` 重载均带该宏；两个头文件内**不存在** `noinline`、`__attribute__((noinline))`、`__forceinline__` 任何字样（grep 全空）。
- 内联实测：DUMMA 内核反汇编只出现 **1 个函数符号**，32 条 `v_mmac` 全部位于该内核符号内，**没有独立的 mmac outlined 克隆**。即弱内联 `__inline__` 在本场景已生效。

**诊断结论：未发现 noinline/内联阻断。** 4×4×2=32 个 MMA 调用已全部展开并内联进内核；`v_mmac=32` 已达到 ≥32 目标。旧"mmac=5"是小写正则丢行的统计假象，不是 MMA 未展开。按本专项上限，**未修改 DTK 头文件、未改写 DUMMA 源码**；若后续真机上仍观察到 outlined 调用，再优先评估 `__forceinline__` 或显式展开 fragment 数组 + `#pragma unroll` 预算（当前无需此步）。

### 5.4 过渡优化路线（不依赖矩阵核，可先行）

1. **点积指令**：`v_dot2_f32_f16`、`v_dot4_i32_i8` gfx936 可汇编，可作小通道聚合点积过渡（数值/吞吐待真机）。
2. **打包算术**：生产已用 `v_pk_fma_f32`/`v_pk_mul_f32`/`v_pk_add_f32`；f16/bf16 `v_pk_fma` 可用性待后端/头文件确认。
3. **访存向量化**：减少单元素 `ushort` 搬运，聚合 `dwordx2/x4` 宽载，压低标量地址计算。
4. **矩阵核接入**：主线优先对接 BoltOPs 已覆盖的 `fused_experts`；自研 DUMMA 仅作候选，扩分块前先核 VGPR/LDS 预算（当前 243 VGPR、18944 B LDS）。

## 6. 待真机验证清单

- [ ] `gemm_bf16_dumma_kernel` 及 mmac 变体在真实 gfx936 DCU 上的数值正确性（bf16 输入、fp32 累加、fp32 输出；容差见 `acceptance/checks_a06/dumma_shapes.json` 与 `ref_gemm_dumma.py`）。
- [ ] 真机周期、`waves_per_eu`、占用率、LDS bank 冲突；mca 无调度模型，离线不可替代。
- [ ] `matrix_load_b8/b16`、`ds_read_m*` 矩阵访存的合法寄存器布局与接入方式。
- [ ] DTK 是否提供 MMAC 封装头/库；裸内置 ABI 目前仅 f32x8 与 bf16 16×16×16 一路在离线打通。
- [ ] `libq4*.so` FP16 签名在 BF16 模型下的错配风险复测；任何 registry 启用前补齐 dtype 匹配与 gfx936 验收记录。
- [ ] 全部离线结论未加载真实模型权重；真机按 `dumma_shapes.json` 对齐/负向/K 边界用例集中执行。
