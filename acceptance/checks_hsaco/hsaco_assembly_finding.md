# gfx936 离线 HSACO 汇编阶段取证：`.amdgcn` 缺失根因 + BoltOPs MoE 内核矩阵核证据

- 作业分区：`[REDACTED_CLUSTER]`，`--cpus-per-task=8 --mem=24G --gres=none --time=00:40:00`，**未申请任何 GPU/DCU，未加载权重，未启动内核**。
- 审计性质：**离线编译**（Triton 出 IR → HCU `llc` 出 relocatable 对象 → `llvm-objdump` 反汇编）。不代表真机验收，数值与性能待真机验证。
- 最终作业：**Job 1397924**（`COMPLETED 0:0`，Elapsed 00:00:46，8 CPUS），运行时 HEAD `bf74b596612e48272a41383c146a16a7c42b8c28`；收口时仓库 HEAD `f43a834b7bc29ad156d1ac4e080abf4c3f0f987d`。
- 过程迭代（均为探针自身脚本问题，非环境阻塞；未跑真机）：1397903 探针 `Path(str)` 类型错误 FAILED 1:0；1397916 未解开 `@triton.heuristics` 包装，编译期 AttributeError；1397924 取证通过。

## 1. 结论（三句话）

1. **`.amdgcn` 缺失根因**：triton HCU 后端 `make_amdgcn` 把一组 HCU 专用 LLVM 开关（`-mllvm=-check-valu-data-forward-hazards=0`、`-mllvm=-disable-cluster-lds-memops=true`、`-mllvm=-hcu-pre-emit-load-store-opt=false`、`-mllvm=-support-768-vgprs=true`）交给了 `$TRITON_HIP_CLANG_PATH` 指定的 clang；本环境该变量指向 `dtk-26.04/llvm/bin/clang`（通用 LLVM17），**不认这些 HCU 开关**。选项解析在代码生成前中止，clang 不写 `-o` 目标汇编文件即退出（容器内 rc=0），triton 随后 `open(asm_file)` 抛 `FileNotFoundError`，包装成 `HSACOError: File operation failed: .../tmp/*.amdgcn`。换用 HCU fork `dtk-26.04/aillvm/bin/clang-18`（LLVM18）带同一组开关即可出汇编；离线也可绕过 clang，直接用 HCU `llc` 喂 `.llir`。
2. **官方 BoltOPs MoE 内核在 gfx936 上用了矩阵核**：基线形状配置（E256/N512/K2048/topk8、BF16、BLOCK_M16/N64/K128）IR 层检出 **8 个 `llvm.hcu.mmac.f32.16x16x16.bf16` 调用点、0 个 `hcu.mfma`**；HCU llc 汇编后静态 **8 条 `v_mmac_f32_16x16x16_bf16`**（静态条数受 llc re-roll 影响，仅作参考，不代表动态占比）。M=1 decode 配置 IR 层 0 个 mmac，被标量化为 `v_fmac`。
3. **对比生产 `libq4moe.so`**：既有离线 HIP 源审计中 q4moe 核 **`v_mmac=0`、`v_mfma=0`**（0 即确实没有矩阵核调用点，可靠证据）；本次未从 `.so` 的 `.hip_fatbin` 段直接解码（host `.text` 仅 stub）。`v_pk_fma=74` 为静态条数、不代表动态占比，不能据此推断矩阵乘占比。

## 2. 复现与命令行留证

### 2.1 复现路径
最小 BF16 `tl.dot` 内核经 `triton.compiler.compile(ASTSource(...), target=GPUTarget("hip","gfx936",64))` 离线编译，在 HCU 后端 amdgcn 汇编阶段失败。

报错原文（容器内，Job 1397924 日志 / `hsaco_report.json`）：

```
File operation failed: [Errno 2] No such file or directory: '/tmp/tmpcouufem6.amdgcn'
HSACOError("File operation failed: [Errno 2] No such file or directory: '/tmp/tmpcouufem6.amdgcn'")
```

### 2.2 失败时 clang 完整命令行（探针 subprocess 追踪记录）

```
/public/software/compiler/dtk-26.04/llvm/bin/clang \
  -target amdgcn-amd-amdhsa -mcpu=gfx936:xnack- -O3 \
  -mllvm=-check-valu-data-forward-hazards=0 \
  -mllvm=-disable-cluster-lds-memops=true \
  -mllvm=-hcu-pre-emit-load-store-opt=false \
  -mllvm=-support-768-vgprs=true \
  <临时 .ll> -S -o <临时 .amdgcn>
```

stderr（尾部，容器内 rc=0，未产出目标文件）：

```
clang (LLVM option parsing): Unknown command line argument '-check-valu-data-forward-hazards=0'.  Try: 'clang (LLVM option parsing) --help'
clang (LLVM option parsing): Did you mean '--check-dp-addrspace=0'?
clang (LLVM option parsing): Unknown command line argument '-disable-cluster-lds-memops=true'.  Try: 'clang (LLVM option parsing) --help'
clang (LLVM option parsing): Did you mean '--disable-atomic-lds-opt=true'?
```

### 2.3 工具链对照实验（同一份缓存 `.llir`，CPU 节点离线）

| 变体 | 工具 | HCU 开关 | rc | 产出 | 大小 |
|---|---|---|---|---|---|
| clang17 + triton 开关 | `llvm/bin/clang` (LLVM17) | 全带 | 0 | **否** | 0 B |
| clang17 无 HCU 开关 | `llvm/bin/clang` | 去掉 | 0 | 是 | 29562 B |
| clang18 + triton 开关 | `aillvm/bin/clang-18` (HCU LLVM18) | 全带 | 0 | 是 | 27303 B |
| llc17 对象 | `llvm/bin/llc` | — | 0 | 是 | 6816 B（**不识别 hcu.mmac，会静默标量化，mmac 计数不可用**） |
| llc18 对象 | `aillvm/bin/llc` | — | 0 | 是 | 5776 B（HCU 后端，`v_mmac` 正常下发） |

关键对照：同一份 `.llir`、同一个 clang17，**去掉 HCU `-mllvm` 开关就出汇编**；换 clang18 带全部开关也出汇编。触发点是开关不被 clang17 识别，而非路径、arch 串或缺 device-libs。

### 2.4 已排除的候选方向

- **输出路径 / `-o` 参数不一致**：排除。argv 中 `-o` 为绝对临时路径；同一命令换 clang18 即写出文件。
- **临时目录权限 / `/tmp` 跨节点**：排除。同节点同目录 clang18 写出 27303 B；`.llir` 已落 `TRITON_CACHE_DIR`。
- **arch 串不匹配（`gfx936:sramecc+:xnack-` vs `gfx936`）**：排除。命令行用 `-mcpu=gfx936:xnack-`；clang17 去掉 HCU 开关后同参数出汇编；llc 用 `-mcpu=gfx936` 出对象正常。
- **缺 OCML / device-libs 静默跳过**：排除。clang18 自动链接 `ocml/ockl.bc`，仅有 data-layout 警告；clang17 无开关路径同样成功。
- **triton 在无 GPU 时走跳过汇编的分支**：排除。失败发生在 amdgcn 阶段子进程调用；IR 已成功落缓存（见下）。
- **文件扩展名识别**：排除。triton 临时文件后缀为 `.ll`，clang 正确识别 IR；`.llir` 仅为缓存落盘名。

## 3. 最小 BF16 `tl.dot` 参考证据（IR 为主）

缓存 IR：`acceptance/checks_hsaco/evidence/minimal_dot.llir`（`_dot_kernel`，BLOCK_M32/N64/K32，BF16→FP32）。

- IR 层：`llvm.hcu.mmac.f32.16x16x16.bf16` **调用点 4**，`hcu.mfma` 0。
- 循环结构：K 循环头 `%131`，回边 `br i1 %208, label %131, label %._crit_edge`（IR 第 252 行）；4 个 mmac 调用点（222/223/232/233 行）均在该循环体内。
- HCU llc18 静态 ISA（降级参考）：`v_mmac_f32_16x16x16_bf16` **4**，`v_mfma=0`，`v_pk_fma=0`，`v_fma=0`，指令 358；VGPR 77 / SGPR 16 / LDS 0 / scratch 0。

## 4. BoltOPs `fused_moe_kernel` 两个配置（离线编译）

来源：`third_party/boltops/boltops/fused_moe/triton/moe_op.py` 的 `fused_moe_kernel`（`@triton.heuristics` 包装，ASTSource 取内层 jit 函数；启发式标志在探针内按源码 lambda 求值）。未申请设备、未加载权重。

### 4.1 配置 A：基线形状 E256 / N512 / K2048 / topk8（BF16）

constexprs：`BLOCK_SIZE_M=16, BLOCK_SIZE_N=64, BLOCK_SIZE_K=128, GROUP_SIZE_M=4, top_k=8, compute_type=bf16, MUL_ROUTED_WEIGHT=True`，其余量化/MLS/bias 关闭。内核符号 `fused_moe_kernel_bot`。

| 指标 | 值 | 口径 |
|---|---|---|
| IR `llvm.hcu.mmac` 调用点 | **8** | 主证据，IR 层 |
| IR `llvm.hcu.mfma` 调用点 | 0 | IR 层 |
| IR `llvm.amdgcn.mmac` | 0 | IR 层 |
| 循环结构 | 回边 `br i1 %exitcond.not, label %._crit_edge, label %442`（IR 772 行），8 个 mmac 在 K 循环体（718–725 行） | IR 片段留档于 `evidence/boltops_E256_N512_K2048.llir` |
| 动态 mmac 估算 | K/BLOCK_K = 2048/128 = **16 个 K 步**；每步 8 个 mmac 调用点 → **约 8×16 ≈ 128 次 mmac/CTA tile**（warp 级拆分未测，估算值） | 调用点 × K 步数；warp 映射待真机分析 |
| 静态 `v_mmac_f32_16x16x16_bf16` | **8** | 静态，受 llc re-roll 影响，仅参考 |
| 静态 `v_mfma` / `v_pk_fma` / `v_fma` / `v_fmac` | 0 / 0 / 0 / 0 | 静态，仅参考 |
| 静态指令总数 | 236 | HCU llc18 对象 |
| VGPR / SGPR | 176 / 31 | readelf 元数据 |
| LDS / scratch | 0 B / 0 B | readelf 元数据；ds_ 访问走 `ds_read/ds_write`，LDS 占用为 0 是元数据口径，不代表无片上访问 |

### 4.2 配置 B：M=1 decode（BLOCK_M=1）

constexprs：`BLOCK_SIZE_M=1, BLOCK_SIZE_N=64, BLOCK_SIZE_K=128, GROUP_SIZE_M=1`，其余同 A。

| 指标 | 值 | 口径 |
|---|---|---|
| IR mmac / mfma 调用点 | **0 / 0** | IR 层 |
| 静态 `v_fmac_f32_e32` | **128** | 静态；M=1 tile 下 `tl.dot` 被标量化为 FMA |
| 静态 `v_mmac` / `v_mfma` / `v_pk_fma` | 0 / 0 / 0 | 静态，仅参考 |
| 静态指令总数 | 244 | HCU llc18 对象 |
| VGPR / SGPR | 178 / 29 | readelf 元数据 |
| LDS / scratch | 0 B / 0 B | readelf 元数据 |

> 口径提醒：以上静态 ISA 条数受 llc 循环 re-roll / 指令选择影响，**不同内核之间不可比**，不能由静态 `v_mmac` 条数推断矩阵核利用率；"用没用矩阵核、用得多不多"以 IR 调用点 + 循环结构为准。M=1 配置的标量化是 tile 尺寸导致的代码路径选择，不代表该形状在真机上的效率。

## 5. 与生产 `libq4moe.so` 对比

- 既有离线 HIP 源审计（`acceptance/reports/a06-1397777`，23 源 / 109 核，clang+llc 同 CPU 节点下发）：q4moe 相关核 `v_mmac=0`、`v_mfma=0`。**生产库 IR/元数据中没有矩阵核调用点 → 确实未走矩阵核**（0 是可靠证据）。
- 本次未直接解码 `.so`：设备代码打包在 `.hip_fatbin` 段，host `.text` 仅 `__device_stub__` 与 host 包装；`llvm-objdump -d` 对 host ELF 不解码设备 ISA。库内 `v_pk_fma=74` 为静态条数、占比口径，**不代表动态执行占比**，不据此推断矩阵乘权重。
- 对照结论：**BoltOPs 基线形状 MoE 内核在 gfx936 的 IR 层发射了 HCU mmac（8 调用点/ K 步），生产 `libq4moe.so` 未发射任何 mmac/mfma 调用点**；两者矩阵核路径选择不同。

## 6. 阻塞点、已排除项与下一步

### 6.1 已排除
见 2.4（路径、目录权限、arch 串、device-libs、无 GPU 分支、扩展名）。另已排除"clang 退出非零被 `check=True` 吞掉"：容器内该 clang 路径 rc=0 且无产出文件，失败发生在后续 `open()`。

### 6.2 未取得 / 受限项
- 动态矩阵核利用率、warp 级 mmac 下发次数、实际时延：**待真机**（本作业 `--gres=none`，未碰卡）。
- BoltOPs tuned csv 中其他形状（N192/N384/N768、INT8/FP8 路径）的 IR 调用点未逐一展开；本次覆盖 BF16 基线形状 + M=1 decode 两个配置。
- `.so` fatbin 内设备代码未离线解包比对；对比依据为既有 HIP 源离线审计。

### 6.3 可执行下一步
1. **修复汇编链路**（任选其一，研发侧确认后落到构建/环境）：
   - 将 `TRITON_HIP_CLANG_PATH` 指向 `$Q4DTK/aillvm/bin/clang-18`（HCU LLVM18 fork，识别上述 `-mllvm` 开关）；或
   - 在 `llvm/bin/clang` 与 HCU LLVM18 开关之间对齐版本；
   - 离线审计旁路：IR 落缓存后直接 `aillvm/bin/llc -march=amdgcn -mcpu=gfx936 -filetype=obj`，不要再走 `llvm/bin/llc`（后者会把 `hcu.mmac` 静默标量化，给出 0 mmac 的误导结果）。
2. 真机侧：在 HCU 卡上对配置 A 跑 `fused_experts`，核对 `v_mmac` 下发密度、占用与时延，再与 `libq4moe.so` 的 FMA 路径做同形状对比。
3. 需要工具链 owner 确认：`llvm/bin` 与 `aillvm/bin` 两套 LLVM 的分工，以及 triton wheel 期望的 clang 版本（wheel 构建自 hcu-llvm22）。

## 7. 留档

- 探针：`acceptance/checks_hsaco/hsaco_probe.py`；作业脚本：`acceptance/checks_hsaco/run_hsaco.sbatch`
- IR/对象证据：`acceptance/checks_hsaco/evidence/`（`minimal_dot.llir`、`boltops_E256_N512_K2048.llir/.hcu18.o`、`boltops_M1_decode.llir/.hcu18.o`）
- 机器可读结果：`acceptance/checks_hsaco/hsaco_report.json`
- 作业：`1397924`（`[REDACTED_CLUSTER]`, 8 CPU, 24G, `--gres=none`, 00:00:46, `COMPLETED 0:0`）；过程迭代 1397903（脚本类型错误 FAILED）、1397916（heuristics 包装未解开）。
