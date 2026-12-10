# A11：gem5 / MGPUSim / 海光官方模拟器对 gfx936 的适用性评估

- 日期：2026-12-10
- 目标架构：海光 gfx936（CDNA 类，双卡 TP2）
- 口径：**只评估、不安装、不从零写模拟器**。本机（云主机 Debian 12 x86_64）
  与集群（登录节点 [REDACTED_HOST]，DTK-26.04 / AOMP-18.0-12 / LLVM 18.0.0）
  均已实际核查；命令与输出见附录 A。
- 状态标记：**已实测**（本机/集群命令输出）、**公开资料判断**（外部成熟工具
  通用能力，非本机实测）、**待真机验证**。

## 1. 结论（三选一）

**结论：(b) 只能做局部建模，不做 cycle-accurate 仿真。**

集群与本机均未安装 gem5、MGPUSim 或海光官方性能模拟器；现有 LLVM 工具链
里的 `llvm-mca` 虽能解析 `gfx936` 名字并映射 VALU/XDL 等通用资源大类，
但**没有 gfx936 专属调度表**，其延迟/派发宽度/吞吐为默认模型输出，不能用于
周期级或吞吐级性能预测。

可行的替代组合（离线阶段唯一可落地的建模手段）：

1. **Roofline 解析模型**：以 HBM 带宽、矩阵/向量算力峰值为参数，离线估算
   decode/prefill 的带宽上下界与算子瓶颈位，不做周期仿真。
2. **llvm-mca 静态参考**：仅用于静态 ISA 指令计数与通用 VALU/XDL 资源压力
   参考；**禁止**把其延迟（latency）、RThroughput、IPC 数字当作性能预测引用。
3. **真机计数器 + 实测指标**：rocprof / rocprofv2 / roctracer 采集真机
   利用率、显存、算子耗时、通信带宽；Decode tok/s、TTFT、Prefill 吞吐以
   真机实测为唯一依据（见 C07 采集框架与 `real_machine_runbook.md`）。

**不需要、也不从零开发一套完整的海光 GPU 模拟器**（与既定意见一致）。若
未来需要周期级建模，唯一可达路径是海光官方提供 gfx936 建模数据/调度表/
模拟器；社区工具不可达。

## 2. 已安装工具盘点（已实测）

| 工具 | 本机（云主机） | 集群登录节点 | 备注 |
|---|---|---|---|
| gem5.opt / gem5 | 未安装（PATH 无，`find /home/user` 无同名） | 未安装（PATH 无；`find /public/software -maxdepth 3` 与 home 目录无同名） | 见附录 A.1 / A.2 |
| MGPUSim（mgpusim / mgpusim.py） | 未安装 | 未安装（同上搜索为空；venv site-packages 无 sim 包） | 见附录 A.2 |
| 海光官方模拟器/建模工具 | 无 | DTK-26.04 顶层无 sim/emu/model 目录；`llvm-sim` 实为 *LLVM IR Similarity Visualizer*，非周期仿真器 | 见附录 A.3 |
| llvm-mca | 未安装（系统仅有 libllvm11/15 运行时，无 mca 工具） | 位于 `/public/software/compiler/dtk-26.04/aillvm/bin/llvm-mca`（LLVM 18.0.0） | 见附录 A.4 |
| rocprof / rocprofv2 / roctracer | — | 已安装（真机计数器/追踪，**不是模拟器**） | 真机性能采集用 |

## 3. 逐工具可仿真范围判定

### 3.1 gem5 —— 不可用于 gfx936（公开资料判断 + 本机/集群实测未安装）

- gem5 是体系结构模拟器，建模对象是 CPU 核（x86/ARM/RISCV/SPARC 等）、
  缓存与互联总线；**没有 GCN/AMD GPU 设备模型**，社区零星 GPU 实验模型不
  覆盖 CDNA 或海光 gfx936。
- 对 gfx936 要素的建模能力：CU/SIMD 阵列、wavefront 调度、VGPR/SGPR
  寄存器文件、LDS、HBM 容量/带宽冲突、MFMA/XDL 矩阵单元——**全部缺失**。
- 处置：不引入、不编译。

### 3.2 MGPUSim —— 不支持 gfx936（公开资料判断 + 集群实测未安装）

- MGPUSim（AMD Research）是面向 AMD CDNA/RDNA 数据中心 GPU 的周期级/
  功能模拟器，官方支持型号为 gfx908 / gfx90a / gfx940 / gfx941 / gfx942
  等；**发布列表不含海光 gfx936**。
- gfx936 的 HSA 运行时、内核 ABI、寄存器/调度表与上述 AMD 型号存在私有
  差异，直接套用其模型会给出不可信的周期与吞吐；且集群、本机均未安装，
  本轮不具备复用条件。
- 处置：不作为离线建模依赖；若未来海光开放兼容层，再评估是否接入。

### 3.3 海光官方模拟器 —— 未随 DTK 发布（已实测）

- DTK-26.04 顶层目录：`aillvm amdgcn bin cuda dcc dushmem hip hipblas …
  hsa include lib lib64 llvm miopen rccl rocprofiler roctracer share src`，
  无模拟器/仿真器/建模器目录。
- `aillvm/bin/llvm-sim` 经 `--help` 与 strings 核实为 IR 相似度可视化工具，
  不含周期/wavefront 仿真语义。
- 公开渠道未见 gfx936 周期模拟器发布。周期级建模若需要，须由海光官方提供
  调度表/资源模型/模拟器。

### 3.4 llvm-mca（DTK aillvm，LLVM 18.0.0）—— 仅静态参考，不可做性能预测

实测（附录 A.4）：

- 注册目标含 `amdgcn`；`-mcpu=help` 列出 `gfx936`（同时列 gfx908/gfx90a/
  gfx940/gfx942 等）。
- 三条 VALU 小汇编的输出：Dispatch Width=1，IPC=1.00，指令 Latency 均
  1.00，RThroughput=1.00；资源视图给出 HWBranch/HWExport/HWLGKM/
  HWSALU/HWVALU/HWVMEM/HWXDL 的**通用 GCN 资源大类映射**。
- 归档符号核查：`libLLVMAMDGPUInfo.a` / `libLLVMAMDGPUCodeGen.a` 内检索
  `936` 符号计数为 0；`libLLVMAMDGPUTargetMCA.a` 仅含
  `AMDGPUCustomBehaviour.cpp.o`。即**没有 gfx936 专属调度模型**，派发宽度、
  延迟、吞吐均为默认值；资源大类标签不能等价于 gfx936 的真实峰值算力/带宽。

| gfx936 建模要素 | gem5 | MGPUSim | llvm-mca(gfx936) |
|---|---|---|---|
| CU / SIMD 阵列 | 无 | 有（AMD 型号） | 仅资源大类，无 CU 数/波宽细节 |
| wavefront 调度 | 无 | 有 | 无 |
| VGPR/SGPR 寄存器文件 | 无 | 有 | 无 |
| LDS / 本地内存 | 无 | 有 | 无 |
| HBM 容量/带宽/冲突 | 无 | 有（参数化） | 无 |
| MFMA/XDL 矩阵单元 | 无 | 有（型号相关） | 仅资源标签，无吞吐模型 |
| 周期级定时 | 无 GPU | 是（AMD 型号） | 否（默认派发） |

## 4. 限制清单

1. gem5 / MGPUSim / 海光模拟器在本机与集群**均未安装**；本轮不安装、不编译。
2. llvm-mca 对 gfx936 **无专属调度表**：延迟、RThroughput、IPC、派发宽度
   为默认模型输出，禁止作为性能预测或对标 5.5/10/15 tok/s 的依据。
3. MGPUSim 不覆盖 gfx936；其 AMD 型号资源模型不能外推到海光部件。
4. 本评估不包含任何 cycle-accurate 结论；离线阶段只能给 Roofline 量级与
   瓶颈位判断，具体数值以真机实测为准。
5. 真机计数器（rocprof/roctracer）是真机工具，其数值依赖真机环境，当前
   节点无卡，**待真机验证**。

## 5. 落地建议（离线 -> 真机）

- 离线：维护一份参数化 Roofline（HBM 带宽、向量/矩阵峰值、MoE 专家并行
  开销），给出 decode/prefill 上下界；llvm-mca 输出仅做指令级静态参考归档。
- 真机：C07 采集框架固定 BF16 / TP2 / 相同权重 / 固定输入输出长度口径，
  采集 TTFT P50/P95、Decode tok/s、Prefill 吞吐、并发 1/2/4/8/16、MTP
  接受率与稳定性指标；三档目标（5.5 / 10 / 15 tok/s）只依据真机实测判定。
- 若真机结果与 Roofline 下界显著背离，先查算子 fallback / 显存被压低 /
  通信瓶颈（对应 C05 硬门禁），不回头依赖模拟器补数。

## 附录 A：实测命令与输出摘录

### A.1 本机（云主机 Debian 12, x86_64）

```text
$ which gem5.opt gem5 gem5 mgpusim mgpusim.py llvm-mca
（全部为空，PATH 无对应可执行文件）

$ find /home/user -maxdepth 4 \( -iname '*gem5*' -o -iname '*mgpusim*' \)
（无结果）

$ ls /home/user/BoltOPs
boltops  build_wheel.sh  docs  LICENSE  pyproject.toml  README.md  scripts  …
# 官方 gfx936 算子库；scripts/run_operator_benchmarks.py、docs/optest_perf.md
# 为真机算子性能口径参考，不是模拟器。
```

### A.2 集群：模拟器全局搜索（登录节点 [REDACTED_HOST]）

```text
$ for t in gem5.opt gem5 gem5.debug mgpusim mgpusim.py llvm-mca clang hipcc; \
    do p=$(which $t 2>/dev/null); echo "$t=${p:-MISSING}"; done
gem5.opt=MISSING  gem5=MISSING  gem5.debug=MISSING
mgpusim=MISSING   mgpusim.py=MISSING  llvm-mca=MISSING
clang=MISSING     hipcc=MISSING

$ find /public/software -maxdepth 3 \( -iname '*gem5*' -o -iname '*mgpusim*' \)
（无结果）
$ find /public/home/ac9nhstknb -maxdepth 3 \( -iname '*gem5*' -o -iname '*mgpusim*' \)
（无结果）
$ ls …/venv310/lib/python3.10/site-packages | grep -iE 'gem5|mgpu|sim'
（无结果）
```

### A.3 DTK 内模拟器排查

```text
$ ls /public/software/compiler/dtk-26.04
aillvm amdgcn bin cuda dcc dushmem env.csh env.sh hip hipblas … hsa …
llvm miopen rccl rocprofiler roctracer rocrand … share src
# 顶层无 sim/emu/model 目录。

$ dtk-26.04/aillvm/bin/llvm-sim --help
OVERVIEW: LLVM IR Similarity Visualizer
# 名称含 sim，实为 IR 相似度工具，非 GPU 周期仿真器。
```

### A.4 llvm-mca 实测（gfx936）

```text
$ /public/software/compiler/dtk-26.04/aillvm/bin/llvm-mca --version
AOMP-18.0-12 … LLVM version 18.0.0
Registered Targets: amdgcn, r600, x86, x86-64

$ llvm-mca -mtriple=amdgcn-amd-amdhsa -mcpu=help | grep gfx9
gfx900 gfx902 gfx904 gfx906 gfx908 gfx909 gfx90a gfx90c gfx916
gfx926 gfx928 gfx92a gfx936 gfx938 gfx938-v2 gfx940 gfx941 gfx942 gfx946

# 输入: v_add_f32 v0,v0,v1 / v_mul_f32 v2,v0,v3 / v_add_f32 v4,v2,v5
$ llvm-mca -mtriple=amdgcn-amd-amdhsa -mcpu=gfx936 g.s
Iterations: 100   Instructions: 300   Total Cycles: 301
Dispatch Width: 1   uOps Per Cycle: 1.00   IPC: 1.00
Block RThroughput: 3.0
Resources: HWBranch HWExport HWLGKM HWSALU HWVALU HWVMEM HWXDL
Resource pressure per iteration: … HWVALU 3.00 …

# 归档符号核查
$ nm -C libLLVMAMDGPUInfo.a      | grep -c 936  -> 0
$ nm -C libLLVMAMDGPUCodeGen.a   | grep -c 936  -> 0
$ ar t libLLVMAMDGPUTargetMCA.a
AMDGPUCustomBehaviour.cpp.o
```

### A.5 真机计数器（待真机验证，非模拟器）

```text
$ ls /public/software/compiler/dtk-26.04/rocprofiler/bin
rocprof  rocprofv2  rocsys
$ ls /public/software/compiler/dtk-26.04/roctracer/bin
（roctracer 追踪库/工具）
```
