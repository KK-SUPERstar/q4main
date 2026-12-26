# A11 GLIBC / ABI 差异审计报告（Qwen4-35B-A3B, gfx936, TP2）

- 专项：GLIBC / GLIBCXX / CXXABI 符号版本需求审计 + 裸机可导入性判定
- 执行账号：__HPC_USER__　集群：[REDACTED_HOST]（[REDACTED_HOST] / 计算节点 [REDACTED_NODE]06）
- 日期：2026-12-10（CST）
- 配套脚本：`acceptance/tools/env_probe.sh`（登录节点已跑通，G0 真机可直接复用对比）
- 配套容器评估：`acceptance/reports/apptainer_feasibility.md`

## 0. 口径纪律

- 版本需求取自 ELF **Verneed 段（`.gnu.version_r`，硬需求；`WEAK` 弱引用不计入硬需求）**；
  `.gnu.version` 里的定义版本不作为需求。统计命令与原始输出见
  `acceptance/reports/evidence/a11-1397791/`、`verneed_enum.out`、`verneed2.out`。
- 口径标注：**CPU 登录节点实测** / **CPU 计算节点实测** / **静态审计** / **容器内实测** / **待真机确认**。
- 本报告只判用户态 ABI 能不能在裸机加载；**容器内导入成功 ≠ 真机可执行**，设备侧结论一律待真机。

## 1. 结论摘要（最关键判定）

> **裸机基线为 glibc 2.28（宿主 libstdc++ 最高 GLIBCXX 3.4.25 / CXXABI 1.3.11）；venv 扩展的硬需求最高为 GLIBC 2.34 / GLIBCXX 3.4.32 / CXXABI 1.3.13，均高于裸机基线——裸计算节点上这套 venv 无法整体导入。**

分组硬需求最大值（Verneed，非弱引用）：

| 分组 | 文件数 | GLIBC 需求上限 | GLIBCXX 需求上限 | CXXABI 需求上限 | 对裸机 2.28 / 3.4.25 / 1.3.11 |
|---|---:|---|---|---|---|
| DTK 26.04 用户态 (`$Q4DTK/lib`, `hip/lib`, `hsa/lib`, `rccl/lib`, `.hyhal/lib`) | 28 | 2.28 | 3.4.22 | 1.3.11 | **满足**（≤ 基线） |
| q4 自研算子 (`$Q4OPS`, `release/lib_gfx936`) | 6 | 2.2.5 | 无 | 无 | **满足** |
| venv 扩展 (`$Q4SP` 下 186 个 `.so`/`.so.*`) | 186 | **2.34** | **3.4.32** | **1.3.13** | **不满足**，存在硬超基线项 |

判定：

- **DTK 26.04 用户态与 q4_ops 在裸机 2.28 上 ABI 可加载**（最高需求恰好等于基线）。
- **venv 侧存在裸机无法满足的硬需求**：GLIBC 最高 **2.34**（>2.28，差 6 个小版本），
  GLIBCXX 最高 **3.4.32**（>3.4.25），CXXABI 最高 **1.3.13**（>1.3.11）。
- 实测导入链路（登录节点，CPU）：`torch 2.10.0`、`vllm 0.32.0`、`xgrammar` 可导入；
  `triton` 必挂（`libtriton.so` 缺 `GLIBC_2.29`+）；`llguidance` 必挂（缺 `GLIBC_2.30`）；
  `cryptography` 的 Rust 绑定为惰性加载，普通导入不触发，实际调用时按静态需求会挂；
  `vllm_fl/_C` 当前链路未加载，一旦加载即在裸机/容器内触发高版本符号缺失。

## 2. 宿主版本实测

### 2.1 登录节点（[REDACTED_HOST]，CPU 登录节点实测）

```
$ ldd --version
ldd (GNU libc) 2.28
$ getconf GNU_LIBC_VERSION
glibc 2.28
$ uname -r
5.10.134-17.1.3.sga8.x86_64
$ . /etc/os-release; echo $PRETTY_NAME
Sugon OS 8.9
```

宿主 libstdc++（`/usr/lib64/libstdc++.so.6`）提供版本：

```
GLIBCXX_3.4.25   # 最高
CXXABI_1.3.11    # 最高
```

### 2.2 计算节点（[REDACTED_NODE]06，CPU 计算节点实测，Job 1397791 / 1397811）

```
host=[REDACTED_NODE]06  kernel=5.10.134-17.1.3.sga8.x86_64
ldd (GNU libc) 2.28
glibc 2.28
```

> 登录节点与计算节点 glibc 同为 **2.28**；真机卡节点预计沿用同一宿主 OS（待真机确认内核/驱动小包版本）。

## 3. Python 解释器 ABI（静态审计）

```
$Q4PY=/hpc/home/__HPC_USER__/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10
$ $Q4PY -V
Python 3.10.22
$ readelf -l $Q4PY | grep -A2 INTERP
[Requesting program interpreter: /lib64/ld-linux-x86-64.so.2]
```

- PT_INTERP：`/lib64/ld-linux-x86-64.so.2`（宿主 loader）。
- 解释器硬需求：GLIBC **2.17**，无 GLIBCXX/CXXABI 需求 → 裸机 2.28 **满足**。
- NEEDED：`libpthread.so.0 libdl.so.2 libutil.so.1 libm.so.6 librt.so.1 libc.so.6`。

## 4. 分组静态审计（命令 + 结果）

### 4.1 扫描范围与命令

```bash
# 解释器
readelf -l $Q4PY
readelf -V  $Q4PY
# DTK 用户态
find $Q4DTK/lib $Q4DTK/hip/lib $Q4DTK/hsa/lib $Q4DTK/rccl/lib $Q4DTK/.hyhal/lib \
     -maxdepth 1 \( -name '*.so' -o -name '*.so.*' \)
# venv 扩展
find $Q4SP -type f \( -name '*.so' -o -name '*.so.*' \)
# 每文件提取 Verneed 段：
readelf -V <f> | sed -n '/Version needs section/,/^$/p' \
  | grep -oE '(GLIBC|GLIBCXX|CXXABI)_[0-9.]+'
```

### 4.2 DTK 26.04 用户态（28 个文件，静态审计）

| 项 | 上限版本 | 裸机基线 | 判定 |
|---|---|---|---|
| GLIBC | 2.28 | 2.28 | 满足 |
| GLIBCXX | 3.4.22 | 3.4.25 | 满足 |
| CXXABI | 1.3.11 | 1.3.11 | 满足 |

关键库 SONAME / NEEDED（`readelf -d`，静态审计）：

| 库 | SONAME | 关键 NEEDED |
|---|---|---|
| `libamdhip64.so.5`（→ `libgalaxyhip.so.5`） | `libgalaxyhip.so.5` | libpthread/librt/libnuma/libdl/libstdc++/libm/libgcc_s/libc/ld-linux |
| `libhsa-runtime64.so.1` | `libhsa-runtime64.so.1` | libelf/libdl/libpthread/librt/libdrm/libdrm_amdgpu/libc/libnuma/libgcc_s/libstdc++/libm/ld-linux（宿主驱动侧另见 `librocprofiler-register`/`libhydrm`） |
| `librccl.so.1` | `librccl.so.1` | libpthread/libm/librt/libdl/**librocm_smi64.so.2**/**libgalaxyhip.so.5**/libstdc++/libgcc_s/libc/ld-linux |

### 4.3 q4 自研算子（6 个文件，静态审计）

- GLIBC 最高 **2.2.5**，无 GLIBCXX / CXXABI 需求 → 裸机满足。

### 4.4 venv 扩展（186 个文件，静态审计）

硬需求上限：**GLIBC 2.34 / GLIBCXX 3.4.32 / CXXABI 1.3.13**。

## 5. 裸机超基线违规清单（Verneed 硬需求，静态审计）

### 5.1 GLIBC 高于 2.28

| 文件（相对 `$Q4SP`） | 需求 GLIBC | 裸机实测归因 |
|---|---|---|
| `cryptography/hazmat/bindings/_rust.abi3.so` | **2.34** | 惰性加载；普通 `import cryptography` 不映射该 `.so`，实际调用 Rust 绑定时按静态需求会挂（待真机/实际调用复核） |
| `llguidance/_lib.abi3.so` | **2.30** | 实测：`/lib64/libc.so.6: version 'GLIBC_2.30' not found` |
| `triton/_C/libproton.so` | **2.34** | profiler 组件，主链路未必加载 |
| `triton/_C/libtriton.so` | **2.34**（实测报错仅先暴露 2.29） | 实测：`/lib64/libm.so.6: version 'GLIBC_2.29' not found` |
| `triton/instrumentation/libGPUInstrumentationTestLib.so` | **2.34** | 测试/插桩组件，主链路未加载 |
| `triton/instrumentation/libPrintLoadStoreMemSpaces.so` | **2.34** | 同上 |
| `vllm_fl/_C.cpython-310-x86_64-linux-gnu.so` | **2.32** | 当前 vllm 导入链路未映射；若被加载即在裸机报错 |

### 5.2 GLIBCXX 高于 3.4.25

| 文件 | 需求 GLIBCXX |
|---|---|
| `triton/_C/libproton.so` | 3.4.29 |
| `triton/_C/libtriton.so` | 3.4.30 |
| `triton/instrumentation/libGPUInstrumentationTestLib.so` | 3.4.29 |
| `triton/instrumentation/libPrintLoadStoreMemSpaces.so` | 3.4.29 |
| `vllm_fl/_C.cpython-310-x86_64-linux-gnu.so` | **3.4.32** |

### 5.3 CXXABI 高于 1.3.11

| 文件 | 需求 CXXABI |
|---|---|
| `triton/_C/libproton.so` | 1.3.13 |
| `triton/_C/libtriton.so` | 1.3.13 |

### 5.4 实测导入结果（CPU 登录节点实测，`env_probe.sh`）

```
packages={"python": "3.10.22", "torch": "2.10.0", "torch_hip": "6.3.26113",
          "vllm": "0.32.0", "xgrammar": "present(no __version__)",
          "triton": "MISSING: ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found
                     (required by .../triton/_C/libtriton.so)"}
```

## 6. 关键运行库存在性与 ABI

| 组件 | 路径（宿主 DTK 26.04 / 驱动侧） | SONAME | ABI/需求 | 备注 |
|---|---|---|---|---|
| `libamdhip64` | `$Q4DTK/lib/libamdhip64.so.{4,5}` → `hip/lib/libgalaxyhip.so.5.2.26113.2065-6699a1f0` | `libgalaxyhip.so.5` | GLIBC ≤ 2.17 | amdhip64 为兼容别名 |
| `libhsa-runtime64` | `$Q4DTK/lib/libhsa-runtime64.so.1`；驱动侧 `/usr/local/hyhal/lib/libhsa-runtime64.so.1.11.0` | `libhsa-runtime64.so.1` | GLIBC ≤ 2.16 | 驱动用户态在 `/usr/local/hyhal`（= `/opt/hyhal`） |
| `librccl` | `$Q4DTK/lib/librccl.so.1.0` | `librccl.so.1` | GLIBC ≤ 2.17；NEEDED `librocm_smi64.so.2` + `libgalaxyhip.so.5` | 多卡通信 |
| `librocm_smi64` | `$Q4DTK/.hyhal/rocm_smi/lib/librocm_smi64.so.2.8`；驱动侧 `/usr/local/hyhal/lib/` | `librocm_smi64.so.2` | GLIBC ≤ 2.17 | rccl 硬依赖 |

## 7. 软件栈版本矩阵

| 项 | 无卡裸机（实测） | 容器内（实测，见容器报告） | 真机预期（gfx936） |
|---|---|---|---|
| Python | 3.10.22（`$Q4PY`） | 3.10.22（bind 挂载，容器 loader 2.35 执行） | 3.10.22 |
| PyTorch | 2.10.0，`torch.version.hip=6.3.26113`，`torch.cuda=null` | 2.10.0 / hip 6.3.26113（容器内导入 OK） | 2.10.0 / hip 6.3.26113 |
| vLLM | 0.32.0 | 0.32.0（容器内导入 OK） | 0.32.0 |
| Triton | 3.6.0（宿主导入失败，ABI 超基线） | 3.6.0（容器内导入 OK） | 3.6.0 |
| DTK | **26.04-rc4**（rocm 26.04；galaxyhip 5.2.26113.2065） | 镜像内 **25.04.2-beta-bugfix-0921-ubuntu20.04**（galaxyhip 5.2.25376.1548） | 26.04 / gfx936 |
| HIP runtime | 宿主 `/usr/local/hyhal` hsa-runtime64 1.11.0 + DTK hsa | 需 bind 宿主 hyhal 透传 | 真机同宿主驱动 |
| RCCL | `librccl.so.1`（DTK 26.04） | bind 挂载同左 | 26.04 / 多卡 |

## 8. 八维度差距清单（与 `apptainer_feasibility.md` 同口径）

| 维度 | 无卡裸机版本 | 容器内版本 | 真机预期版本 | 差距 | 影响 | Apptainer 能否消除 |
|---|---|---|---|---|---|---|
| GLIBC | 2.28（实测） | 2.35（实测） | 宿主 OS 不变，预计 2.28（待真机） | venv 硬需求最高 2.34 | 裸机导入 triton/llguidance 等失败 | **可消除**：容器 2.35 ≥ 2.34 |
| GLIBCXX | 3.4.25（实测） | 3.4.30（实测） | 宿主 3.4.25（待真机） | venv 需求最高 3.4.32 | 高版本符号缺失（`vllm_fl/_C` 等） | **部分**：容器覆盖到 3.4.30，3.4.32 仍超 |
| CXXABI | 1.3.11（实测） | 1.3.13（实测） | 宿主 1.3.11（待真机） | venv 需求 1.3.13 | triton C++ ABI 符号 | **可消除**：容器 1.3.13 ≥ 1.3.13 |
| Python | 3.10.22 | 3.10.22（bind） | 3.10.22 | 无 | 无 | 不涉及 |
| PyTorch | 2.10.0 / hip 6.3.26113 | 2.10.0 / hip 6.3.26113（导入 OK） | 同左 | 用户态无差距；设备执行待真机 | HSA 初始化/算子执行待真机 | **部分**：用户态导入可，设备侧不可 |
| vLLM | 0.32.0 | 0.32.0（导入 OK） | 0.32.0 | `vllm_fl/_C` 高 GLIBCXX 潜在风险 | 若该扩展被加载会报错 | **部分** |
| DTK | 26.04-rc4 / galaxyhip 5.2.26113.2065 | 镜像 25.04.2 beta / galaxyhip 5.2.25376.1548 | 26.04 / gfx936 | 次版本 + beta 漂移；HIP/HSA 库对齐与算子兼容风险 | 算子/特性不可直接对齐 | **不可消除**（镜像内 DTK 旧；bind 宿主 26.04 可绕开镜像 DTK，但仍非真机验证） |
| HIP runtime | 宿主 hyhal hsa-runtime64 1.11.0 + DTK hsa | 容器需 bind 宿主 hyhal 透传 | 真机同宿主驱动 | 驱动用户态/设备枚举 | HSA 初始化、设备发现 | **不可消除**：容器只能透传，不能自带；内核/设备侧无解 |
| RCCL | `librccl.so.1`（26.04） | bind 挂载同左 | 26.04 / 多卡 | 多卡通信行为待真机 | TP2/集合通信正确性 | **部分**（用户态库可对齐，真机行为待真机） |
| GPU 驱动 / HSA 设备侧（单列） | 宿主 kernel 模块 + `/usr/local/hyhal` + firmware | 容器不可见 | DCU / gfx936 真机 | 设备内核态、固件、硬件 | 无卡阶段无法触及 | **不可消除** |

## 9. 待真机确认项

1. 真机 gfx936 上 torch / vllm / triton 全链路导入与 HSA 初始化、设备枚举结果。
2. `vllm_fl/_C` 是否被实际加载；若加载，其 GLIBCXX 3.4.32 在裸机与容器内均缺。
3. 真机宿主 glibc / libstdc++ 小包版本是否与登录/计算节点一致（2.28 / 3.4.25 / 1.3.11）。
4. DTK 26.04 与镜像 25.04.2 beta 的 HIP/HSA ABI 实测差异（容器报告第 4 节逐项对照）。
5. RCCL 多卡通信、显存/带宽、gfx936 专属指令与算子表现。

> 边界：本报告所有“容器内导入 OK”仅证明用户态共享库可加载，**不构成真机可执行证据**；
> 真机性能、显存、kernel launch 与设备一致性一律待 G0 之后真机验收。
