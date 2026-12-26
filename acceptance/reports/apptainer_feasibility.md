# A11 Apptainer 无卡同构研发环境可行性评估（Qwen4-35B-A3B, gfx936, TP2）

- 专项：容器可用性、同构环境边界、DTK 版本差异核对
- 执行账号：__HPC_USER__　集群：[REDACTED_HOST]（计算节点 [REDACTED_NODE]06）
- 日期：2026-12-10（CST）
- 配套审计：`acceptance/reports/glibc_abi_audit.md`
- 探测脚本：`acceptance/tools/env_probe.sh`；作业脚本：`acceptance/slurm/a11*.sbatch`

## 0. 结论（三选一）

> **(b) 部分可行。**
> Apptainer 可在无卡节点上拉起一个 Ubuntu 22.04 用户态容器，把裸机缺的 GLIBC/CXXABI 大部分补齐，
> 并在补全 bind 与用户库后让 `torch / vllm / triton / xgrammar` **用户态导入成功**；
> 但它**不能**消除：镜像 DTK 25.04.2 beta ≠ 生产 26.04 的漂移、残留的 GLIBCXX 3.4.32 需求、
> 以及 GPU 驱动 / kernel / HSA 设备侧差异。**容器内导入成功 ≠ 真机可执行。**

可行边界一句话：容器只负责**用户态软件栈同构**；驱动、内核、HSA 设备、固件与真机硬件不在容器解决范围内。

## 1. 环境与方法

### 1.1 运行时（CPU 计算节点实测）

```
$ module load apps/apptainer/1.3.4
$ apptainer version
1.3.4
$ which apptainer
/public/software/apps/apptainer/1.3.4/bin/apptainer
```

- 镜像：`/public/software/VersionHub/af3/ai4s-af3_dtk25042.sif`（4.5 G，AF3 + DTK 25.04.2 用户态）。
- 计算节点**无 squashfuse**：每条 `apptainer exec <sif>` 都会 "Converting SIF file to temporary sandbox" 全量解包。
- 旧方式实测（既往 Job 1397645，转述自 `slurm_account_audit.md`）：首条 `cat /etc/os-release` 解包耗时 **13m52s**，
  反复 exec 不可用。
- 本次按"**只解一次**"组织：`apptainer build --sandbox /tmp/q4img <sif>` 解包一次，之后全部探测
  要么直接读 sandbox 根目录（静态审计，不起 exec），要么对 sandbox 目录单条批量 exec。

### 1.2 "只解一次"实测耗时（CPU 计算节点实测）

| Job | 动作 | 解包耗时 | 解包后体积 |
|---|---|---:|---:|
| 1397791 | `apptainer build --force --sandbox /tmp/q4img <sif>` | **50 s** | 17 G |
| 1397798 | 同上 | **39 s** | 17 G |
| 1397811 | 同上 | **35 s** | 17 G |

> 对比：未用 sandbox、每次 exec 现场转换 SIF 单次约 **13m52s**（1397645）。sandbox 方式把一次性解包压到
> 35–50 s，且后续探测不再重复解包。sandbox 放节点本地 `/tmp`（nvme 本地盘，211–228 G 可用），
> **不**写并行文件系统；作业结束后随节点回收。

## 2. 容器静态画像（sandbox 根目录直读，静态审计）

```
/etc/os-release: PRETTY_NAME="Ubuntu 22.04.5 LTS" (Jammy)
/lib/x86_64-linux-gnu/libc.so.6   -> GLIBC_2.35（最高；含 2.33/2.34/2.35）
/lib64/ld-linux-x86-64.so.2      -> 容器 loader
/usr/lib/x86_64-linux-gnu/libstdc++.so.6.0.30 -> GLIBCXX_3.4.30（最高）, CXXABI_1.3.13（最高）
```

| 项 | 容器内版本 | 裸机宿主 | 真机预期 |
|---|---|---|---|
| GLIBC | **2.35** | 2.28 | 宿主 OS 不变，预计 2.28（待真机） |
| GLIBCXX | **3.4.30** | 3.4.25 | 3.4.25（待真机） |
| CXXABI | **1.3.13** | 1.3.11 | 1.3.11（待真机） |
| loader | `ld.so (Ubuntu GLIBC 2.35-0ubuntu3.8)` | 2.28 loader | 2.28 loader |

容器自带 `/usr/bin/python3`（Ubuntu 22.04 系统 Python 3.10）；在宿主 loader 下直接运行该二进制会报
`GLIBC_2.35/2.33/2.32/2.34 not found`（预期行为，因为那是宿主 2.28 loader；容器内由 2.35 loader 执行）。

## 3. 容器内导入实测（三轮排障，CPU 计算节点实测）

bind 策略：`$HOME` 读写挂载；`/public/software/compiler` 只读挂载；驱动用户态 `/usr/local/hyhal` 只读透传；
`LD_LIBRARY_PATH` 对齐 `activate_q4env.sh`（`$Q4LIBS:$Q4SP/torch/lib:$Q4SP/torch.libs:$Q4DTK/lib:$Q4DTK/hip/lib:$Q4DTK/hsa/lib`）。

### 3.1 证据链

| Job | 阶段 | 结果 | 归因 |
|---|---|---|---|
| 1397791 | 未 bind 驱动 hyhal | `torch/vllm/xgrammar` 缺 `librocm_smi64.so.2`；triton 3.6.0 可导入 | rocm_smi64 在宿主 `/usr/local/hyhal/lib`（驱动用户态），未透传 |
| 1397798 | bind `/usr/local/hyhal` 后 | rocm_smi64 已解析；新缺 `libomp.so`、`libmsgpackc.so.2` | `libmsgpackc` 在 `$Q4LIBS`；`libomp.so` 计算节点无系统副本（ldconfig 无、常见路径无），需随用户库 vendored |
| 1397811 | 补全 `$Q4LIBS`/`torch.libs`/DTK/hyhal 透传，`libomp.so` 放入 `$Q4LIBS` | **torch 2.10.0 / vllm 0.32.0 / triton 3.6.0 / xgrammar 导入 OK**；`libtorch_hip` 无 unresolved NEEDED | 用户态库路径补齐后可加载 |

### 3.2 1397811 容器内实测输出（`evidence/a11c-1397811/exec_probe.out`）

```
container_inside: PRETTY_NAME="Ubuntu 22.04.5 LTS"
loader=ld.so (Ubuntu GLIBC 2.35-0ubuntu3.8) stable release version 2.35.
--- ldd libtorch_hip unresolved ---
no unresolved NEEDED
Python 3.10.22
packages={"platform": "Linux-5.10.134-17.1.3.sga8.x86_64-x86_64-with-glibc2.35",
          "python": "3.10.22", "torch": "2.10.0", "torch_hip": "6.3.26113",
          "triton": "3.6.0", "vllm": "0.32.0", "xgrammar": "present(no __version__)"}
```

> 注意：以上仅为**用户态导入**。日志中 `open hsa lib:libhsa-runtime64.so error / load hsa library error`
> 出现在未透传 hyhal 的 1397791；1397811 在补全透传后未再报 HSA 库打开错误，但**未做设备枚举/kernel launch**，
> HSA 设备侧结果待真机。

## 4. DTK 25.04.2（镜像）vs 生产 26.04（宿主）逐项差异

| 项 | 生产宿主 `$Q4DTK=/public/software/compiler/dtk-26.04` | 镜像内 `/opt/dtk-25.04.2-beta-bugfix-0921-ubuntu20.04` | 差异 |
|---|---|---|---|
| DTK 版本 | `DTK-26.04-rc4`（2026-03-25） | `DTK-25.04.2-beta-bugfix-0921-ubuntu20.04`（2025-09-21） | 次版本差 0.16，且镜像为 beta bugfix 分支 |
| rocm 标记 | `26.04`（`.info/rocm_version`） | `25.04.2`（`version-libs` 记 `25.04.1`） | 次版本差 |
| galaxyhip / amdhip64 | `libgalaxyhip.so.5.2.26113.2065-6699a1f0` | `libgalaxyhip.so.5.2.25376.1548-cee1779e` | 构建号 26113.2065 vs 25376.1548，HIP 用户态实现不同 |
| HSA runtime | 驱动侧 `/usr/local/hyhal/lib/libhsa-runtime64.so.1.11.0` | 镜像内 `hsa/lib/libhsa-runtime64.so.1` | 容器必须透传宿主 hyhal，不能用镜像自带 HSA |
| 编译器/工具链 | dtk-26.04 自带 clang 17.0.0（`dcc/lib/clang/17`） | 镜像 25.04.2 工具链 | 离线编译/重编算子时工具链不一致，待真机核对 |
| 目标 ISA | `gfx906;gfx926;gfx928;gfx936;gfx938`（`AMDGPU_TARGETS`） | 镜像 25.04.2 清单 | gfx936 支持需真机确认 |

> 风险：镜像 DTK 25.04.2 beta 的 HIP/HSA 库、kernel bitcode、miopen/hipdnn 与生产 26.04 不保证 ABI/行为一致；
> 容器内用宿主 bind 挂载的 26.04 DTK 可绕开镜像 DTK，但这只是研发旁路，**不等价于在 26.04 真机上验证通过**。

## 5. 容器能 / 不能消除的差距（八维度清单）

| 维度 | 无卡裸机版本 | 容器内版本 | 真机预期版本 | 差距 | 影响 | Apptainer 能否消除 |
|---|---|---|---|---|---|---|
| GLIBC | 2.28（实测） | 2.35（实测） | 宿主 OS 不变，预计 2.28（待真机） | venv 硬需求最高 2.34 | 裸机导入 triton/llguidance 等失败 | **可消除**：2.35 ≥ 2.34 |
| GLIBCXX | 3.4.25（实测） | 3.4.30（实测） | 3.4.25（待真机） | venv 需求最高 3.4.32 | `vllm_fl/_C` 等高版本符号缺失 | **部分**：覆盖到 3.4.30，3.4.32 仍超容器 |
| CXXABI | 1.3.11（实测） | 1.3.13（实测） | 1.3.11（待真机） | venv 需求 1.3.13 | triton C++ ABI 符号 | **可消除**：1.3.13 ≥ 1.3.13 |
| Python | 3.10.22 | 3.10.22（bind） | 3.10.22 | 无 | 无 | 不涉及 |
| PyTorch | 2.10.0 / hip 6.3.26113 | 2.10.0 / hip 6.3.26113（导入 OK） | 2.10.0 / hip 6.3.26113 | 用户态无差距；设备执行待真机 | HSA 初始化/算子执行待真机 | **部分**：用户态导入可，设备侧不可 |
| vLLM | 0.32.0 | 0.32.0（导入 OK） | 0.32.0 | `vllm_fl/_C` 高 GLIBCXX 潜在风险 | 该扩展若被加载会报错 | **部分** |
| DTK | 26.04-rc4 / galaxyhip 5.2.26113.2065 | 镜像 25.04.2 beta / galaxyhip 5.2.25376.1548 | 26.04 / gfx936 | 次版本 + beta 漂移；HIP/HSA 对齐与算子兼容风险 | 算子/特性不可直接对齐 | **不可消除** |
| HIP runtime | 宿主 hyhal hsa-runtime64 1.11.0 + DTK hsa | 容器需 bind 宿主 hyhal 透传 | 真机同宿主驱动 | 驱动用户态/设备枚举 | HSA 初始化、设备发现 | **不可消除**（只能透传，不能自带；内核/设备侧无解） |
| RCCL | `librccl.so.1`（26.04） | bind 挂载同左 | 26.04 / 多卡 | 多卡通信行为待真机 | TP2/集合通信正确性 | **部分**（用户态库可对齐，真机行为待真机） |
| GPU 驱动 / HSA 设备侧（单列） | 宿主 kernel 模块 + `/usr/local/hyhal` + firmware | 容器不可见 | DCU / gfx936 真机 | 设备内核态、固件、硬件 | 无卡阶段无法触及 | **不可消除** |

## 6. 边界声明（强制口径）

1. **Apptainer 只解决用户态软件栈同构**：GLIBC / GLIBCXX / CXXABI、Python 与第三方 wheel 的加载环境。
2. **解决不了 GPU 驱动 / kernel / HSA 侧差异**：内核模块、`/usr/local/hyhal` 驱动用户态、firmware、
   DCU 硬件枚举与 kernel launch 均由真机宿主提供；容器只能把宿主 hyhal **透传**进去，不能自带一套驱动栈。
3. **镜像 DTK 25.04.2 beta ≠ 生产 26.04**：版本、galaxyhip 构建号、HSA/HIP 库与 bitcode 均存在漂移，
   逐项见第 4 节；不得以容器内 DTK 行为推断 26.04 真机行为。
4. **容器内跑过 ≠ 真机跑过**：本次仅完成用户态导入验证，未做设备枚举、kernel launch、显存操作、
   精度比对与性能测量；真机结论一律待 G0 之后在 gfx936 双卡验收。
5. 禁止表述："容器验证通过即真机通过"、"镜像 DTK 与生产等价"、"容器已跑通 GPU 推理"。

## 7. 复现步骤（无卡节点）

```bash
# 1. 登录/计算节点加载运行时
module load apps/apptainer/1.3.4
IMG=/public/software/VersionHub/af3/ai4s-af3_dtk25042.sif
export APPTAINER_TMPDIR=/tmp/a11tmp APPTAINER_CACHEDIR=/tmp/a11cache
mkdir -p $APPTAINER_TMPDIR $APPTAINER_CACHEDIR /tmp/q4img

# 2. 只解一次：SIF -> sandbox（35–50 s，17 G）
apptainer build --force --sandbox /tmp/q4img "$IMG"

# 3. 静态审计：直接读 sandbox，不起 exec
cat /tmp/q4img/etc/os-release
strings /tmp/q4img/lib/x86_64-linux-gnu/libc.so.6 | grep GLIBC_

# 4. 单条批量 exec：bind 家目录、DTK、驱动 hyhal
apptainer exec --cleanenv \
  --bind $HOME:$HOME \
  --bind /public/software/compiler:/public/software/compiler:ro \
  --bind /usr/local/hyhal:/usr/local/hyhal:ro \
  /tmp/q4img bash -lc '
    export Q4DTK=/public/software/compiler/dtk-26.04
    export Q4PY=$HOME/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10
    export Q4SP=$HOME/qwen4_vllm/venv310/lib/python3.10/site-packages
    export LD_LIBRARY_PATH=$HOME/.q4lib/lib:$Q4SP/torch/lib:$Q4SP/torch.libs:$Q4DTK/lib:$Q4DTK/hip/lib:$Q4DTK/hsa/lib:/usr/local/hyhal/lib
    $Q4PY -V
    PYTHONPATH=$Q4SP $Q4PY -c "import torch, vllm, triton, xgrammar; print(torch.__version__, vllm.__version__, triton.__version__)"'
```

## 8. 作业与证据记录

| Job | 分区 | 申请 | Elapsed | State / ExitCode | 节点 | 用途 |
|---|---|---|---:|---|---|---|
| 1397787 | [REDACTED_CLUSTER] | 4C/16G/`--gres=none` | 2 s | COMPLETED 0:0 | [REDACTED_NODE]06 | 首跑，预建空目录阻塞 build（已修正） |
| 1397791 | [REDACTED_CLUSTER] | 4C/16G/`--gres=none` | 55 s | COMPLETED 0:0 | [REDACTED_NODE]06 | 宿主 glibc + sandbox 50 s + 容器静态画像 + 首轮 exec（缺 rocm_smi64） |
| 1397798 | [REDACTED_CLUSTER] | 4C/16G/`--gres=none` | 46 s | COMPLETED 0:0 | [REDACTED_NODE]06 | bind hyhal 后排障（缺 libomp/libmsgpackc） |
| 1397803 | [REDACTED_CLUSTER] | 4C/16G/`--gres=none` | 55 s | COMPLETED 0:0 | [REDACTED_NODE]06 | 文件 bind 源（宿主 libomp）不存在导致挂载失败（已修正为 vendored 到 `$Q4LIBS`） |
| 1397811 | [REDACTED_CLUSTER] | 4C/16G/`--gres=none` | 51 s | COMPLETED 0:0 | [REDACTED_NODE]06 | 完整 bind，torch/vllm/triton/xgrammar 用户态导入 OK |

- 证据目录：`acceptance/reports/evidence/a11-1397791/`、`a11b-1397798/`、`a11c-1397811/`（`host_probe.out` / `exec_probe.out` / `sandbox_size.txt`）。
- 复跑脚本：`acceptance/slurm/a11_glibc_apptainer.sbatch`、`a11b_container_bind_probe.sbatch`、`a11c_container_bind_probe.sbatch`。
- 全程**未申请任何 GPU/DCU**（`--gres=none`），未连 [REDACTED_PORT]，未加载正式模型权重。

## 9. 待真机确认项

1. 真机 gfx936 上 torch/vllm/triton 全链路导入、HSA 初始化与设备枚举。
2. `vllm_fl/_C` 是否被加载；其 GLIBCXX 3.4.32 在容器（3.4.30）与裸机（3.4.25）均缺。
3. 镜像 25.04.2 beta 与生产 26.04 的 HIP/HSA/bitcode 实测差异。
4. 容器透传宿主 hyhal 后，真机驱动用户态与容器 loader 2.35 的兼容性（当前为无卡旁路验证）。
5. RCCL 多卡通信、显存/带宽、gfx936 专属算子与 kernel 表现。
