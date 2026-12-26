# HARDWARE_MATRIX

## 当前已验证硬件与运行环境（2026-12-26 更新，以此节为准）

| 项目 | 已验证值 | 验证来源 |
| --- | --- | --- |
| 加速卡 | **2× 海光 HCU gfx936**（每卡 `65,520 MiB` 显存，hy-smi/rocm-smi 实测容量；部分旧文按 BW1000/BW 系列称呼） | 2026-12-20 至 2026-12-26 多次真机压测、`hy-smi --showmeminfo vram` |
| 并行拓扑 | TP2（两卡服务同一请求）；双 NUMA 节点，HCU0 属 NUMA node0、HCU1 属 NUMA node1 | `tools/cluster_shim/q4_runtime_numa.py` 按 PCI `numa_node` 自动探测 |
| CPU / 内存 | 物理机 128 核（容器 cgroup CPU 配额依实例规格而定，notebook 实例曾配额 30 核）；RAM 按实例规格（notebook 实例曾标 118 GB） | 实例环境变量与 NUMA 拓扑记录 |
| 工具链与运行时 | **DTK 26.04**（HIP runtime `6.3.26113`）、Python **3.10.22**、PyTorch **2.10.0**（hip 6.3.26113）、vLLM **0.32.0+flagos**、vllm-plugin-FL `0.5.0.dev0+g4856534`、FlagGems `5.4.0` | `docs/BRANCH_INDEX.md`、`BRANCH_README.md` §4 |
| 权重与状态精度 | BF16 权重（105.84 GiB，33 个 safetensors）+ FP32 GDN recurrent state | `tools/serve_tp2_decode.sh`、验收报告 |
| 其他架构区分 | gfx906 / gfx928 源码与交叉编译产物存在，但**未在当前环境完成运行时验证**；不得迁移 gfx936 实测性能结论 | 项目测试边界约定 |

当前性能与开关适配状态详见 [BENCHMARK.md](BENCHMARK.md) 和 [FEATURE_MATRIX.md](FEATURE_MATRIX.md)。

## 历史附录：2026-12-10 纯 CPU 登录节点记录（无 GPU 环境，历史快照，非当前硬件验证结论）

以下原文保留自 2026-12-10 早期超算登录节点检查（当时登录节点无 GPU），仅作历史追溯：

Measured 2026-12-10 on __HPC_USER__ (华中, [REDACTED_HOST]). No GPU present at time of test.

## CPU / login node
| item | value | how verified |
|---|---|---|
| OS | Sugon OS, glibc 2.28 | `cat /etc/os-release`, ldd |
| default python3 | 3.12.6 (/usr/local/python3.12) | `python3 -V` |
| system pythons | 2.7.18, 3.6, 3.12 | `ls /usr/bin/python*` |
| python3.10 | **absent** | `find /usr/local /opt -name python3.10` |
| modules | `module load` broken (no-op, PATH not applied) | load then `which gcc` still 8.5.0 |
| gcc default | 8.5.0 SugonOS | `gcc --version` |
| cmake / make | 3.26.5 / 4.2.1 | `cmake --version` |
| network | pypi, aliyun, tuna, conda-forge, github all 200 | `curl -sI` |

## DTK (device toolchain)
| path | status |
|---|---|
| /public/software/compiler/dtk-26.04 | **usable**, env.sh works |
| /public/software/compiler/dtk-26.10 | present |
| /public/software/compiler/dtk-25.04.4 | present |
| /public/software/compiler/rocm/dtk-26.10 | **does not exist** (stale path in legacy build.sh) |

DTK 26.04 detail:
- ROCM_PATH=/public/software/compiler/dtk-26.04
- HIP_PATH=$ROCM_PATH/hip
- AMDGPU_TARGETS=`gfx906;gfx926;gfx928;gfx936;gfx938`
- hipcc -> dcc 25.10.0-0, clang 17.0.0
- provides libgalaxyhip.so.5, libMIOpen, libhipblas(lt), libhipfft, libhiprand,
  libhipsparse, libhipsolver, librocsolver, librccl, librocblas, librocm_smi64

## Python runtime (built by us on 2026-12-10)
| item | value |
|---|---|
| interpreter | CPython 3.10.22 standalone (uv) |
| path | ~/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10 |
| venv | ~/qwen4_vllm/venv310 (338 pkgs, cp310 ABI) |
| torch | 2.10.0, hip 6.3.26113 |
| vllm | 0.32.0 (+flagos) |
| extra libs | ~/.q4lib/lib/libmsgpackc.so.2 (SONAME .2, built from msgpack-c cpp-3.3.0) |

## GPU (target, NOT yet measured)
| item | value |
|---|---|
| arch | gfx936 |
| CU count | unknown - requires powered-on GPU node |
| VRAM | unknown - requires powered-on GPU node |
| TP plan | 2 cards, tensor parallel size 2 |
