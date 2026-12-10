# HARDWARE_MATRIX

Measured 2026-12-10 on ac9nhstknb (华中, [REDACTED_HOST]). No GPU present at time of test.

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
