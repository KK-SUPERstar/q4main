# N1 能力矩阵（无卡节点 …-56360，DTK 26.04）

四类验证严格分开：**CPU 执行** / **仿真执行** / **gfx936 离线编译** / **真实硬件验证**。
编译产出不等于硬件运行；CPU/仿真数值不等于设备数值与性能。

| 能力 | 类别 | 结论 | 实测证据 | 边界（不能推出什么） |
|---|---|---|---|---|
| torch CPU 数值参考 | CPU 执行 | 可用 | `torch 2.10.0`，`cuda.is_available()=False`；`FakeTensorMode` 导入成功 | 不代表 gfx936 上的数值/性能 |
| Triton Interpreter（普通 kernel） | 仿真执行 | 可用 | `TRITON_INTERPRET=1`，add kernel `max_abs_err=0` | numpy 解释执行，无时序、无硬件内存语义 |
| Triton Interpreter（fp16 `tl.dot`） | 仿真执行 | 可用 | dot kernel `max_abs_err=0`（16×16×16 fp16） | 不验证 MMA 指令选择、累加顺序与设备舍入 |
| Triton → gfx936 离线编译（`hcu`） | 离线编译 | 可用 | `triton.compile(target=GPUTarget("hcu","gfx936",64))` 产出 `source→ttir→ttgir→llir→amdgcn→hsaco` | **hsaco 生成 ≠ 能在卡上跑**；占用/寄存器/波形需 L5 |
| Triton → gfx936 离线编译（`amd`） | 离线编译 | 不可用 | `RuntimeError: 0 compatible backends for target (amd)` | 本工程必须走 `hcu` 后端 |
| hipcc → gfx936 目标编译 | 离线编译 | 可用 | `hipcc --offload-arch=gfx936 -c` 产出 13704 B object | 同上：目标文件 ≠ 运行成功 |
| HIP-CPU 执行 | CPU 执行 | **不适用** | `--offload-arch=x86_64` → `dcc: error: invalid target ID 'x86_64'` | DTK 的 hipcc 只接受 amdgcn 目标；HIP 源码的 CPU 验证改走数值参考 |
| TP2 控制面（gloo，双进程） | CPU 执行 | 可用 | `optests/n1_gloo_tp2.py` PASS：allreduce 语义 + row-parallel 分片 GEMM == 全量 GEMM | 非 RCCL；不验证设备集合通信带宽/延迟 |
| 大 trace 流式解析 | CPU 执行 | 可用 | `ijson 3.6.0 / yajl2_c` 已装；`tools/trace_analysis.py` 16 项检查全绿 | API 侧 trace 无 device 事件 → 设备指标标 UNMEASURABLE |
| 随机/状态机测试（hypothesis） | CPU 执行 | 未安装 | `import hypothesis` 失败；`pytest` 已装 | 需要时再装，不阻塞现有 CPU 测试 |
| 真实硬件运行 / RCCL / 图捕获 / 显存 | 真实硬件验证 | **未验证（L5，需授权开卡）** | 无 | 不得用以上任何一项替代 |

## 口径备注

- `triton.__version__ = 3.5.0`，而 wheel 名为 `3.6.0+das185.dtk2604...`；ABI/依赖核对以实际模块为准。
- 无卡判定：`/dev` 下 kfd/dri/hcu/mxc 节点数 = 0，`hy-smi` 不存在。
- `libhydmi.so` 缺失只影响 hydmilib 告警，不影响 torch CPU 路径。

## 复现命令

```bash
source /opt/dtk/env.sh
venv310/bin/python optests/n1_feasibility.py      # 能力探针 -> logs/n1_feasibility_<stamp>.json
venv310/bin/python optests/n1_gloo_tp2.py         # TP2 控制面
venv310/bin/python optests/n1_interp_moe.py       # 冻结 MoE kernel 的仿真差分
python3 optests/t_trace_analyzer.py               # trace 解析器自检
```