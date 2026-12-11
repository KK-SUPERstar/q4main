# 接管审查与瓶颈定位记录（2026-12-08 下午，数据驱动）

## 一、前任归因的独立审查结论

前任交接的 "模型内 moe.experts 8.05ms vs 台架 1.65ms → 6.4ms 未解释差异" 不成立，
建立在三个过时/错误数据上：

| 前任口径 | 真实值（实测） | 说明 |
|---|---|---|
| moe.experts 8.05ms | **4.688ms** | FlagGems 修复（ceaeb6e 补 flash_mla）后 5 个 MoE 算子全部 `default.flagos`，8.05ms 是修复前旧值 |
| 自研 kernel 0.27ms | **GPU 0.25ms (TP2) / 70us (TP1 kernel self)** | 0.27ms 是 host wall-clock，不是 device；前任把 host 时间当 kernel 时间 |
| 台架 1.65ms | **3.44ms (TP1) / 2.196ms (TP2)** | 台架 runner.forward 真实 device 数据，1.65ms 无出处 |

真实差额：模型 moe.total 4.71ms vs 台架 TP2 runner.forward 2.196ms = **约 2.5ms**（非 6.4ms）。

## 二、决定性发现：瓶颈是 CPU dispatch，不是 GPU kernel

用 torch profiler 在真实 MoE 链路上（`tools/moe_prof_chain.py`，TP1，50 iter）测得：

```
vllm::moe_forward_shared (custom op)  self_cpu = 1.196 ms/call   self_cuda = 0.127 ms/call
  _gate_up_kernel (自研)                         --               0.029 ms/call
  _down_kernel (自研)                            --               0.041 ms/call
  aten::mm (gate/shared GEMM)                    --               0.007 ms/call xN
总 GPU self 时间 ~0.26 ms/call；总 CPU 时间 ~2.14 ms/call
```

**CPU/GPU ≈ 8.4x**。自研 Triton kernel 本身只有 ~70us，整个 MoE 的 GPU 计算
~0.26ms；而 custom op + Python glue 的 CPU dispatch 高达 ~2.1ms/call。

即：**GPU 大部分时间在 idle 等 CPU dispatch**（device wall-clock 3.44ms 中只有
0.26ms 是 kernel 执行，其余是 GPU 空等）。

模型内 serving 环境该开销更大（moe.total 4.71ms vs 台架 2.196ms 的 2.5ms 差额，
同样是 CPU dispatch / 同步，而非 GPU kernel）。

## 三、结论与方向

1. 自研 Experts Kernel 不是瓶颈（70us），不需要再优化它。
2. 真正瓶颈：**per-layer 的 Python/custom-op CPU dispatch**，被 `--enforce-eager`
   放大（eager 下每层都要完整走 Python 调度）。
3. 首要优化方向：**CUDA graph capture**（消除 per-layer CPU dispatch）。
   正在用 run37（去掉 --enforce-eager）验证端到端效果。

## 四、测量工具结论

- vLLM 内置 torch profiler：worker 侧 stop/export 在海光 gfx936 上会挂起
  （`WorkerFL does not support per-session profiling overrides`，且 stop 卡住）；
  但**独立进程（台架）里 torch.profiler 完全可用**，能给出 kernel 级 + CPU dispatch。
- 台架 `tools/moe_chain_bench.py` 的硬编码 `MODEL_TOTAL_MS=8.06` 已过时，勿再引用。

## 原始数据

- 台架 profiler：`logs/prof_moe_chain_r0.pt.trace.json.gz` + `.txt`
- 台架 TP2：`logs/bench_moe_chain_r0_20261208-134333.json`
- 模型内 MoE 分段：`prof_moe_breakdown_r0.txt`（qwen3_next.py 三段，正确打点）
- 模型内层分段：`prof_sections_r0.txt`
