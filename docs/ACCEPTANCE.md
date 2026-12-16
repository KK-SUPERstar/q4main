# gfx936 双卡验收系统

一旦分配到 gfx936 双卡，**只需要一条命令**，不需要临时拼命令：

```bash
cd /public/home/scnlt6gwid/q4main
./acceptance/run_acceptance.sh
```

脚本自己激活固定解释器与 DTK（`tools/activate_q4env.sh`），然后按 G0→G9 顺序推进。

## 阶段

| 阶段 | 需要卡 | 验证内容 | 超时 |
|---|---|---|---|
| G0 | 否 | DTK / hipcc / hipconfig / RCCL / 解释器 / site-packages 含 torch+vllm / 三算子库 / 模型 ≥100 GiB | 240s |
| G1 | 是 | 架构多源共识（rocminfo、hy-smi、hipconfig、torch、算子自带 probe 五选二且必须一致）/ 双卡 / 同型号 / 显存 / CU / HIP / HSA / DTK / RCCL | 180s |
| G2 | 是 | 三个算子库 dlopen + 7 个 C 入口逐符号 resolve + `q4_probe()` 报出的架构 | 180s |
| G3 | 是 | 四算子数值对 CPU reference（gemv / moe / conv1d / gdn_decode） | 300s |
| G4 | 是 | 算子吞吐与有效带宽，设备事件计时 | 600s |
| G5 | 是 | 双卡 RCCL：all_reduce 带宽、all_gather 数值、all_reduce 精确求和 | 240s |
| G6 | 是 | 双 Worker 各自建立分布式环境与 TP2 组，组内 all_reduce 精确 | 300s |
| G7 | 否 | EngineCore 入口清单 + 真实 ZeroMQ 往返 | 180s |
| G8 | 是 | TP2 加载 105 GiB 真模型 + 第 0 层前向，输出有限 | 2600s |
| G9 | 是 | TP2 OpenAI 服务 + 真文生文；TTFT / TPOT / Prefill TPS / Decode TPS 的 P50 / P95 | 3000s |

## 常用用法

```bash
# 只看阶段表
./acceptance/run_acceptance.sh --list

# 只跑某几个阶段（逗号分隔）
./acceptance/run_acceptance.sh --stage G0,G2

# 从某阶段起往后跑
./acceptance/run_acceptance.sh --from G5

# 断点续跑：跳过已通过且指纹一致的阶段
./acceptance/run_acceptance.sh --resume

# 失败后继续（默认失败即停）
./acceptance/run_acceptance.sh --keep-going

# 只打印计划不执行
./acceptance/run_acceptance.sh --dry
```

## 结果在哪

- `acceptance/reports/acceptance-<时间>.json` — 机器可读全量
- `acceptance/reports/acceptance-<时间>.md` — 中文报告，先给结论再给明细
- `acceptance/evidence/<时间>-<阶段>/` — 该阶段现场：命令、日志、张量数值、进程树
- `acceptance/state/checkpoint.json` — 断点状态，指纹含 commit / 分支 / 解释器 / DTK

指纹一变，旧的“已通过”自动作废，不会把不同构建的结果拼在一起。

## 失败时怎么读

1. 中文报告「阶段明细」指出哪一阶段、耗时多久、报了什么。
2. 该阶段的 `evidence/` 目录里找 `*.log`、`dlopen.json`、`numerics.json`、`perf.json`、`ranks/rank*.json`。
3. G5 / G6 是多进程，会留下每个 rank 的独立 JSON 与 stdout 尾部；超时会被 `SIGKILL` 整个进程组，不会留僵死卡。
4. G8 失败时 `model.json` 会带 `tried_paths`（尝试过的属性路径）和完整 traceback；这是诊断而不是猜测。
5. G9 失败时 `server.log` 是服务端原文，`pid.txt` 是进程组号，便于外部清理。

## 设计约束（不是可选项）

- **架构只信实测**：G1 要求至少两个独立来源完全一致；目录名、环境变量、文件名一律不作为依据。来源冲突时返回不一致，绝不挑一个“看起来对”的。
- **GPU 阶段在无卡节点是 SKIP**，不是 PASS 也不是 FAIL。报告里明确列为“按设计跳过”，不会把跳过冒充通过。
- **每个阶段独立超时**：用 `SIGALRM` 打在 Python 层；卡在内核不可中断调用时由外部按 pid / 进程组清理。
- **禁止无诊断地重复启动整模型**：G8 / G9 都是一次性进程，失败先落证据；重跑前先读证据。
- **性能数据必须来自真机**：G4 / G9 的数字只在 `rc==0` 时采信，失败的快速返回被丢弃。

## 当前已验证范围

在 `[REDACTED_HOST]`（无卡）实测：

- G0 通过 —— DTK 26.04、dcc 25.10.0-0、clang 17.0.0、RCCL 位于 `dtk-26.04/lib/librccl.so.1.0`（173 MB，且其内部字符串含 `HSA_FORCE_FINE_GRAIN_PCIE` 告警）、venv310 338 包且含 torch 与 vllm、三个算子库齐全、模型 60 文件 105.87 GiB。
- G7 通过 —— ZeroMQ 27.3.0 真实往返；本 vLLM 无 `v1_core` / `v1_client` 模块，EngineCore 经 `v1_utils` 启动（`CoreEngineProcManager`、`launch_core_engines`）。
- G1–G6、G8、G9 按设计跳过。

CPU 侧测试 42 项全通过：阶段契约、超时、检查点、runner 驱动、报告双格式、故障注入、reference 数学手算校验。

**尚未验证**：G1–G6、G8、G9 全部。这些阶段的代码按真实接口写，但没在 gfx936 上跑过一次，任何“已支持”的说法到此为止。
