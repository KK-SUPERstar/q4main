# Qwen4-35B-A3B / Hygon BW1000 项目交接文档

生成时间：2026-12-08（实例本地时间）
工程根：`/root/private_data/qwen4_vllm`（= `/public/home/acsi8ole6t/qwen4_vllm`，持久化盘）
状态：研发暂停，GPU 已释放（无 vLLM 进程，两卡 VRAM 各 2 MiB），未启动完整模型。

> 安全说明：SSH 口令与 API Key 不在本文档中记录。服务鉴权 Key 通过启动脚本注入，交接时单独交付。

---

## 1. Git 状态

| 项 | 值 |
|---|---|
| 分支 | `master` |
| 交接基线 HEAD | 见文末「最终 Git 状态」（本文档自身会新增一次提交） |
| Tag | `api-p0-v1`（生产 API 检查点，13dba20）、`moe-triton-v1`（自研 Triton MoE 首版，ff55c4c） |
| 交接前未提交 | `M prof_sections_r0.txt`、`M tools/bench_qsa.py`、`?? tools/bench_align_gems.py`、`?? tools/check_dispatch.py`（本次交接一并提交） |

关键提交序列（新→旧）：

```
938d2f4 tools(bench): align FlagGems triton vs reference replica: dual-track + kernel count
45a1a9b patches: backport flaggems_vllm re-export shim (md5 3e095b2a)
757bb29 tools(prof): A-stage report aggregator
be76b91 docs: FlagOS 官方优化 × 本工程现状五态映射 + 未注册算子清单
156da0b tools(prof): read-only trace gap analyzer
55453ea tools(bench): record profiler-window kernel total + per-iter launch count
88b16d9 optests: standalone torch MoE reference (no vllm_fl import); 15/15 boundary cases PASS
8c41837 mo e gates: full stride/dtype/shape contract + invalid-id rejection + bench2 rewrite
1aa0e1c tools: standalone MoE stage bench at real TP2 shapes
13dba20 P0: expose OpenAI API with api-key + ChatML chat template   [tag api-p0-v1]
613bced profiler: fix per-layer ms/call denominator
a6009df gates hardening (7 P1 from REVIEW.md)
ff55c4c decode MoE Triton kernel v1                                    [tag moe-triton-v1]
```

## 2. 环境

**硬件**：海光 BW1000 ×2（gfx936），单卡 64 GiB（`vram Total 65520 MiB`），DTK 26.04。

**软件**（venv `venv310`，Python 3.10）：

| 组件 | 版本 |
|---|---|
| torch | 2.10.0+das.opt1.dtk2604 |
| triton | 3.6.0+das185.dtk2604 |
| vllm | 0.32.0+flagos |
| vllm-plugin-fl | 0.5.0.dev0+g4856534.dtk26.4 |
| flag_gems | 5.4.0 |
| flagtree | 0.7.1a1+hcu3.6 |
| transformers | 5.19.0 |
| flash_attn | 2.8.3+das185 |

**必须注意**：`/opt/dtk/aillvm`（clang-18 版 triton 编译器，1.9 GB）**非持久化**，容器重启后用 `payload.tgz` + `extract2.sh` 重装，否则 Triton kernel 无法编译。每次执行前需 `source /opt/dtk/env.sh`。

**模型**：`model_qwen4_exp/`（config 适配目录，其余 55 个文件 symlink 回 106 GB 原始权重，勿重复下载）。关键结构：40 层、hidden 2048、256 专家 top-8 + 1 共享、moe_intermediate 512（TP2 后每 rank I=256）、shared_expert_intermediate 512、layer_types 3×linear_attention : 1×full_attention、head_dim 256、16 attn heads / 2 KV heads、hc_count 4、indexer 4 heads / budget 2048 / compress_ratio 4、vocab 248320。

**启动**（当前脚本 `run33.sh` / `run34.sh`，日志按时间戳落盘；API Key 由脚本内变量注入，勿写入文档）：

```bash
cd /root/private_data/qwen4_vllm && source /opt/dtk/env.sh
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export QWEN4_MOE_FAST=1 QWEN4_MOE_TRITON=1 QWEN4_MOE_PROF=0 QWEN4_MOE_VERIFY=0
export QWEN4_MOE_FAST_MAX_TOKENS=4
setsid nohup venv310/bin/vllm serve /root/private_data/qwen4_vllm/model_qwen4_exp \
 --trust-remote-code --served-model-name qwen4 --port 8001 \
 --api-key <KEY_INJECTED_BY_SCRIPT> --chat-template ./chat_template.jinja \
 --tensor-parallel-size 2 --dtype float16 --max-model-len 2048 \
 --gpu-memory-utilization 0.95 --enforce-eager \
 --engram-config '{"cpu_offload": false}' > logs/serve_$(date +%Y%m%d-%H%M%S).log 2>&1 < /dev/null &
```

冷启动 **8–14 分钟**（APIServer 先起，worker 依次 spawn，权重加载 77–153 s，显存 54.7 GB/卡）。就绪判据：`curl -s http://127.0.0.1:8001/health` 返回 200。

## 3. 已完成的适配与源码修改

**框架侧（`patches/*.py` 可重复施加，均带 MARK 与 `.orig_*` 备份）**

| 补丁 | 作用 | 目标 |
|---|---|---|
| `apply_fp16_patch.py` | 19 处 bf16 门禁改为 bf16/fp16 双支持 | vLLM 模型/算子代码 |
| `apply_hygon_platform.py` | hygon 走 amd/Triton 路径、fa_utils 补 hygon 分支 | platform / attention |
| `apply_stack_compat.py` | 去 `ocp_mx_scheme` kwarg、`top_k_per_row_decode` 纯 Torch 兜底 | 量化/采样 |
| `apply_decode_fast.py` | decode MoE 快路径注入 `TritonExpertsFL.apply` 开头 | `vllm_fl/ops/fused_moe/fused_moe_utils.py` |
| `prof_sections.py` | 逐层分段计时（`QWEN4_PROF=1`） | `model_executor/models/qwen3_next.py` 等 |
| `prof_moe_block.py` | MoE 三段计时 + 修正 per-layer 分母 | 同上 |
| `prof_moe_split.py` | MoE 子段拆分（未生效，见第 6 节） | 同上 |
| `flaggems_vllm.py` | **FlagGems 注册兼容 shim**（纯 re-export） | site-packages |

**自研算子**

- `qwen4_moe_triton.py`（md5 `5b2971d8…`）：`_gate_up_kernel` + `_down_kernel`，按专家索引直读原始权重，无 gather 拷贝，fp32 累加、fp16 出入；越界 id **零贡献**而非回绕映射。
- `qwen4_moe_decode.py`（md5 `9cb2b79c…`）：执行门禁（SiLU 白名单、未量化、fp16、连续性、`stride(-1)==1`、`w2` 中间维与 `w1` 一致、`output`/`topk_weights` 契约、T≤4、`apply_router_weight_on_input=False`）；不满足即回退原实现；`QWEN4_MOE_STRICT=1` 才做 D2H 越界校验（默认关，热路径零同步）。
- 注入点：`patches/apply_decode_fast.py`，实测模型内 `triton_kernel 0.27 ms/call`，`hit=7565`、`error=0`。

## 4. 已通过的测试与原始性能数据

**正确性**

- `optests/t_moe_decode2.py` + `optests/ref_moe.py`（纯 Torch 参考，不依赖 `vllm_fl` 导入）：**15/15 PASS**，提交 `88b16d9`。覆盖：baseline T=1、T=4、int64 ids、边界 id(0/E-1)、非法 id 零贡献、gelu/int8_w8a16/w1_scale/T=8/非连续 x/非连续 topk_weights/fp32 output/I 不匹配/w2 转置视图/strided ids 全部正确回退。
- 数值：真实 TP2 分片权重下 `max_abs 3.05e-05 ~ 1.22e-04`；与 Transformers 对照 1 条逐字相同、3 条长前缀一致、1 条首 token 近 tie 分叉（logit 差 0.14）。

**性能（原始数据均在 `logs/`）**

| 项 | 数据 | 文件 |
|---|---|---|
| 端到端（生产配置，无 profiler，64 token） | **1.58 / 1.59 / 1.63 tok/s**；TTFT 1.25–3.38 s | `logs/bench_*.json` |
| Transformers FP16 冻结基线 | 5.19 tok/s（贪心）/ 5.3（SSE） | BASELINE.md |
| 每层稳态 | mlp 7.06–8.22 ms、GDN 4.94–5.90 ms、QSA 6.23–6.89 ms ≈ 531 ms/token | `prof_sections_r0.txt` |
| MoE 模块台架（真实 FusedMoE，200 iter） | router 0.121、align 0.767、expand 0.078、triton experts 0.164、torch ref experts 0.421、shared 0.219、finalize 0.064、整层 torch 路径 0.589 ms | `logs/bench_moe_stage_r0_20261208-081133.json` |
| align 对照（E=256,T=1,K=8,block=64） | reference.torch 复刻 **0.7724 ms / 49 kernel per iter**；**flag_gems triton 0.2487 ms / 6 kernel per iter（3.1×，发射数 8×↓）** | `logs/bench_align_flaggems_r0_20261208-084747.json` |
| TP2 RCCL allreduce | `[1,2048]` fp16 p50 **0.0986 ms**、p99 0.1287；`[1,262144]` p50 0.0959、p99 0.1689 | `logs/bench_rccl_r0_20261208-083500.json` |
| GDN 模块（T=1） | qkvz 0.138 / ba 0.050 / recurrent(FLA) 0.121 / out 0.056 ms | `logs/bench_gdn_r0_20261208-084127.json` |
| Gated Residual | RMSNorm 0.143 / down 0.050 / SiLU 0.009 / up 0.0346 / combine 0.075 ms | `logs/bench_gated_residual_r0_20261208-083936.json` |
| 自研 kernel 微基准 | Triton 0.141–0.144 ms vs `fused_experts` 1.36–1.41 ms | `logs/` |

## 5. FlagGems 注册失败：根因、修复与未验证项

**根因**：`vllm_fl` 有 8 处 `from flaggems_vllm import …`（`ops/fused_moe/fused_moe_utils.py:448`、`dispatch/backends/flaggems/impl/{activation,fused_moe,attention,quantization}.py`、`quantization/w8a8/moe_experts.py`、`models/deepseek_v4.py`），而环境中**没有 `flaggems_vllm` 这个包**。每次注册都抛 `ModuleNotFoundError` 并被吞掉，导致 FlagGems DEFAULT 注册整体中止，**11 个 dispatch 算子全部回退 `reference.torch`**（topk_softmax / silu_and_mul / moe_sum / moe_align_block_size / invoke_fused_moe_triton_kernel / RMSNorm 等）。不是版本不兼容，也不是 gfx936 不支持。

**修复**：`venv310/lib/python3.10/site-packages/flaggems_vllm.py`（仓库同源副本 `patches/flaggems_vllm.py`，md5 `3e095b2a…`），纯 re-export `flag_gems` 已有 kernel。12 个名字命中 10 个，缺 `scaled_softmax`、`rotary_embedding`（FP16 decode 路径不使用）。

**已验证**：`flag_gems.fused.moe_align_block_size.moe_align_block_size_triton(topk_ids, num_experts, block_size, sorted_token_ids, expert_ids, num_tokens_post_pad)` 在 gfx936 真实跑通（原地填充语义，需预分配 3 个 buffer），E=256/T=1/K=8/block=64 下 `num_tokens_post_pad=512`，性能与发射次数见上表。

**尚未验证**：注册是否在真实服务启动时生效（**本机 import `vllm_fl.dispatch.manager` 会挂死，不能用 import 判定**，只能看启动日志的 `Op 'x' using 'y'` 行）；11 个算子逐项真实命中与数值正确性；`silu_and_mul`/`moe_sum` 在 gfx936 的正确性。

## 6. 未完成任务、已知 Bug、失败实验与崩溃记录

**未完成**

1. **MoE 7 ms/层差额未定性**：算子台架四段合计 0.428–0.589 ms，模型内 mlp 7.06–8.22 ms，差 6.5–7.6 ms。已排除：align 与 experts 耗时都不随专家数（256 vs 8）变化；共享专家仅 0.219 ms。剩余候选：在线 `reference.torch` 分发开销、Python 调度/同步、allreduce（0.099 ms）、serving 路径在 hook 之外重复执行 stock `fused_experts`。**这是下一步最关键的实验。**
2. `align 0.767 ms > 模块 e2e 0.577 ms` 的计时口径矛盾未解释（两条路径阶段范围不同，需统一口径）。
3. Prefill MoE（T>4 回退参考实现）未做专家分组，TTFT 1.2–13 s 抖动。
4. EP 路径（`--enable-expert-parallel`）下 top-8 跨 rank，快路径约 99.6% 整批回退，未优化。
5. MTP、Graph Capture、BF16、量化均未展开（按约束暂缓）。

**已知 Bug / 环境坑**

- 导入 `vllm_fl.ops.fused_moe.fused_experts` 或 `vllm_fl.dispatch.manager` 在独立进程中**会挂死**（vendor patch 之后无输出）。台架必须走纯 Torch 参考，不要 import vllm_fl。
- `pgrep -f 'vllm'` 会匹配承载命令的 bash 自身导致自杀，必须用 `pgrep -f '[v]llm serve|[V]LLM::'`；`spawn_main` 子进程不在该模式内，需单独清理，否则残留进程会占住 HCU 让新进程 spawn 阻塞。
- `run33.sh` 曾用 `>` 覆盖日志，导致一次引擎初始化失败的堆栈丢失；现已改为时间戳文件。
- 曾在 engine 初始化期间并发跑台架 → `WorkerProc initialization failed`。GPU 必须串行使用。
- 观测到 HCU1 在无进程、VRAM 2 MiB 时仍报 ~838 W，`hy-smi --hcureset -d 1` 无效；但同卡独立 matmul 正常，判定为读数假象，不影响使用。

**崩溃记录（失败证据保留）**

- `t_moe_decode2.py` 首次运行（含真实分片权重 Part B）触发 **VMFault**，dump 输出在当次会话日志中；随后两次同脚本在服务运行期挂死。
- 仓库根目录曾出现 `core.154971`、`core.155420` 两个 core dump。**已定性**：两者均由 `venv310/bin/python optests/t_moe_decode2.py` 在原生层崩溃产生，时间 06:43:46 与 06:51:02（即"导入 `vllm_fl` 即挂"那两次），信号分别为 **SIGABRT** 与 **SIGSEGV**，不是用例断言失败。两次崩溃**早于本轮所有台架（最早 07:48）**，因此台架数据不受污染；受影响的只有夹在中间的 06:50 一批 `moe_verify_r0/r1.txt`（该批数据作废，勿引用）。core 文件已移至 `logs/core/`，不进 git。core 内无 VMFault 字样，`dmesg`/`journalctl` 在本机不可读，**"是否为 VMFault"仍标未确认**。

## 7. 台架入口与 GPU 互斥

**统一台架**：`tools/moe_stage_bench.py`（真实 FusedMoE 实例，E=256/H=2048/I_rank=256/TP2/EP1/fp16，双轨计时 device/host + dispatch_ms + kernels/iter + sync/d2h 计数）。

```bash
cd /root/private_data/qwen4_vllm && source /opt/dtk/env.sh
venv310/bin/python tools/moe_stage_bench.py --iters 200 --T 1
venv310/bin/python tools/bench_align_gems.py          # FlagGems align vs reference
venv310/bin/python tools/bench_rccl_tp2.py            # TP2 allreduce（双进程）
venv310/bin/python tools/bench_gdn.py                 # GDN 四段
venv310/bin/python tools/bench_gated_residual.py      # Gated Residual 五段
venv310/bin/python tools/check_dispatch.py            # 仅打印，实际会因 import 挂死，勿依赖
```

**GPU 互斥**：`tools/gpu_guard.sh` + `tools/gpu_guard.py`（commit `744863b`，flock 于 `.gpu.lock`，含等待方元数据、进程树/占用/健康检查）。所有「完整模型启动 / 在线推理 / 性能台架」必须先取锁：

```bash
bash tools/gpu_guard.sh run serve_run34 -- venv310/bin/vllm serve ...
```

**测试入口**：`optests/t_moe_decode2.py`（15 项边界）、`optests/ref_moe.py`（纯 Torch 参考）。

## 8. site-packages 与 Git 源码的差异

以下文件在安装态被就地修改（仓库内均有对应补丁与 `.orig_*` 备份）：

| 安装态文件 | 修改来源 | 还原方式 |
|---|---|---|
| `vllm_fl/ops/fused_moe/fused_moe_utils.py` | `patches/apply_decode_fast.py`（注入 decode 快路径） | `cp .orig_fast/fused_moe_utils.py` |
| `vllm/model_executor/models/qwen3_next.py` 等 | `patches/prof_sections.py`、`prof_moe_block.py` | `cp .orig_prof/…`、`.orig_moeprof/…` |
| `site-packages/flaggems_vllm.py` | 新增 shim（`patches/flaggems_vllm.py`，md5 `3e095b2a…`） | 删除即可回退到全量 `reference.torch` |
| 其余 19 处 fp16 门禁 / hygon 平台分支 | `patches/apply_fp16_patch.py`、`apply_hygon_platform.py`、`apply_stack_compat.py` | 按补丁内 `.orig_*` 覆盖 |

**核对命令**（建议每次集成验收前跑）：

```bash
cd /root/private_data/qwen4_vllm
md5sum qwen4_moe_decode.py qwen4_moe_triton.py patches/flaggems_vllm.py \
       venv310/lib/python3.10/site-packages/flaggems_vllm.py
git status --porcelain
```

当前 md5：`qwen4_moe_decode.py 9cb2b79c…`、`qwen4_moe_triton.py 5b2971d8…`；shim 仓库副本与安装态应字节一致（`3e095b2a…`）。

## 9. 官方资料与 FlagOS 五态映射

官方参考：`github.com/QwenLM/Qwen4`、`huggingface.co/Qwen/Qwen4-35B-A3B`（含 `README-tokenizer.md`）、`vllm-project.github.io/2026/12/04/qwen4-35b-a3b.html`、`recipes.vllm.ai/Qwen/Qwen4-35B-A3B`、`huggingface.co/FlagRelease/Qwen4-35B-A3B-BF16-hygon-FlagOS`、`github.com/flagos-ai/{FlagGems,FlagTree,KernelGenBench}`。

五态映射（详表见 `docs/flagos_mapping.md`，commit `be76b91`）：

| 组件 | 状态 |
|---|---|
| QSA | 待优化 |
| GDN | 参考实现回退 |
| Fused RMSNorm | 未支持 |
| MoE tuned config | 参考实现回退（`E=256,N=256` 无 tuned json，运行时提示 Performance sub-optimal） |
| Graph Capture | 待优化（当前 `--enforce-eager`） |

已确认根因：`flaggems_vllm` 缺失导致 FlagGems DEFAULT 注册整体中止、11 个算子回退。官方实现优先复用，不重复开发。

## 10. 下一步任务与验收标准

**P0（最高优先级）**：定性 MoE 7 ms/层差额。做法：在真实 FusedMoE 实例上叠加注入链，分别计时①`TritonExpertsFL.apply` 全链 ②`reference.torch` dispatch ③Python 层调用栈；再用一次完整模型集成（唯一一次重启）对比模型内分段。验收：给出 7 ms 的具体归属（各段毫秒数之和覆盖 ≥90% 的模型内实测值），并落 commit + 原始数据。

**P1**：验证 FlagGems 注册在真实服务中生效（看启动日志 `Op 'x' using 'y'`，不看 import），逐项验证 11 个算子的命中/正确性/性能。验收：11 项逐条有 `using 'flag_gems'` 证据 + 数值对照 `max_abs < 5e-3` + 性能不低于参考实现。

**P2**：把 align 换成 FlagGems 单 kernel 路径（预期 0.772→0.249 ms/call，kernel 49→6，模型内每 token 省约 21 ms），验证正确性并回归端到端。

**P3**：按实测收益排序优化 GDN/QSA（模型内 GDN 4.94–5.90 ms、QSA 6.23–6.89 ms，而台架 GDN 全链约 0.365 ms，差额同样指向层外开销，先归因再动手）。

**P4**：统一性能验收（关闭 profiler 与在线校验、相同 token id/长度/采样参数/预热），输出 TTFT、纯 decode tok/s、端到端 tok/s、prefill 吞吐、显存、命中/回退率。阶段目标 6 / 10 / 20 tok/s，对照 Transformers FP16 5.19 tok/s。

**硬约束（交接后仍需遵守）**：FP16 非量化主线；不改 GDN/QSA 稳定路径的数学语义；不接 MTP（P5 再议）；不删必要 AllReduce；不通过降低正确性换性能；未在台架验证的改动不上完整模型；GPU 串行使用；每次结论附 commit 与原始数据路径。
