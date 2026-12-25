# P0 Host 编排与 Metadata Lookahead 报告（2026-12-25）

## 1. 来源与提交

- 分支：`q4/tp2-single100-host-opt`。
- P0 源基线：`c2b6d2e27c42138b3ca326587b31f9a5c28a7434`（`docs: add source provenance section to branch README`）。
- P0 提交：
  - `3f1290cc80f6e2f7cde9d10cbe9187e34459db5e` — `q4_meta_fast.py`（metadata lookahead fast path）+ `sitecustomize.py` 安装块。
  - `b75b31d12dffaabf8fef7b604280b5db466664c0` — `q4_input_fast.py`（`prepare_inputs` fast path）+ 双安装块。
- 冻结正确性基线：L15（q4mono `exp-mono-l15`，commit `4824363656cd3b1253b0e85791dc629edabcbae4`）与 `exp-mono-exact-l5`（commit `276f04df90fd455e77a40191a0b2e2ee53a85fae`）；本阶段未修改，也未覆盖。
- 与父提交的完整源码 Diff：`git diff c2b6d2e27c42138b3ca326587b31f9a5c28a7434..b75b31d12dffaabf8fef7b604280b5db466664c0 -- tools/cluster_shim`。

## 2. 优化目标

- 背景：BF16、gfx936 双卡、TP2、MTP K=2、FULL Graph、单请求稳定 decode 形状（`num_reqs=1`、`num_tokens=3`、`idx_mapping=[0]`）。
- 目标：压缩 TP0 host wall（`exec_host_us`）与 metadata / input 准备开销，向 10.625 ms 目标靠近；不修改模型结构、权重精度或 GPU 计算路径。
- 预期收益：消除每步重复 Python metadata 构建、常量 H2D、临时张量分配与若干小 kernel launch，从而减少 host 开销并保持逐 token 完全一致。

## 3. 修改内容与技术原理

仅新增/修改 `tools/cluster_shim/` 运行时注入文件，未改 `production_overlay/`、`src/` 或模型算法源码：

1. `tools/cluster_shim/q4_meta_fast.py`（v2，独立实现）
   - 拦截 `MambaHybridModelState.prepare_attn`；仅在严格满足 FULL Graph、非捕获、单请求 3 token、MTP K=2、3×GDN + 1×PLE builder 形态时启用。
   - 复用 GDN/PLE builder 的持久 GPU buffer、常量 views 与 CPU mask；将 aligned state-index 计算与 GDN（3 元素）/PLE（1 元素）状态索引及 `num_accepted_tokens` 更新融合为一次 Triton kernel `_q4_meta_fused_state_kernel`。
   - QSA 元数据直接写入持久 QSA buffers，缓存 builder views/常量，复用 `_build_qsa_metadata_kernel`，避免每步 Python split/组元数据重建。
   - 开关：`Q4_META_FAST`（默认 1）、`Q4_META_FAST_TOGGLE`（文件存在则关闭，用于同进程 A/B）、`Q4_META_FUSED`、`Q4_META_QSA`；任何非匹配形状/捕获/异常自动回退原 `prepare_attn`。
2. `tools/cluster_shim/q4_input_fast.py`（独立实现）
   - 拦截 `GPUModelRunner.prepare_inputs`；仅处理 `VLLM_MOE_SKIP_PADDING=1`、`max_num_reqs=1`、单请求 3 token（1 bonus + 2 draft）、`idx_mapping=[0]` 的稳定 decode 输入。
   - 初始化一次后跳过每步常量 H2D（`idx_mapping`、`cu_num_logits`、`query_start_loc`）、`is_padding` 填充与 `expanded_idx_mapping`/`expanded_local_pos` 临时分配。
   - 将 `_prepare_pos_seq_lens_kernel` 与 `_combine_sampled_and_draft_tokens_kernel` 合并为一次 Triton kernel `_q4_input_fused_kernel`，写入相同的 `positions`、`seq_lens`、`input_ids`、`logits_indices`。
   - 开关：`Q4_INPUT_FAST`（默认 1）、`Q4_INPUT_FAST_TOGGLE`、`Q4_INPUT_FAST_DBG`；非匹配形状/捕获/异常回退原 `prepare_inputs`。
3. `tools/cluster_shim/sitecustomize.py`
   - 在既有 shim 安装链后增加 `Q4_META_FAST` 与 `Q4_INPUT_FAST` 安装块（异常吞掉，不阻断启动）；未引入迁移临时 hook、调试日志 key 等本地部署私用代码。

实现约束：仅使用固定持久 address/buffer 与既有 FULL Graph replay 路径；metadata 生命周期为逐 step 写入并在 GPU 执行前完成，不跨请求复用可变状态；无新增 H2D/DtoD 同步点；未改变 TP rank 绑核或 NUMA 策略。

## 4. 环境配置

- 硬件：2× Hygon DCU gfx936（每卡 65520 MiB），128 核。
- 软件：DTK 26.04、Python 3.10.22、PyTorch 2.10.0 (hip 6.3.26113)、vLLM 0.32.0 (+flagos)、BF16。
- 模型/并行：hidden 2048、40 层（30 GDN + 10 QSA）、MoE 256 experts/top-8、TP2、单并发、MTP K=2、8192 上下文、FULL Graph、FP32 GDN 状态。
- 运行开关：`Q4_META_FAST=1 Q4_META_FAST_DBG=1 Q4_INPUT_FAST=1 Q4_INPUT_FAST_DBG=1`，另设 `Q4_META_FAST_TOGGLE=/tmp/q4_meta_fast_off` 等仅用于同进程 A/B。未启用 `Q4_ATTN_FAST` / `Q4_HOST_FAST` / `Q4_HEAD_FAST` 等额外候选。
- 测试口径：生产服务实测（非孤立微基准），`n=256` / `n=128`、固定 seed、单并发热态、decode 阶段、四行中位 TPS/TPOT；`n=256` 使用 `bench.sh --verify` 对照冻结 256-token 参考。

## 5. 性能结果

### 5.1 端到端 TPS（生产服务，四行中位）

| 测试 | 配置 | n | tps_median | tpot_mean_median (ms) | 备注 |
|---|---|---:|---:|---:|---|
| `baseline_clean_off_256` | 关闭 P0 开关 | 256 | 110.971 | 9.011 | 同发布环境基线 |
| `p0_meta_v2_256` | 仅 `q4_meta_fast` v2 | 256 | 110.561 | 9.045 | 噪声范围内，host 收益被 GPU 等待吸收 |
| `p0_input_256` | `q4_meta_fast` v2 + `q4_input_fast` | 256 | 111.900 | 8.937 | 相对基线 +0.93 tok/s（约 +0.8%，未达结构性目标） |
| 历史 `final1.json` | main 基线（参考） | 256 | 111.472 | 8.971 | 历史最佳合法中位数 |

`performance_pass=false` 均为绝对 e2e 阈值未过，不是正确性失败。`p0_meta_v2_on_128` / `p0_meta_v2_off_128` TPS 为 112.662 / 108.790 tok/s，但 n=128 不与 256 参考比较。

### 5.2 Host wall 账本（TP0，steady full-cg m=3，中位数）

| 指标 (ms) | P0 前历史 ledger* | meta v2 off（同进程） | meta v2 on（同进程） | meta v2 + input fast |
|---|---:|---:|---:|---:|
| `exec_host_us` / 1000 | 13.256 | 12.710 | 11.986 | **11.581** |
| `attn_metadata` | 4.153 | 3.800 | **0.766** | 0.786 |
| `attn_build` | 6.697 | 5.980 | —（未记录） | —（未记录） |
| `prepare_inputs` | 1.595 | 1.583 | 1.583 | **0.365** |
| `prepare_attn` | 0.499 | 0.496 | 0.495 | 0.504 |
| `preprocess_state` | 0.248 | 0.238 | 0.237 | 0.242 |
| `slot_mappings` | 0.099 | 0.095 | 0.094 | 0.095 |
| `input_embeds` | 0.523 | 0.521 | 0.516 | 0.524 |
| `model_inputs` | 0.215 | 0.213 | 0.210 | 0.215 |
| `target_host` | 5.594 | 5.445 | 7.765 | 8.538 |
| `sample_host_us` / 1000 | 6.096 | 5.959 | 6.076 | 6.219 |
| `exec_gpu` | 17.087 | 16.375 | 16.140 | 16.146 |
| `sample_gpu` | 2.907 | 2.902 | 2.903 | 2.904 |
| `step_gpu` | 19.998 | 19.278 | 19.052 | **19.058** |

\*P0 前历史 ledger 来自旧 trace 窗口的 RUN，仅作方向参考，不是同进程 A/B。同进程 on/off 对比显示 `q4_meta_fast` 将 `attn_metadata` 降约 3.03 ms，但 `target_host` 因等待 GPU 吸收约 2.32 ms，`exec_host_us` 净降约 0.72 ms。加载 `q4_input_fast` 后 `prepare_inputs` 再降约 1.218 ms，`exec_host_us` 再降约 0.405 ms；`step_gpu` 维持约 19.05 ms，说明当前端到端仍为 **GPU-bound**，host 收益尚未转化为 TPS。

## 6. 正确性结果

- `n=256` 生产验证（`p0_meta_v2_256`、`p0_input_256`）：`reference_exact=true`、`repeat_exact=true`，四行首差均为 `null`；token 级 256-token 输出与冻结参考完全一致。
- `n=128` 运行（`p0_meta_v2_on/off_128`、`p0_full_host_128`）：`repeat_exact=true`；`reference_exact=null`（该口径未对照 256-token 参考，不作 exact 判定）。
- 回退路径：prefill、捕获、非稳态形状/异常按设计走原实现；日志确认 `fast prepare_attn fused=True` 命中，prefill/capture 走 fallback。
- 数值容差：本阶段未启用 1–3 ULP 容差路线，仍为 token 级 exact 门禁。
- 跨请求隔离：P0 仅服务单请求形状，本阶段未单独执行跨请求隔离测试；状态 **UNKNOWN（未记录）**。运行时不会在请求间保留生成状态，但需要后续 P1 生产验证补测。

## 7. 构建与运行

运行时源码为 Python shim，无需重新编译算子。生产部署步骤：

```bash
# 1) 将 tools/cluster_shim/{q4_meta_fast.py,q4_input_fast.py,sitecustomize.py}
#    放入 release app 的 tools/cluster_shim/，并确认 PYTHONPATH/启动脚本加载该目录。
# 2) 启动服务（示例开关）
Q4_META_FAST=1 Q4_META_FAST_DBG=1 Q4_INPUT_FAST=1 Q4_INPUT_FAST_DBG=1 \
  bash ./start.sh
# 3) 暖机后执行 n=256 生产 benchmark + 正确性验证
Q4_PORT=8117 ./bench.sh --verify p0_input_256 256
```

同进程 A/B（可选）：

```bash
Q4_META_FAST_TOGGLE=/tmp/q4_meta_fast_off \
Q4_META_FUSED_TOGGLE=/tmp/q4_meta_fused_off \
Q4_META_QSA_TOGGLE=/tmp/q4_meta_qsa_off \
  bash ./start.sh
# 先跑 on 128，再 touch /tmp/q4_meta_fast_off 跑 off 128
```

`q4_input_fast` 代码支持 `Q4_INPUT_FAST_TOGGLE`，但当前生产启动未设置该 env；本次同进程 A/B 只覆盖 `q4_meta_fast`，`q4_input_fast` 对比通过重启前后进程 ledger 完成。

## 8. 已知问题与未完成工作

- Host wall 中位 `exec_host_us=11.581 ms`，未达到 10.625 ms 阶段目标；剩余主要项为 `sample_host_us≈6.22 ms`（verify 2.66、propose 1.97、head 0.52、commit 0.37）以及 `target_host≈8.54 ms`（GPU 等待吸收）。
- `step_gpu≈19.06 ms` 完全掩盖 host 收益，TPS 仅从 110.971 到 111.900（噪声/小幅）；需 P1 全层融合降低 GPU 时间后才可能兑现 host 收益；并需评估 GPU 降到约 13 ms 后 host 是否会成为新瓶颈。
- P0 阶段未单独补跨请求隔离测试。
- `q4_meta_fast.py` 与 `q4_input_fast.py` 仅覆盖严格单请求 MTP K=2/M=3 稳态形状；其他形状回退原路径，性能收益不适用。
- 生产运行证据原始 JSON（6 份）保留在集群 `results/`；本目录 `results_summary.json` 保存完整 summary 与原始文件 SHA256，`ledger_summary.json` 保存 ledger 汇总及口径 note。
- P1（非 MoE 全层跨段融合）尚未改源码；基于旧 trace 已完成逐层热点拆解与 GDN strided 方案设计（预期消 30 层×6 个小核，约 0.9 ms GPU；待实现与生产验收）。

## 9. 最终状态

**PASS（正确性门禁）/ 性能阶段目标未达**。P0 两项改动均通过 `reference_exact=true` + `repeat_exact=true`，并在真实生产服务中验证 host 开销下降（`exec_host_us` 13.256 历史参考 → 同进程 meta off 12.710 → meta on 11.986 → 双开 11.581 ms）；但 10.625 ms host 目标与 200 tok/s 端到端目标尚未完成，后续资源按 P1→P2→P3 推进。

## 10. 回滚方式

- 运行期快速回滚：设置 `Q4_META_FAST=0`、`Q4_INPUT_FAST=0`（或创建对应 toggle 文件）后重启服务，无需回退代码。
- 源码回滚：回退到 `c2b6d2e27c42138b3ca326587b31f9a5c28a7434`；或撤销提交 `b75b31d12dffaabf8fef7b604280b5db466664c0` 与 `3f1290cc80f6e2f7cde9d10cbe9187e34459db5e`。
- 冻结正确性基线：L15 `exp-mono-l15`（`48243636...`）/ `exp-mono-exact-l5`（`276f04df...`），本阶段未修改；发布件 `q4-release-20261220.tar.xz` SHA256 `196d3c8af980f4effe17f3d5769117729294e8bc0c456e9d87ed96ffca5ef80d`。
- 源文件 SHA256：
  - `tools/cluster_shim/q4_meta_fast.py`：`d4a985cd6af613468c83761bb685bf3e2d3cd13bb7ce7f84af5f743446cefcfa`
  - `tools/cluster_shim/q4_input_fast.py`：`7b6739407782362beb2e3b330c5dcdcf47bcdb81c79d65946ee470f47c09725e`

## 11. 证据文件

- `results_summary.json` — 6 次生产 bench summary 及原始 JSON SHA256。
- `ledger_summary.json` — 4 组 TP0 step ledger 中位数、样本行数与口径说明。
- 原始 JSON（外部保存，SHA256 见 `results_summary.json`）：`baseline_clean_off_256.json`、`p0_meta_v2_256.json`、`p0_input_256.json`、`p0_meta_v2_on_128.json`、`p0_meta_v2_off_128.json`、`p0_full_host_128.json`。
