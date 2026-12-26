# Q4 Mono 夜间结构性融合审计与基线复现（2026-12-26 02:30–03:05 CST）

## 结论

**未达到 200 tok/s。** 本轮没有把理论回收量、profiler 扰动数据或截断 benchmark 当成达标结果，也没有在缺少生产 token/状态回滚门禁时把未接线的 GDN/QSA 实验核宣称为已生效优化。

当前默认集成版本在同一模型、TP2、BF16、MTP K=2、单请求、FULL_DECODE_ONLY 口径下复现稳定：

| 轮次 | TPS 中位 | TPOT 中位 | reference exact | repeat exact |
|---|---:|---:|---|---|
| n=256 r1 | **127.434** | **7.847 ms** | PASS | PASS |
| n=256 r2 | **127.433** | **7.847 ms** | PASS | PASS |

四轮 prompt 的 `tokens_per_event_mean` 分别为 `2.429 / 2.125 / 2.008 / 2.429`，与此前 A/B/A 中约 127.32 TPS 的结果一致。

n=128 诊断轮的 `reference_exact=false` 已核实是**参考长度不匹配**：候选输出 128 tokens，参考 JSON 为 256 tokens，首个差异位置均为第 129（缺失/截断边界），不是前 128 token 数值分叉；该轮 `repeat_exact=true`。性能数据只用于 ledger 采集，不替代 n=256 正式 A/B/A。

## 当前 trace 归因（单步 profiler，仅作候选排序）

数据来自同一重建库版本的 `profiler_on2_128` trace：

- TP0 GPU event duration 合计约 **17.458 ms**；TP1 约 **23.878 ms**。两者是多 stream event duration 求和，包含重叠和 NCCL 等待自旋，**不能直接等同于 wall critical path**。
- TP0 主要类别：
  - `hc_moe_fused`：5.968 ms / 42 次。
  - `dense_splitk_gemv`：4.493 ms / 223 次。
  - RCCL：2.000 ms / 90 次。
  - QSA：1.051 ms / 76 次。
  - elementwise/copy/fill 等：0.927 ms / 186 次。
  - head/argmax/max：0.716 ms / 5 次。
  - HC 小核：0.658 ms / 132 次。
  - GDN strided：0.461 ms / 30 次。
  - D2D memcpy：0.445 ms / 93 次。
- TP1 最大异常是 RCCL event duration 约 **8.436 ms / 90 次**，显著高于 TP0 的 2.000 ms；更可能反映 rank 间到达顺序、负载偏斜或通信等待，而不是 TP1 实际传输了 4 倍数据。需要同版本 OFF/ON、TP0/TP1 对齐时间线和 host span 后才能区分真实传输、等待自旋与图捕获扰动。

n=128 稳态 step ledger 的既有中位仍为：`step_gpu_ms≈16.7315`、`target_gpu_ms≈13.777`、`sample_gpu_ms≈2.880`、`propose_gpu_ms≈2.277`、`draft0≈1.161`、`draft_next≈1.077`、`verify≈0.537`、`head≈0.488`、`exec_host_us≈7157.7`、`sample_host_us≈6254.8`。

## 源码审计决定

### 已在生产真实调用路径

- `Q4_MONO_MODE=hybrid` 且 `Q4_MONO_SEGMENTS=moe` 时，`Qwen4ExpDecoderLayer.forward()` 在 attention/GDN/QSA 完成后调用 `HybridMoE.run()`。
- 该融合段包含 MLP HC combine/mix、routed MoE、shared expert 和输出 workspace，不是单独 routed GEMM。
- MoE 输出后由 Python `torch.distributed.all_reduce(out)` 完成 TP 归约。
- Attention 侧 HC、GDN/QSA 主体仍走 vLLM/FlagOS 生产路径；`HybridHC` 与 `Q4_MONO_SEGMENTS=hc,gdn,qsa` 的其余解析不等于已经接入当前生产模型。

### 已有隔离成果但不能写成生产收益

- q4mono 中存在 `mono_gdn_layer*.hip`、`q4_split_gdn_mixer_launch`、链内 split-vs-single kernel 数值 PASS 和随机权重性能数据，但历史融合账本明确标注：**生产 token 正确性、MTP rollback、变化 slot graph replay、跨请求状态隔离和端到端 A/B 均 NOT TESTED**。
- 旧 `Q4_GDN_FUSED=1` conv+scan 候选只覆盖 `num_actual_tokens==1` 的非 speculative decode；当前稳态是 M=3 verify，不能通过简单打开默认值覆盖主路径。历史评审要求先完成 indexed slot、FP32 state、MTP 拒绝回滚和全链 A/B。
- `q4_split_moe_ar_launch` / `q4_split_gdn_mixer_ar_launch` 不能仅凭符号名直接替换当前 MoE 输出 AR；此前源码核查确认其核内 peer 对象和当前生产归约对象不一致，且通用 peer AR 有元素数、偶数和单 block 限制。
- `Q4_HEAD_FAST=1` 已包含 target 直接 GEMM 与 draft split-K GEMV；独立 `max_kernel`/argmax 仍存在。进一步收益需要把 argmax/top-token epilogue 做进设备核，而不是再改 Python dispatch 开关。

因此本轮没有在无人值守条件下直接启用未完成状态回滚验证的 GDN/QSA 持久化核，也没有重复 du_mma/fragment/top-k/环境变量枚举。

## 下一结构性候选（按证据排序）

1. **同版本 Mono ON/OFF 对齐 trace**：使用相同 n=128/256、graph capture、MTP K=2 和 prompt，补齐 TP0/TP1 kernel/memcpy/NCCL 计数与 host interval；重点解释 TP1 RCCL 等待偏斜。
2. **GDN/QSA→HC MLP 边界零拷贝**：先消除 Python 侧 contiguous/index/copy 和可复用 workspace，再考虑接入已通过链内数值测试的 mixer 核；必须覆盖 M=3 verify、MTP 接受/拒绝、slot 变化和跨请求隔离。
3. **HC↔MoE 相位重叠**：L15 整核约 142 µs/层，内部 router/top-k/barrier/shared/routed 已有历史相位数据；只有在不改变 BF16 累加顺序和 grid 同步正确性时才做相位重排。
4. **MTP draft head epilogue**：将 draft GEMV 与单 token argmax/top-token 选择融合，减少 logits 落地和独立 max kernel；保持 greedy 与采样语义。
5. **RCCL overlap 单层试点**：仅在确认 TP1 长 NCCL event 是可隐藏等待后，试验独立 stream/计算-通信重排；若端到端 A/B 不稳定立即回退。

## 复现与回退

- 环境文件：`/root/q4-release/evidence/20261226_night_mono/integration_l15.frozen.env`。
- 生产模型补丁：`/root/q4-release/app/production_overlay/vllm/models/qwen4_exp/amd/model.py`，SHA256 `1b8ef8e12b0af670a3be7480b9e27647b3c01c6a5717c6feac7b330addbad1bc`。
- 补丁前备份：同目录 `model.py.bak_mono_l15_20261226_0112`，SHA256 `a0bf6fe3fa797efe1f288ffb70226efa0d65389bf98439ea1e35c6604f843ef4`。
- Mono 重建库：`/root/q4-release/app/libs/q4mono_l15/libq4layersplit_optl15_rebuild.so`，SHA256 `bc6c5f27dd56b788fac139693896621dd57e8b202df45e92b374d75aa1c8f660`。
- q4mono 源码：`/root/private_data/q4mono` HEAD `cbea4e1690a5e21439198bb3f38eccc861036159`。
- q4main 本地：`/root/private_data/q4main` HEAD `cbae248120e255366209e848a9ddba4409a5151b`。

## 原始证据

- `night_mono_on_256_baseline_r1.json` SHA256 `6550e79661b58f124688f2901b113a1684362bd5fa141b83ed276f427a8b5bfd`
- `night_mono_on_256_baseline_r2.json` SHA256 `704ec2f445c99639753f8a14d786907d6a645982d2fc92ac80a9872fbe342743`
- `night_mono_on_128_r1.json` SHA256 `dbd9b87d17c053cdfe5e4d73cf14b042a053421758084ba51f64fc2b86ae2c22`
- `CURRENT_TRACE_ATTRIBUTION.json` SHA256 `9351d1678a66e3b083a9e3ac1b2e91a211fb10acdf6e247ff1487aa3831db3f4`
- 集群目录：`/root/q4-release/evidence/20261226_night_mono/`
