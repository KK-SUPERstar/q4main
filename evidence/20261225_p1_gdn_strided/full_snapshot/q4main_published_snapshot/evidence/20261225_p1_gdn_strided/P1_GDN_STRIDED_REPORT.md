# P1 GDN Strided MTP Verify — 2026-12-25

分支：`q4/tp2-single100-gdn-strided`  
父分支：`q4/tp2-single100-host-opt` @ `b5793547d0037f582bf682a2482361cfb4d32222`  
最终状态：**EXPERIMENTAL**（n=256 token exact/repeat exact 与反向 A/B 已通过；绝对性能门禁、跨请求隔离、kernel launch/copy 计数和 GPU step 归因尚未完成）

> 本阶段只覆盖单并发、BF16、TP2、MTP K=2、FULL Graph capture size `[1,2,3]` 下严格的 3-token spec verify 形状。任何 prefill、普通 decode、混合 batch、非连续状态索引、KDA 或维度不匹配均回退原 vLLM/FLA 路径。默认开关为 `Q4_GDN_STRIDED=0`。

## 1. 来源

- 父分支：`q4/tp2-single100-host-opt`，GitHub tip `b5793547d0037f582bf682a2482361cfb4d32222`。
- 生产 GDN 固定源：`vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`，SHA256 `c8f0880767b0883e1e359c523f36fb8eb023432b43faea27851c1432fd8dd6b7`。
- 移植参考：vLLM `0.32.0+flagos` vendored FLA：
  `vllm/third_party/flash_linear_attention/ops/fused_sigmoid_gating.py`，SHA256 `000ab8996af9788fdb8843a6a3b91833e7a14c8acc0e1ea073a536330f64cb6f`。
- q4acc 注入器基线/最终 SHA256：
  - `adapt_single100.py`：`351e15e94bee09e303f787c540db596c5a91de17602ee5471330d8702703e8d4` → `bf9151934a592c01af030beb219378505a79f9b6887381cae00796b4f6cea10b`。
  - `stage_single100.py`：`4419e20649ca146c8b3848c885fa0142c8385245ec65b5b726145770103c0447` → `615f2175df87ad6ff8874ce95376580eaf7810a5e170e1cf9154ca0c654f73ed`。
- 关联冻结版本：q4mono `exp-mono-l15` → `4824363656cd3b1253b0e85791dc629edabcbae4`；正确性回退标签 `exp-mono-exact-l5` → `276f04df90fd455e77a40191a0b2e2ee53a85fae`。本阶段未修改 q4mono、L15 或 exact_l5。
- 关联实验标签：无。

## 2. 优化目标

P0 Host Metadata/Input Lookahead 后，生产账本显示 GPU step 约 `19.06 ms`、host 约 `11.581 ms`，瓶颈转向 GPU。P1 第一刀选择 30 个 GDN 层的 MTP verify 路径：原实现先 `rearrange_mixed_qkv()`，通过 `torch.split + cat + reshape` 生成连续 Q/K/V，FLA wrapper 还会对 `a/b/q/k/v` 调 `.contiguous()`，产生额外 copy/concat 小核。

目标是让 Triton recurrent update 直接读取 conv 输出 packed QKV 的 token/head/dim stride，减少每层中间张量搬运和 kernel boundary。早期设计估计每层可减少约 6 个拷贝/拼接操作、30 层约 180 次 kernel 执行；**该数量和约 0.9 ms GPU 回收量在本阶段尚未用 profiler 实测，不得作为结论引用。**

## 3. 修改内容

- `tools/q4acc/q4_gdn_strided.py`：
  - 从 vendored FLA `fused_sigmoid_gating_delta_rule_update_kernel` 移植非 KDA recurrent update；显式接收 Q/K/V/A/B 的 token/head/dim stride。
  - `prepare_spec_views()` 仅在 `Q4_GDN_STRIDED=1`、无 prefill/decode、`num_spec_decodes=1`、严格 3 token、flat 非 interleaved、K/V 维度和 FP32 state 布局匹配时返回 packed slice 视图；否则返回 `None`。
  - `fused_sigmoid_gating_delta_rule_update_strided()` 保持输出 `[1,T,HV,V]` 与 in-place state 语义。
- `tools/q4acc/q4acc_gdn_strided.patch`：对 release q4acc 的最小注入 diff：
  - `adapt_single100.py` 在 GDN spec 段调用 `prepare_spec_views()`；未命中仍调用原 `rearrange_mixed_qkv()`，计算调用按开关选择新 wrapper 或原 FLA wrapper。
  - `stage_single100.py` 将 helper 加入隔离 import tree 的复制、编译和 manifest。
- `tests/q4acc/test_gdn_strided_equiv.py`：在真实 DCU 上用 packed 非连续 Q/K/V 对比原 FLA 连续路径的输出和每个 state slot。
- 未直接修改 site-packages 固定 GDN 源；生产运行文件由 q4acc staging 从固定 SHA 源 adapt 生成。

### 调试中确认并修复的关键缺陷

1. 第一版精简 kernel 删除了 `IS_KDA` 参数，但 launch 仍传 `IS_KDA=False`，FULL Graph capture 报 `KeyError: IS_KDA`。该次启动没有正确性或性能结论。
2. 第二版 kernel 循环误写成 `for _ in range(0, T)`，循环内 `i_t` 保持初始值，导致 3 个候选 token 的 state 都写到 `ssm_state_indices[*,0]`。循环输出可暂时一致，但后续 state slot 错误；n=256 `reference_exact=false`、`repeat_exact=false`。该次 `142.452 tok/s` 是错误实现的无效数据，禁止作为收益。
3. 修复为 `for i_t in range(0, T)` 后，合成形状 `H/HV=16/16、8/16、16/32` 均得到 `out_max=0`、`state_max=0`。

## 4. 环境配置

- 硬件：2× Hygon/HCU gfx936，TP2，NUMA 绑定与 rank 对称沿用 P0 runtime。
- 软件：Python 3.10.22、PyTorch `2.10.0+hyp`、vLLM `0.32.0+flagos`、DTK 26.04。
- 模型：BF16 权重，105.84 GiB / 33 safetensors；GDN state FP32，conv cache BF16；不改变模型结构和权重精度。
- 并发/上下文：单并发，`max_num_seqs=1`，`max_model_len=8192`。
- MTP：K=2，`num_speculative_tokens=2`，`use_local_argmax_reduction=true`，async scheduling。
- Graph：`FULL_DECODE_ONLY`，capture sizes `[1,2,3]`。
- 本阶段启动保留 P0：`Q4_META_FAST=1 Q4_INPUT_FAST=1`；实验开关为 `Q4_GDN_STRIDED=1/0`。`Q4_GDN_SPEC3=0`，未启用未完成的 spec3 scan 状态提交实验。

## 5. 性能结果

口径：`Q4_PORT=8117 ./bench.sh --verify <tag> 256`；3 个固定 prompt + 同 prompt repeat，表中 TPS/TPOT 为脚本对前 3 行的 median；`tokens_per_event_mean` 约 2.0–2.43，和 MTP 多 token event 合并口径一致。

| 配置 | run 目录 | TPS median | TPOT median | P50 worst | P95 worst | reference/repeat |
|---|---|---:|---:|---:|---:|---|
| strided on，修复后首轮 | `single100.pUTsUh3m` | 114.502 | 8.733 ms | 6.214 | 18.568 | true/true |
| strided on，首轮第二次 | 同上 | 114.461 | 8.737 ms | 6.230 | 18.568 | true/true |
| strided off，同代码 fallback | `single100.qi58qMuy` | 111.332 | 8.982 ms | 6.377 | 19.061 | true/true |
| strided off，第二次 | 同上 | 111.275 | 8.987 ms | 6.389 | 19.098 | true/true |
| strided on，反向顺序复验 1 | `single100.76AZbNAg` | 114.720 | 8.717 ms | 6.197 | 18.526 | true/true |
| strided on，反向顺序复验 2 | 同上 | 114.688 | 8.719 ms | 6.287 | 18.528 | true/true |

汇总：4 次 on 平均 `114.593 tok/s`，2 次 off 平均 `111.304 tok/s`，约 **+2.96% TPS**；TPOT 平均 `8.727 ms` vs `8.985 ms`，约 **-2.87%**。测试顺序为 on→off→on，以降低时间漂移/热状态混淆，但样本量仍小，未做逐 step 分布统计。

`performance_pass=false` 是 bench 脚本的绝对 e2e/128-token 慢窗阈值未通过，不是 token 正确性失败；P95 仍有约 18.5 ms 尾部尖峰。本阶段未采集 ledger GPU/host 中位耗时，也未用 profiler 证明减少的 copy/kernel 数；不能把设计预期的 0.9 ms 或 180 次 launch 当作实测收益。

无效失败数据：修复 state 索引前 `p1_gdn_strided_256.json` 为 `reference_exact=false`、`repeat_exact=false`、首差 `[34,6,4,16]`、表面 `142.452 tok/s`；已保留 compact 证据并明确禁止引用其性能。

## 6. 正确性结果

- 有效 on/off 共 6 次 n=256：`reference_exact=true`，4 行 `first_difference_1based=[null,null,null,null]`；`repeat_exact=true`。
- 合成 kernel 等价性：H/HV `16/16`、`8/16`、`16/32`，T=3、K=V=128、`num_accepted_tokens=1`、state slots `[1,2,3]`，输出与全部 state slot 对原 FLA 连续路径最大差为 `0.0`。
- 数值路线仍为 BF16 激活/权重、FP32 recurrent state；未启用 1–3 ULP 容差，未降低 token exact 门禁。
- 跨请求隔离：**UNKNOWN**。benchmark 为单并发顺序请求，repeat exact 不等价于多请求状态隔离；需要后续交错 prompt / abort / 新会话 state slot 复用测试。
- prefill、普通 decode、混合 spec/non-spec batch、`spec_sequence_masks=None`、KDA 和非支持 head/dim 均走原路径；这些形状未在本阶段新增专项测试。

## 7. 构建与运行

部署根目录：`/root/q4-release`。

```bash
# 1) 安装 helper 与 q4acc 注入改动（release 打包路径）
install -m 0644 q4_gdn_strided.py \
  /root/q4-release/app/tools/q4acc/q4_gdn_strided.py
# adapt_single100.py / stage_single100.py 使用 q4acc_gdn_strided.patch
# 或使用同 SHA 的完整 q4acc 文件。

# 2) Python 语法检查
/root/q4-release/q4home/qwen4_vllm/venv310/bin/python -m py_compile \
  /root/q4-release/app/tools/q4acc/q4_gdn_strided.py \
  /root/q4-release/app/tools/q4acc/adapt_single100.py \
  /root/q4-release/app/tools/q4acc/stage_single100.py

# 3) 生成隔离 import tree（示例时间戳目录）
cd /root/q4-release
Q4_STAGE_DRY_RUN=1 app/tools/q4acc/stage_single100.py

# 4) 启动：on/off 仅差 Q4_GDN_STRIDED
./stop.sh
Q4_META_FAST=1 Q4_INPUT_FAST=1 Q4_GDN_STRIDED=1 ./start.sh

# 5) 生产 n=256 正确性 + 性能
./bench.sh --verify p1_gdn_strided_on_256 256

# 6) DCU kernel 等价性探针（需要可用 vLLM/Triton 运行环境）
Q4_Q4ACC_DIR=/root/q4-release/app/tools/q4acc \
  python tests/q4acc/test_gdn_strided_equiv.py
```

实际生产 staging manifest 中应包含 `q4_gdn_strided.py`，GDN 生成文件 SHA 随 adapt 内容变化；固定 site-packages GDN 源 SHA 不应改变。

## 8. 已知问题与未完成工作

- 绝对性能门禁未通过，P95 慢窗仍在；+2.96% 是小样本生产 bench 中位差异，需要更多轮次和逐 step ledger/profiler 确认。
- 未实测 GDN copy/concat kernel 消除数量、GPU 时间回收和 MTP acceptance 变化；不能与 P0 Host 收益或 L15 收益相加。
- 跨请求隔离、abort/state slot 回收、多并发、prefill→decode/spec 混合 batch 未验证。
- 仅支持非 KDA、in-place continuous batching state、严格 3-token 单 spec request 和固定末维连续布局；其他情况 fallback。
- `Q4_GDN_SPEC3=1` 的 conv+scan 融合仍有独立状态提交时机问题（任务 #87），本阶段没有启用或修复它。
- q4main 不包含完整 release site-packages；复现需要外部 `/root/q4-release`、模型权重和 DTK/PyTorch/vLLM 环境。

## 9. 最终状态

**EXPERIMENTAL**。

- 正确性：n=256 reference/repeat exact 通过；kernel 级 packed-stride 与 FLA 输出/state 完全一致。
- 性能：反向 on/off/on 小样本 A/B 约 +2.96% TPS、-2.87% TPOT，但绝对性能阈值和 GPU 结构性归因未完成。
- 工程：默认关闭、不支持形状自动回退；可作为 Integration 候选，但不能替代 Host+Mono L15 组合回归（任务 #123）。

## 10. 回滚方式

- 运行时回滚：`Q4_GDN_STRIDED=0` 后重启；`prepare_spec_views()` 返回 `None`，GDN spec 路径恢复原 `rearrange_mixed_qkv()` + FLA wrapper。
- 源码回滚：恢复 q4acc 补丁前文件：
  - `adapt_single100.py` SHA256 `351e15e94bee09e303f787c540db596c5a91de17602ee5471330d8702703e8d4`。
  - `stage_single100.py` SHA256 `4419e20649ca146c8b3848c885fa0142c8385245ec65b5b726145770103c0447`。
  - 删除/不 stage `q4_gdn_strided.py`。
- 正确性基线：q4mono `exp-mono-exact-l5` → `276f04df90fd455e77a40191a0b2e2ee53a85fae`；P0 Host 基线分支 `q4/tp2-single100-host-opt` @ `b5793547...`。
- 证据 SHA256 见 `PUSH_MANIFEST.sha256` 与 `results_summary.json` 内每个原始结果文件 hash。

## 11. Source Provenance

- 实际引入代码：`q4_gdn_strided.py` 是对 vLLM vendored FLA `fused_sigmoid_gating.py` 的**移植改造**，保留 MIT 版权声明（Copyright (c) 2023–2025 Songlin Yang, Yu Zhang）。差异是删除本模型未使用的 KDA 分支、增加显式 stride 参数和严格生产形状 gate；没有改变 recurrent 数学公式。
- 注入代码：`adapt_single100.py` / `stage_single100.py` diff 为本项目本地 q4acc staging 改造，类型为“接线/部署适配”，不是 FLA 上游文件。
- 仅研究、未在本阶段引入：BoltOPs、FlyDSL、FlashQLA/FlashInfer GDN decode、Monokernel/L15 HIP 库；不得把这些项目写成已合入来源。
- 上游完整 git commit：**UNKNOWN**。当前只能确认已安装发行包 `vllm 0.32.0+flagos`、本地 vendored 文件 SHA256 和 vLLM 公开仓库 https://github.com/vllm-project/vllm ；FLA 项目为 https://github.com/fla-org/flash-linear-attention （具体对应 tag/commit 未在本阶段解析）。
- 再分发要求：保留 FLA/vLLM 版权与 MIT/Apache-2.0 许可声明；公开 q4main 前未发现密码、私钥、连接口令或用户凭证，但完整 release 日志未整体入库。
- 上游同步：后续升级 vLLM/FLA 时，应重新核对 kernel 参数、`ssm_state_indices`/`num_accepted_tokens` 语义、state layout、`cu_seqlens` 和 spec decode 循环索引，并用 `tests/q4acc/test_gdn_strided_equiv.py` 与 n=256 exact gate 重新验收。
