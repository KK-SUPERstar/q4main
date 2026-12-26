# KNOWN_LIMITATIONS — 已知限制、失败实验与风险边界

> 面向使用者和外部审计者的诚实清单。在本仓库中，“跑通/编译通过/独立模块 exact”不等于“生产全场景验收通过”。当前正式基线：**127.683 TPS（BF16 / TP2 / 单并发 decode）**。

## 1. 并发与请求隔离限制（P0 级注意）

- **严格逐位一致性目前依赖 `--max-num-seqs 1`**：生产启动脚本限制每次只准入一个序列，其他 API 请求排队。它保证了单并发输出可复现，**不是多用户并发吞吐优化方案**。
- **多请求并发 near-tie 分叉历史未获解除认证**：早期测试发现 2/3/4 路并发请求在输出序列上与串行在少数位置（典型第 3 token）不一致（27 个样本中约 16–17 个一致，其余分叉）。根因指向 GDN 两条 recurrent 路径（packed warp=1 除 `sqrt` vs generic warp=4 乘 `rsqrt`）的微小浮点差（单步最大 7.45e-9）经多步递推放大后翻转 BF16 near-tie token。
- 提交 `6e10500` 曾做三处对齐（持久 FP32 state 写回、`ssm_state_indices` 全量传入、prefill GEMV opt-in split-K），但当时**尚未复测 27 样本并发一致性及混合 prefill/decode 第 3 token 翻转回归**（见旧发布说明原文，已归档）。因此在获得新的并发回归证据前：
  - 不得宣称多并发与串行逐位一致；
  - 不得用单路 127.683 / 132.179 TPS 代表企业多并发吞吐；
  - 若客户必须开并发跑多路，应明确告知 near-tie token 可能不同于串行，不要用跨批次 token SHA 做一致性硬判。

## 2. 负载与上下文覆盖边界

- **长上下文未作为当前基线验收项**：正式基线运行于 `max_model_len=8192`、生成 `n=256` 的负载。超长上下文下的 KV cache/状态显存占用、TTFT 与 decode 吞吐未在该基线中承诺。
- **采样参数覆盖有限**：正式基线采用 Greedy（`temperature=0, seed=123`）保证可精确对照。历史 Sampling（T=0.7/top_p=0.8）约 110.668 TPS 为 2026-12-20 历史口径，高熵采样下波动更大；不同温度下近 tie 输出不可与 Greedy 参考做逐位要求。
- **TTFT 长尾**：历史 `final1` 首行 TTFT 约 1955.7 ms，后三行约 495–605 ms（中位 ~562 ms）。冷启动后首请求延迟显著高于热态；`e2e_tps`（102–116 TPS 区间）与 decode-only `tps`（127–132 TPS）差距即主要来自首 token 时间与首 token 前开销。

## 3. 指标与统计误读风险

- **`tps` 不是 `e2e_tps`**：`tps` 排除了首 token 之前的 TTFT；向客户汇报“端到端生成速度”须用 `e2e_tps` 或明确标出 TTFT。
- **`tps_median` 不含最后一行 repeat 行**：直接对报告中列出的 4 个 TPS 求中位数会得到不同结果（例如 136.281 vs 127.381），原因见 [BENCHMARK.md](BENCHMARK.md) 第 3.1 节。
- **`tpot_mean_ms` 是按输出 token 摊薄的时间**，不是单次 forward 事件间隔；`14.11 ms/event` 的 Trace 账本又属于剖析事件口径，三者不可直接互换比较。
- **`performance_pass` 只是速度阈值标志**：可能为 false 而数值完全正确（例如历史冷启动长尾轮），也可能为 true 而 token 不一致——验收必须同时看 `reference_exact` 与 `repeat_exact`。

## 4. Mono Runtime v1 与 Host AR 的候选风险

- **未达生产稳定版**：`v0.1.0-rc.1` 是明确标注的 Pre-release 候选。40 层独立 Runtime Graph 的 **0.7775 ms 是净回收时间**（RCCL 12.46 ms → Host AR 11.68 ms），不是 40 层总耗时，也不是完整模型端到端收益。
- **完整模型 Mono 收益有限或为负/未证**：Layer Entry moe-only + Host AR 全模型净收益约 0.8%；Gate-1 attn HC 融合因 `exact` 失败被冻结；Host AR 两轮成绩存在波动，生产恢复后亦出现吞吐回落现象。
- **Host AR 超时与死锁风险**：若错误处理不当，单 Rank 超时后擅自切回 RCCL 会使仍在 Host AR 上等待的另一 Rank 永久阻塞。Guard（`hostar_guard.py`）已实现共享错误页置毒 + 全 Rank fail-closed，但 **Guard 默认关闭（`Q4_MONO_COMM_GUARD=0`）**，且不应在未完成故障注入统一验收前作为生产高可用承诺。
- **候选互斥关系**：`Q4_HEAD_ARGMAX_FUSED` 与 `Q4_MTP_DRAFT_WHOLE` 冲突；`Q4_DISPATCH_M3` 与 `Q4_GDN_GEMM_FAST` / `Q4_HC_SILU_EPI` 存在冲突声明（`config.py`）。多个实验开关叠加开启不在已验证矩阵内。

## 5. 复现资产与外部依赖缺口

- **模型权重不在仓库**（105.84 GiB，33 个 safetensors），权重 SHA 校验需自行执行。
- **编译出的 `.so` 二进制不入 git**（`.gitignore` 忽略部分构建与证据路径）：仓库记录源码和 `release/install_manifest_head.json` 中的预期 SHA256，外部用户需用 DTK 26.04 编译或从受信基线快照包获取。注意 GEMV `mode=4` 实测所用 `libgemv_opt_r3.so`（SHA256 `e19cc237...`）需由集成分支 `runtime/gemv_opt/` 源码编译。
- **部分脚本路径硬编码**：`tools/serve_tp2_decode.sh` 绑定 私有数据根目录下的 qwen4_vllm 目录（具体绝对前缀见脚本内 cd 行）、`venv310` 和默认端口 8101（MTP 默认 K=1），与 12-26 生产快照（端口 8117、MTP K=2）不同，跨机部署必须调整（详见 [QUICKSTART.md](QUICKSTART.md) 第 2 节）。
- **压测脚本未在 `main` tip 默认路径中**：`bench_tpot_dist.py` 原只出现在 `q4/tp2-single100-gdn-strided` 分支的 `release_snapshots/20261225/q4acc/` 路径下；现已在集成分支 `evidence/20261226_gemv_moe_p0/scripts/` 提供同内容快照供审查复现。
- **Git 提交 SHA 双轨留痕**：早期容器无外网 git 凭据时通过 OAuth 文件 API 推送的提交（如分支 tip 曾出现的 `9eb0c6b5`）产生的是 GitHub 新 SHA，原始本地提交为 `9cd0683`（映射见 `GIT_PROVENANCE.json`）。Tag `v0.1.0-rc.1` 与文档更新后的新提交均为原生 `git push`，保留原始 SHA；本仓库不重写历史。
- **上游来源部分 SHA 为 UNKNOWN**：见 [UPSTREAM_PROVENANCE.md](UPSTREAM_PROVENANCE.md)，部分依赖只记录了版本字符串（如 vLLM `0.32.0+flagos`），不能当作完整上游 commit 已精确锁定。

## 6. 硬件架构与许可边界

- 运行时验证结论仅适用于 **Hygon gfx936（65,520 MiB/卡）× 2** 与 **DTK 26.04** 组合。gfx906 / gfx928 仅有交叉编译或历史记录，不能直接宣称在本环境同等性能或正确性。
- 仓库内部自研部分按根目录 `LICENSE`（Apache-2.0）提供，但第三方派生文件、vendored BoltOPs（MIT）与外部 Hygon DTK SDK 各有许可约束（`NOTICE` 与 `docs/UPSTREAM_PROVENANCE.md`）。商用分发前请核查 DTK 厂商 SDK 再分发条款（其许可证在溯源表中标记为 `UNKNOWN`，需向厂商确认）。

## 7. 已证伪候选清单（避免重复试错）

- 失败逐位一致性：Gate-1 attn HC 融合、`Q4_GDN_AB_STRIDED`（runL）、QSA 短上下文直通、早期 HC HIP 候选。
- 正确但性能死路：MoE 去 shuffle 打散合并访存系列（M=3 退化约 +33 µs/层）、`s_sleep` 调 barrier、GEMV LDS 共享/UB8 高寄存器压力模式、QSA HC Prep 融合（收益过小，默认关闭）、自写 Triton argmax、`NCCL_PROTO=LL` / Ring。
- 完整记录见 [FEATURE_MATRIX.md](FEATURE_MATRIX.md) 第 4 节与 `evidence/20261226_gemv_moe_p0/REPORT.md`。
