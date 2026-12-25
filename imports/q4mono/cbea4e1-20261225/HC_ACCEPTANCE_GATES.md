# 分段融合统一验收模板（HC 基线模板 → GDN → QSA → MoE）

适用对象：任何用 Monokernel/Hybrid 替换生产 Modular 分段（HC/GDN/QSA/MoE/MTP）。
每个分段必须依次通过四道门禁，且每道门禁留下可复现 JSON 证据；任一门禁失败不得默认开启该分段。

## Gate 1 — 算子一致性（数值责任定位）
- 固定真实权重、真实布局、BF16、无量化；关闭随机权重原型作为验收依据。
- 逐个 sub-stage 对照**生产真实算子链**（不是抽象 torch 公式）：
  - 记录每个 stage 的 `nz / numel`、最大绝对误差、最大 ULP、首个差异下标及两侧数值。
  - 检查 fp32 累加顺序、FMA vs 独立 mul/add、归约树、fp32/bf16 舍入时机、sigmoid/exp 精度。
- 覆盖 M=1/2/3/4（decode/MTP verify），每档至少 12 组固定 seed；输出 sha256 冻结基线。
- 通过标准：确定性 Triton 边界（如 HC S0）必须 0 差异；BLAS 累加树差异必须定位到具体 GEMM 并记录发生率/ULP，若存在需 Gate 3 全场景验证并保留 waiver。
- HC 现状：`hc_operator_gate.py`；ro/xn 逐位 0，lora 偶发 1/1024 元素 1 ULP（hipBLAS down 累加树）。

## Gate 2 — 状态一致性（布局/生命周期/提交回滚）
- 零拷贝绑定验证：`data_ptr / shape / stride / dtype / device / TP rank / owner 强引用`，禁止仅用 Python 对象身份。
- 状态 ABI 对照：GDN conv/ssm live/candidate、QSA KV cache slot/stride、MTP accepted/commit、请求槽复用。
- 检查 prefill→decode→verify→commit/rollback 全流程；状态改动逐位 hash 对照；不得污染 Modular 回退路径。
- 通过标准：状态地址/布局/生命周期全部匹配；commit/rollback 后状态逐位一致，无越界/串扰。

## Gate 3 — Token 一致性（端到端指纹）
- 使用真实 OpenAI API、真实模型/缓存、贪心 temp=0、MTP K=2。
- 套件至少覆盖：短问候（20~24 tok）、128 tok 解码、256 tok 长输出、>=86th token 回归、~2000+ token 长上下文检索、MTP 接受率变化场景。
- 采集 `logprobs.content[].token` 序列、内容 sha256、token sha256、usage、耗时；与 Modular 基线逐 token 比较，输出首个差异 token 下标。
- 通过标准：全部 prompt 的首个差异 token 为 null、token 序列与内容 hash 全等；任何 1-ULP 差异导致翻位即失败并回退定位。
- 工具：`hc_token_gate.py --out ...` / `--compare baseline current`。

## Gate 4 — 性能收益（真实端到端）
- 固定 Qwen4-35B-A3B BF16 TP2、gfx936×2、MTP K=2、max_num_seqs=1、CUDA Graph 开启。
- 预热 >=3 次，记录 >=5 次 128/256-token 请求的端到端 tok/s、TPOT p50/p95、kernel launch 数；区分 prefill 与 decode。
- 对照同会话 Modular 基线；记录跨段融合减少的显存读写/launch/同步量，不能只报单算子微基准。
- 通过标准：真实 API 单窗口端到端有稳定收益且不劣化其他门禁；否则保留该分段 Modular 路径。

## 切换与回退
- 环境变量：`Q4_MONO_MODE=modular|hybrid|mono`；`Q4_MONO_SEGMENTS=hc,gdn,qsa,moe,mtp` 逐段开关（当前已接入 hc）。
- 权重始终从 live vLLM 参数零拷贝 alias；禁止重复加载整套模型。
- 默认生产服务保持 Modular；验证完成后显式开启已通过四门禁的分段。

## HC 实测闭环记录（2026-12-24，真实生产 40 层）

- **生产真实算子链（重要）**：live `combine_and_mix` 在未开启 `Q4_HC_HIP_CANDIDATE` 时走
  `hc_up_gate_mix_silu_fast(raw down lora slice, stride=272)`；同时 down 投影的
  `UnquantizedLinearMethod` 被 `_SplitKGemvLinearMethod` 替换（`Q4_GEMV_SPLITK=1`，M≤16 走
  `q4_gemv_bf16_nt_splitk_fused_cg`）。因此 down **不能用 `F.linear`/hipBLAS 复刻**：
  M=3 实测 module split-K 与 `F.linear` 最大差 0.125；必须调用 live 模块或同一 split-K kernel。
- **HC S2 精确语义**：`x = v * 0.25f; v = x / (1 + __expf(-x))`，结果按 bf16 RNE 舍入后再做
  up 点积；不能用 `hc_silu`（x*sigmoid）或先独立 silu 再算。S2 直接接收 raw down slice
  (`lora_ld` 字段，路径 stride=272)，与 `q4_hc_up_gate_mix_silu_strided` 逐位一致。
- **Hybrid split 路径**：S0 mono（`q4_hc_s0_launch`）→ live `input_mix_weight_down_block_inject`
  （共享权重，split-K）→ S2 mono（`q4_hc_s2_launch`）。权重全部零拷贝 alias。
- **Gate1 独立 48 组（M=1..4）**：对照 live `q4_hc_up_gate_mix_silu_strided`，ro/xn/inj/bi 全部 0 mismatch。
- **Gate1 生产内嵌审计（40 层、TP2 双 rank、M=1/3）**：81/81 次 `combine_and_mix` 的
  `ro / block_input / injection` 全部 0 差异；`ws.xn` 对生产 `hc_combine_norm` 全 0 差异。
- 审计开关：`touch /tmp/q4_mono_audit`（eager 模式生效；CUDA Graph 捕获前不存在则该分支不捕获）。

## HC Gate4 性能 A/B 与逐段回退决策（2026-12-24 深夜，真实 40 层）

- **Gate1 复验**：S0 uint4 向量化 + norm 预取、S2 共享 silu/权重预取/按行 grid 版本，对照 live
  `q4_hc_up_gate_mix_silu_strided` 的 48 组（M=1..4）：`ro/xn/lora/inj/bi` 全部 0 mismatch。
- **真实 kernel 时间（torch.profiler，单次 launch，不含 Python 开销）**：
  - M=1：mono S0 `6.50µs` vs 生产 Triton combine_norm `4.60µs`（+1.90µs）；
    mono S2 row-grid `7.18µs` vs 生产 up_gate_mix `6.56µs`（+0.62µs）。
  - M=3：mono S0 `6.28µs` vs 生产 combine_norm `4.52µs`（+1.76µs）；
    mono S2 row-grid `12.50µs` vs 生产 up_gate_mix `12.29µs`（+0.21µs）。
  - MT 权重共享版 S2：M1 `7.29µs`、M3 `14.76µs`（M3 权重共享但并行度不足；row-grid 版并行度
    接近生产但冷 L2 下会重复读权重，需在整链 A/B 中确认）。
- **Gate4 整链 A/B（同会话，OpenAI API，256 token 分布基准）**：
  - Modular 参考：`tps_median=106.758, tpot_mean_median=9.367ms`（`bench_modular_hc_ref.json`）。
  - Hybrid HC（新 S0 向量化 + MT S2）：`tps_median=102.521, tpot_mean_median=9.754ms`
    （`bench_hybrid_hc_vec.json`）；相对旧 S2 的 101.063/9.895 提升约 1.4%，但仍慢于 Modular
    约 4%，**Gate4 未通过（无稳定正收益）**。
- **结论/处置**：按四门禁规则，HC 暂不作为默认生产分段启用；恢复 `Q4_MONO_MODE=modular`
  稳定服务。Hybrid 代码与逐段开关保留（`Q4_MONO_MODE=hybrid Q4_MONO_SEGMENTS=hc`）。
- **后续必须**：HC 想在 Gate4 转正，需做跨段融合（减少显存读写/launch/同步）而非单 kernel 替换；
  当前 S0/S2 单独替换最多只能接近生产（仍差约 2µs/HC 调用）。下一步按用户要求推进 GDN 四门禁模板。
