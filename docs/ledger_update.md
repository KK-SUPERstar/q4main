
## V. 2026-12-11 接管轮（主 Agent 接管，HEAD ed95fd6 → 5bd0811）

- **接管核验（八项复测）**：HEAD ed95fd6 工作区干净；smoke_math_tools ALL_PASS=True；
  test_math_models 10 passed；baselines_v3 复算 121.96/147.94/179.77/201.43 逐字一致；
  Slurm [REDACTED_CLUSTER] 69 节点/8832 核；git fsck 无 error。SSH 凭据文件（用户渠道）就位。

- **R06 MoE 生产接线（完成，CPU 已验证）**：交接阻塞点（quant_method.apply 内含
  routing）经数学建模解决——modular 路径 forward_modular 接收预计算 topk_ids，
  无需触碰 routing。新增间接索引内核 q4_moe_bf16_grouped_indirect.hip：
  expert-id 间接索引（权重零拷贝；权重复制方案 Roofline 否决：+1.28 GiB/step）。
  down 单输入 SwiGLU 变体（h 寄存器内消费）。同库编译 libq4moe_bf16.so（RC=0）。
  CPU 差分（作业 1403532）ALL_PASS=True：量化地板 linf≤3.7e-3、成对置换乱序不变量
  逐位一致、边界形状全过。Z3（作业 1403598）ALL_PROVEN=True：守卫语义下
  W/Y/X 索引必在界内、eid 守卫前提 UNSAT、ROWS4 尾部块守卫必要性 SAT。
  生产接线：moe_fused.py ctypes 守卫层 + patch_moe_fused.py 幂等 patch
  （venv unquantized_fused_moe_method.py forward_native，.q4bak 备份）。

- **GDN A/B/C 数学决策（完成，语义澄清）**：生产 output_gate_type=sigmoid
  （config.json 实测），RMSNormGated(sigmoid) 在 _output_projection——与 v3
  的 silu 输出门不同语义。A 内核 silu 门控融合不适用；A/B/C 无门控版缺 conv1d
  严格劣于已接线 conv+scan（q4_gdn_conv_scan.hip 已含 conv+scan+门控前计算）。
  C 级（T 步单 launch）保留为 MTP 多 token 专用候选（适用域审计支持单 token
  收益 0）。**结论：A/B 级不接线（数学依据：语义不匹配+无增益），C 级待 MTP
  场景再评估**——不因"内核已完成"强行接线。

- **GDN 无 aiter 回退（核验完成）**：decode 回退链 causal_conv1d_update
  （vLLM 原生 ops/causal_conv1d）+ fused_recurrent_gated_delta_rule_packed_decode
  （FLA Triton）均无 aiter 依赖；forward_hip 的 aiter 仅用于投影，缺失时走
  forward_cuda（torch）。回退结构已满足"无 aiter"要求。

- **R07 前置（完成）**：MoE All-to-All 不存在于 Qwen4Exp TP2 生产路径
  （use_ep=moe_parallel_config.use_ep，Qwen4Exp 未启用 EP；all2all_utils 仅
  EP 配置使用）。R07 通信预算中 MoE a2a 项应剔除（待真机复核后修订台账）。

- **质量门禁（用户规范落地）**：tools/preflight.py 六模式统一入口（py/shell/
  upload/patch/z3/submit）；ruff 0.17.7 离线部署（--break-system-packages）；
  AGENTS.md §8 超算规范 + §9 质量门禁；同类错误根因（Z3 变量×2、引号×4、
  上传错乱×1、参数顺序×3）已建自动化防护。build_ops.sh gfx936 增强段。

- **Slurm 作业台账**：1403092/1403229/1403338/1403353/1403498/1403532（CPU 差分
  迭代）1403579/1403598（Z3 证明）；全部 --gres=none、8/4 核、git_sha 头。
