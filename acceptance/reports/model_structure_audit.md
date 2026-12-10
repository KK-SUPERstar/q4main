# B07/B08 模型结构审计报告（Meta Device，CPU）

- Job ID: `1397820`
- pytest: `17 passed in 3.57s`
- 范围: 正式 Qwen4-35B-A3B 结构基准、参数名映射、TP2 分片判定、Tiny 一致性对照
- 口径: 全程 meta device / 随机张量，**未加载任何正式权重**，未打开加速器设备
- 状态图例: 已实现 / CPU 已验证 / 仿真已验证 / 待真机

> 声明: 本报告的结构与分片判定基于 config 快照与 vLLM 源码封装规则；真实建图、dtype、分片落盘与显存占用均为 **待真机**。

## 1. 结构七项断言

| # | 断言 | 基准真相 | 实测 | 结果 |
|---|------|----------|------|------|
| 1 | total layers = 40 | 40 | 40 | PASS |
| 2 | experts per layer = 256 | 256 | 256 | PASS |
| 3 | top-k experts = 8 | 8 | 8 | PASS |
| 4 | KV heads = 2 | 2 | 2 | PASS |
| 5 | head_dim = 256 | 256 | 256 | PASS |
| 6 | vocab size = 248320 | 248320 | 248320 | PASS |
| 7 | hidden size = 2048 | 2048 | 2048 | PASS |

**结论: 七项断言全部 PASS**

## 2. 正式模型 config 基准真相（text_config 快照）

| 字段 | 值 |
|------|----|
| num_hidden_layers | 40 |
| hidden_size | 2048 |
| num_experts | 256 |
| num_experts_per_tok | 8 |
| num_attention_heads | 16 |
| num_key_value_heads | 2 |
| head_dim | 256 |
| vocab_size | 248320 |
| moe_intermediate_size | 512 |
| shared_expert_intermediate_size | 512 |
| linear_num_key_heads | 16 |
| linear_num_value_heads | 32 |
| linear_key_head_dim | 128 |
| linear_value_head_dim | 128 |
| hc_count | 4 |
| hc_lowrank | 256 |
| tie_word_embeddings | False |
| mtp_num_hidden_layers | 1 |
| full-attn layers | 10 |
| linear-attn layers | 30 |
| ple_layer_ids | [2] |

## 3. Checkpoint → vLLM 参数名映射表

| Checkpoint 命名 | vLLM 模块 | 封装类 | 作用 | 分片规则 |
|------------------|-----------|--------|------|----------|
| `model.language_model.embed_tokens.weight` | `model.embed_tokens` | VocabParallelEmbedding | token embedding table | vocab-dim split over TP |
| `lm_head.weight` | `model.lm_head` | ParallelLMHead | final logits projection | vocab-dim split over TP |
| `model.language_model.layers.{L}.self_attn.q_proj.weight` | `layer.self_attn.q_proj` | ColumnParallelLinear | query projection | column (output) split |
| `model.language_model.layers.{L}.self_attn.k_proj.weight` | `layer.self_attn.k_proj` | ColumnParallelLinear | key projection | column (output) split |
| `model.language_model.layers.{L}.self_attn.v_proj.weight` | `layer.self_attn.v_proj` | ColumnParallelLinear | value projection | column (output) split |
| `model.language_model.layers.{L}.self_attn.o_proj.weight` | `layer.self_attn.o_proj` | RowParallelLinear | attention output projection | row (reduction) split + all-reduce |
| `model.language_model.layers.{L}.self_attn.q_norm.weight` | `layer.self_attn.q_norm` | RMSNorm | query head norm | replicated (tiny) |
| `model.language_model.layers.{L}.self_attn.k_norm.weight` | `layer.self_attn.k_norm` | RMSNorm | key head norm | replicated (tiny) |
| `model.language_model.layers.{L}.self_attn.indexer.index_qk_proj.weight` | `layer.self_attn.indexer.index_qk_proj` | ParallelLinear | QSA indexer QK projection | column split |
| `model.language_model.layers.{L}.self_attn.indexer.q_layernorm.weight` | `layer.self_attn.indexer.q_layernorm` | LayerNorm | indexer query norm | replicated (tiny) |
| `model.language_model.layers.{L}.self_attn.indexer.k_layernorm.weight` | `layer.self_attn.indexer.k_layernorm` | LayerNorm | indexer key norm | replicated (tiny) |
| `model.language_model.layers.{L}.linear_attn.in_proj_qkv.weight` | `layer.linear_attn.in_proj_qkv` | ParallelLinear | GDN QKV projection | column split |
| `model.language_model.layers.{L}.linear_attn.in_proj_a.weight` | `layer.linear_attn.in_proj_a` | ParallelLinear | GDN A (delta) projection | column split |
| `model.language_model.layers.{L}.linear_attn.in_proj_b.weight` | `layer.linear_attn.in_proj_b` | ParallelLinear | GDN B (beta) projection | column split |
| `model.language_model.layers.{L}.linear_attn.in_proj_z.weight` | `layer.linear_attn.in_proj_z` | ParallelLinear | GDN gate projection | column split |
| `model.language_model.layers.{L}.linear_attn.out_proj.weight` | `layer.linear_attn.out_proj` | RowParallelLinear | GDN output projection | row split + all-reduce |
| `model.language_model.layers.{L}.linear_attn.conv1d.weight` | `layer.linear_attn.conv1d` | Conv1d | GDN short convolution | replicated |
| `model.language_model.layers.{L}.linear_attn.A_log` | `layer.linear_attn.A_log` | parameter | GDN decay log parameter | replicated |
| `model.language_model.layers.{L}.linear_attn.dt_bias` | `layer.linear_attn.dt_bias` | parameter | GDN delta-t bias | replicated |
| `model.language_model.layers.{L}.linear_attn.norm.weight` | `layer.linear_attn.norm` | RMSNorm | GDN input norm | replicated (tiny) |
| `model.language_model.layers.{L}.mlp.experts.gate_up_proj` | `layer.mlp.experts.gate_up` | FusedMoE | routed expert gate+up projection | experts local-replicated, intermediate partitioned by TP |
| `model.language_model.layers.{L}.mlp.experts.down_proj` | `layer.mlp.experts.down` | FusedMoE | routed expert down projection | experts local-replicated, intermediate partitioned by TP |
| `model.language_model.layers.{L}.mlp.gate.weight` | `layer.mlp.gate` | ReplicatedLinear | router (gate) logits | replicated (tiny: H x E) |
| `model.language_model.layers.{L}.mlp.shared_expert.gate_proj.weight` | `layer.mlp.shared_expert.gate_proj` | Qwen3NextMLP | shared expert gate | TP partitioned unless replicate_shared_expert |
| `model.language_model.layers.{L}.mlp.shared_expert.up_proj.weight` | `layer.mlp.shared_expert.up_proj` | Qwen3NextMLP | shared expert up | TP partitioned unless replicate_shared_expert |
| `model.language_model.layers.{L}.mlp.shared_expert.down_proj.weight` | `layer.mlp.shared_expert.down_proj` | Qwen3NextMLP | shared expert down | TP partitioned unless replicate_shared_expert |
| `model.language_model.layers.{L}.mlp.shared_expert_gate.weight` | `layer.mlp.shared_expert_gate` | ReplicatedLinear | shared expert enable gate | replicated (tiny: H) |
| `model.language_model.layers.{L}.attn_hyper_connection.input_mix_weight_down.weight` | `layer.attn_hyper_connection.input_mix_weight_down` | GatedResidual | HC attn branch down projection | column split |
| `model.language_model.layers.{L}.attn_hyper_connection.input_mix_weight_up.weight` | `layer.attn_hyper_connection.input_mix_weight_up` | GatedResidual | HC attn branch up projection | row split |
| `model.language_model.layers.{L}.attn_hyper_connection.block_inject_weight.weight` | `layer.attn_hyper_connection.block_inject_weight` | GatedResidual | HC attn injection weight | column split (packed with down) |
| `model.language_model.layers.{L}.attn_hyper_connection.hc_norm.weight` | `layer.attn_hyper_connection.hc_norm` | RMSNorm | HC attn branch norm | replicated (tiny) |
| `model.language_model.layers.{L}.mlp_hyper_connection.input_mix_weight_down.weight` | `layer.mlp_hyper_connection.input_mix_weight_down` | GatedResidual | HC mlp branch down projection | column split |
| `model.language_model.layers.{L}.mlp_hyper_connection.input_mix_weight_up.weight` | `layer.mlp_hyper_connection.input_mix_weight_up` | GatedResidual | HC mlp branch up projection | row split |
| `model.language_model.layers.{L}.mlp_hyper_connection.block_inject_weight.weight` | `layer.mlp_hyper_connection.block_inject_weight` | GatedResidual | HC mlp injection weight | column split (packed with down) |
| `model.language_model.layers.{L}.mlp_hyper_connection.hc_norm.weight` | `layer.mlp_hyper_connection.hc_norm` | RMSNorm | HC mlp branch norm | replicated (tiny) |
| `model.language_model.hyper_connection_mixer.input_mix_weight_down.weight` | `model.hyper_connection_mixer.input_mix_weight_down` | GatedResidual | global HC mixer down projection | column split |
| `model.language_model.hyper_connection_mixer.input_mix_weight_up.weight` | `model.hyper_connection_mixer.input_mix_weight_up` | GatedResidual | global HC mixer up projection | row split |
| `model.language_model.hyper_connection_mixer.hc_norm.weight` | `model.hyper_connection_mixer.hc_norm` | RMSNorm | global HC mixer norm | replicated (tiny) |
| `model.language_model.layers.{L}.ple.ple_embedding.ngram_embedding.shard_*.weight` | `layer.ple.ple_embedding.ngram_embedding` | PLE n-gram table | engram n-gram lookup (128 shards) | device-resident, vocab-dim sharded |
| `model.language_model.layers.{L}.ple.key_proj.weight` | `layer.ple.kv_proj (key slot)` | ParallelLinear | PLE key projection | column split |
| `model.language_model.layers.{L}.ple.value_proj.weight` | `layer.ple.kv_proj (value slot)` | ParallelLinear | PLE value projection | column split |
| `model.language_model.layers.{L}.ple.norm_query.weight` | `layer.ple.norm_query` | RMSNorm | PLE query norm | replicated (tiny) |
| `model.language_model.layers.{L}.ple.norm_key.weight` | `layer.ple.norm_key` | RMSNorm | PLE key norm | replicated (tiny) |
| `model.language_model.layers.{L}.ple.norm_conv.weight` | `layer.ple.norm_conv` | RMSNorm | PLE conv norm | replicated (tiny) |
| `model.language_model.layers.{L}.ple.conv1d.weight` | `layer.ple.conv1d` | Conv1d | PLE convolution | replicated |
| `model.language_model.layers.{L}.ple.ple_embedding.layer_multipliers` | `layer.ple.ple_embedding.layer_multipliers` | parameter | PLE per-shard multiplier | replicated |
| `mtp.fc_embedding.weight` | `mtp.fc_embedding` | ParallelLinear | MTP embedding feature projection | column split |
| `mtp.fc_hidden.weight` | `mtp.fc_hidden` | ParallelLinear | MTP hidden feature projection | column split |
| `mtp.pre_fc_norm_embedding.weight` | `mtp.pre_fc_norm_embedding` | RMSNorm | MTP embedding input norm | replicated (tiny) |
| `mtp.pre_fc_norm_hidden.weight` | `mtp.pre_fc_norm_hidden` | RMSNorm | MTP hidden input norm | replicated (tiny) |
| `mtp.layers.{L}.self_attn.q_proj.weight` | `mtp.layers[0].self_attn.q_proj` | ColumnParallelLinear | MTP query projection | column split |
| `mtp.layers.{L}.self_attn.k_proj.weight` | `mtp.layers[0].self_attn.k_proj` | ColumnParallelLinear | MTP key projection | column split |
| `mtp.layers.{L}.self_attn.v_proj.weight` | `mtp.layers[0].self_attn.v_proj` | ColumnParallelLinear | MTP value projection | column split |
| `mtp.layers.{L}.self_attn.o_proj.weight` | `mtp.layers[0].self_attn.o_proj` | RowParallelLinear | MTP output projection | row split + all-reduce |
| `mtp.layers.{L}.mlp.experts.gate_up_proj` | `mtp.layers[0].mlp.experts.gate_up` | FusedMoE | MTP routed expert gate+up | intermediate partitioned by TP |
| `mtp.layers.{L}.mlp.experts.down_proj` | `mtp.layers[0].mlp.experts.down` | FusedMoE | MTP routed expert down | intermediate partitioned by TP |
| `mtp.layers.{L}.mlp.gate.weight` | `mtp.layers[0].mlp.gate` | ReplicatedLinear | MTP router | replicated (tiny) |
| `mtp.layers.{L}.mlp.shared_expert.gate_proj.weight` | `mtp.layers[0].mlp.shared_expert.gate_proj` | Qwen3NextMLP | MTP shared expert gate | TP partitioned |
| `mtp.layers.{L}.mlp.shared_expert.up_proj.weight` | `mtp.layers[0].mlp.shared_expert.up_proj` | Qwen3NextMLP | MTP shared expert up | TP partitioned |
| `mtp.layers.{L}.mlp.shared_expert.down_proj.weight` | `mtp.layers[0].mlp.shared_expert.down_proj` | Qwen3NextMLP | MTP shared expert down | TP partitioned |
| `mtp.layers.{L}.mlp.shared_expert_gate.weight` | `mtp.layers[0].mlp.shared_expert_gate` | ReplicatedLinear | MTP shared expert gate | replicated (tiny) |

映射完整性: 见 `test_structure_audit.py::test_param_mapping_is_complete`。视觉塔张量 (`model.visual.*`) 不在本文本模型审计范围内。

## 4. TP2 分片结构判定（本轮最关键结论）

### 4.1 逐族分片与每卡参数/字节（TP2, BF16）

| 参数族 | 分片规则 | 全量参数 | 每卡参数(TP2) | 每卡 GiB |
|--------|----------|----------|----------------|----------|
| embed_tokens | vocab-dim split | 508,559,360 | 254,279,680 | 0.474 |
| lm_head | vocab-dim split | 508,559,360 | 254,279,680 | 0.474 |
| self_attn.q_proj | column (output) split | 83,886,080 | 41,943,040 | 0.078 |
| self_attn.k_proj | column (output) split | 10,485,760 | 5,242,880 | 0.010 |
| self_attn.v_proj | column (output) split | 10,485,760 | 5,242,880 | 0.010 |
| self_attn.o_proj | row (reduction) split + all-reduce | 83,886,080 | 41,943,040 | 0.078 |
| self_attn.q_norm/k_norm/indexer norms | replicated (full tensor per rank) | 46,080 | 46,080 | 0.000 |
| linear_attn projections | column (output) split | 754,974,720 | 377,487,360 | 0.703 |
| linear_attn conv/A_log/dt_bias/norm | replicated (full tensor per rank) | 368,640 | 368,640 | 0.001 |
| mlp.experts (routed) | experts local-replicated, intermediate partitioned by TP | 32,212,254,720 | 16,106,127,360 | 30.000 |
| mlp.shared_expert | column (output) split | 125,829,120 | 62,914,560 | 0.117 |
| mlp.gate (router) | replicated (full tensor per rank) | 20,971,520 | 20,971,520 | 0.039 |
| mlp.shared_expert_gate | replicated (full tensor per rank) | 81,920 | 81,920 | 0.000 |
| hyper_connection (per-layer branches) | column (output) split | 335,544,320 | 167,772,160 | 0.312 |
| ple / engram n-gram table | vocab-dim split | 0 | 0 | 0.000 |
| mtp drafter layer | experts local-replicated, intermediate partitioned by TP | 836,241,408 | 422,578,176 | 0.787 |

### 4.2 与 budget.py 交叉验证

- 本审计每卡权重: **33.0822 GiB**
- budget.py 权重: **33.0742 GiB**
- 差值: **0.008 GiB**（容差 0.05 GiB，一致）
- 依据: Both models use the same TP2 formulas: vocab-dim split embed/lm_head, column/row parallel QSA, non-EP FusedMoE with intermediate partitioned by TP, shared expert partitioned, router/gate replicated. Residual differences come from envelope approximations in the GDN/HC estimates.
- 状态: CPU 已验证 (arithmetic); sharding on real card 待真机

### 4.3 分片判定

- 真实 vLLM 分片下每卡权重: **33.082 GiB**，门槛 60.781 GiB → 在门槛内
- 反事实（专家/词表全部复制，不按维分片）每卡: **66.109 GiB**，超出门槛 **5.328 GiB**
- 完全复制的张量（均为小参数）:
  - mlp.gate router (H x E, tiny)
  - mlp.shared_expert_gate (H, tiny)
  - q/k norms, HC norms, indexer norms (per-head, tiny)
  - linear_attn conv1d / A_log / dt_bias

**判定: TP2 sharding is by-dimension for embed/lm_head/vocab, QSA QKV/O, GDN projections, MoE intermediate and HC projections. Routed experts are local-replicated per rank but their intermediate size is partitioned by TP (FusedMoE non-EP), not copied at full size. The only fully replicated tensors are router/gate/norm/conv parameters, which are tiny. No replicated parameter drives the per-card weight above the 33.074 GiB budget; the replicated-everything counterfactual lands above the 60.781 GiB gate.**

> 结论: 不存在被复制的大参数导致每卡权重显著超过 33.074 GiB 预算；专家在非 EP TP 下本地保留全部专家，但中间维度按 TP 切分，并非整份复制。

## 5. Tiny Qwen4 与正式结构一致性

### 5.1 缩小维度映射表

| 正式字段 | 正式值 | Tiny 字段 | Tiny 值 | 说明 |
|----------|--------|-----------|---------|------|
| num_hidden_layers | 40 | layers | 2 | formal mixes 10 full-attn + 30 linear-attn layers; tiny has 2 homogeneous layers |
| hidden_size | 2048 | hidden | 32 | formal hidden feeds HC multi-stream repeat(1, hc_count=4) |
| num_experts | 256 | experts | 3 | formal routes 256 experts through FusedMoE grouped GEMM; tiny loops per expert |
| num_experts_per_tok | 8 | (top-k, implicit) | 1 | tiny argmax selects one expert; formal top-8 weighted combine |
| num_key_value_heads | 2 | heads | 2 | tiny heads=kv heads (no GQA); formal GQA: 16 Q heads, 2 KV heads |
| num_attention_heads | 16 | heads | 2 | formal Q heads 16; tiny collapses Q/KV heads to one count |
| head_dim | 256 | head_dim | 8 | formal head_dim 256 with partial rotary factor 0.25 |
| vocab_size | 248320 | vocab | 24 | formal uses VocabParallelEmbedding + ParallelLMHead over 248320 tokens |
| moe_intermediate_size | 512 | 2*hidden | 64 | formal expert inner 512; squared-ReLU MoE activation |
| shared_expert_intermediate_size | 512 | (absent) | 0 | tiny has no shared expert branch |
| linear_num_key_heads | 16 | heads | 2 | formal GDN: 16 key heads x 128 dim; tiny reuses QSA head count |
| linear_num_value_heads | 32 | heads | 2 | formal GDN: 32 value heads x 128 dim; tiny reuses QSA head count |
| ngram_size | 3 | ngram | 4 | formal PLE n-gram kernel 3 over the engram table; tiny kernel 4 |
| hc_count | 4 | (absent) | 0 | formal HyperConnection has 4 gated-residual streams; tiny has none |

### 5.2 模块保留清单

| 模块 | Tiny 对应 | 保留 |
|------|-----------|------|
| token embedding | emb | 是 |
| lm_head / output projection | head | 是 |
| full-attention QSA (q/k/v/o) | wq/wk/wv/wo | 是 |
| GDN linear attention (gate/beta/state) | wg/wb, _gdn | 是 |
| MoE router / gate | rut | 是 |
| MoE routed experts (up/down) | mlp_in/mlp_out | 是 |
| PLE / engram n-gram table | ple/ple_proj | 是 |
| shared expert branch | — | 否 |
| HyperConnection gated-residual streams | — | 否 |
| QSA indexer (retrieval) projections | — | 否 |
| MTP drafter layer | — | 否 |

**Tiny 保留模块**: token embedding, lm_head / output projection, full-attention QSA (q/k/v/o), GDN linear attention (gate/beta/state), MoE router / gate, MoE routed experts (up/down), PLE / engram n-gram table

**Tiny 缺失模块**: shared expert branch, HyperConnection gated-residual streams, QSA indexer (retrieval) projections, MTP drafter layer

### 5.3 放大后会触发不同代码路径的维度（Tiny 通过不能代表正式通过）

- **expert count 3 -> 256**: per-expert Python loop becomes FusedMoE grouped GEMM; expert map / EP partition and routing capacity must be exercised
- **vocab 24 -> 248320**: embedding/lm_head become vocab-parallel tensors; logits gather and partition must be checked at formal width
- **GQA heads 16 Q / 2 KV**: KV head repeat/interleave, RoPE partial-rotary on 256-dim head; tiny has no KV/Q head separation
- **hidden 32 -> 2048, hc_count 4**: HC multi-stream combine/split and lowrank down/up weights; tiny has no HC branch
- **layer mix 10 full / 30 linear**: per-layer dispatch on layer_type; PLE hook at layer 2; tiny runs two homogeneous layers
- **intermediate 64 -> 512**: expert inner-width activation (squared ReLU) and grouped GEMM N dimension; tiny inner is 2*hidden
- **shared expert**: shared expert gate + 3 projections, fused-shared-expert decision; tiny omits the branch entirely
- **MTP drafter**: draft layer hidden/embedding projections, acceptance loop; tiny has no speculative path

**一致性结论: Tiny keeps the residual composition, router, QSA, GDN and PLE gather but omits shared expert, HyperConnection, QSA indexer and MTP. Tiny passing does NOT imply a formal-model pass: it validates the maths of the retained paths only; every omitted module and every enlarged dimension above must be re-checked at formal shape before formal-model sign-off.**
