
## 2026-12-24 真实权重/真实状态接入验证（生产服务 live 未改动）
- 真实权重：`real_weights.py` 补齐全量元数据校验（40 层 / 30 GDN / 10 QSA / MTP，963 tensor）；`real_loader.py` 将单层真实 BF16 权重映射进 `GDNLayer`/`QSALayer` 权重对象。
- 真机实测（[REDACTED_Q4_SSH_ENDPOINT]:[REDACTED_PORT], libaibai2, gfx936×2, live pid 11785 保持运行，每卡 ~5GB 空闲）：
  - `test_real_gdn_gpu.py`：真实 checkpoint layer0 rank0 GDN（单层加载 14.2s，821MiB）kernel vs torch 参考：core max_abs≈1e-5（ref rms≈6.7e-4）、normed max_abs≈7.7e-3（bf16 gate 边界）、ssm state max_abs≈1.24e-4（ref rms 6.74e-3）、conv state max_abs≈2.44e-4；PASS。
  - `test_real_qsa_prepare_gpu.py`：真实 layer3 rank1 QSA prepare：qkv max_abs≈1.2e-4、q_out≈1.9e-6、gate≈1.2e-4、K/V cache 写入逐位一致（exact=1.000）；PASS。
- MTP 状态协议（GPU 实测）：GDN kernel 新增 device 侧 `accepted_dev`（Params 末尾，graph-safe），candidate 模式写入 `[M,4096,3]` conv / `[M,16,128,128]` ssm 快照且不触碰 committed state；`test_real_state_gpu.py` 证明 row t 与独立非 candidate 前缀运行逐位一致（exact True），`mtp_commit`（新增 `sel_dev` = accepted-1）按 accepted=1/2/3 提交逐位一致；`REAL_STATE_GPU_PASS`。
- 重编译：`libq4mtpcommit.so`、`libq4layersplit.so`、`libq4gdnseg1m.so`（旧库备份 `libq4layersplit.so.bak_pre_mtpstate`）。
- 仍需 GPU/工程缺口（不得标记完成）：
  1. 40 层独立真实权重同时驻留需 ~31GB/rank，live 服务占用后仅 5GB/卡；需停服窗口或独立实例才能整链权重绑定与三模式 A/B。
  2. 生产 vLLM QSA 主 KV cache 为统一 `[blocks, kv_heads, block_size, 2*head_dim]`（K/V 交错 stride），mono QSA prepare/core 目前是独立 contiguous kc/vc，需加 stride ABI 才能零拷贝绑定真实 cache；当前真实 KV 写入仅验证到独立 paged cache 布局。
  3. QSA indexer（index_qk_proj / compress_ratio=4 压缩池化 / budget=2048 分页 top-k）仍未实现；层 PLE（layer_idx=1，ple_layer_ids=[2]）未实现，纯 Monokernel 需实现或明确拒绝，Hybrid 可交给 Modular。
  4. vLLM Model Runner overlay 接线与三模式 A/B 尚未开始（未写 runner 适配文件）。

## 2026-12-24 停服窗口：40 层真实权重双卡加载 + QSA KV stride ABI
- 按用户授权临时停掉 Modular 生产服务（bundle stop.sh，原 pid 11785；停后双卡各 2MiB 占用，health 000）。未改 bundle 文件；恢复命令：`bash /public/home/libaibai2/q4-release-dist/q4-release/start.sh`。
- `test_real_40_gpu.py`（真实 checkpoint，双进程 TP2，每 rank 单独 32.13GiB 权重）：
  - rank0 全 40 层真实权重加载 25.5s（单进程冷启 24.7s），rank1 31.2s，权重总量 32.13GiB/rank，共 40 个独立层对象（30 GDN + 10 QSA）。
  - RCCL allreduce 边界（每层 mixer/mlp 各一次）跑 2 步：warm step 约 14–16ms（包含 Python 80 次 allreduce，不是生产计时口径），输出 finite；`RANK_EQUAL True`（rank0/rank1 输出逐位一致）。
  - 单 rank NO_AR 两步入：step 13.75ms，finite，验证 40 层共享真实状态在进程中可连续推进。
  - 备注：当前 QSA 使用原型 indexer/paged cache 语义，不是完整 QSA 生产质量；该测试证明 40 层真实权重绑定、TP2 边界与真实状态链可运行。
- QSA KV stride ABI：
  - `qsa_prepare.hip`/`qsa_core_tail.hip` Params 末尾新增 `kv_stride`（0=原 contiguous kc/vc，512=生产 `[blocks,1,page_size,512]` K|V 交错统一缓存）；`QSAWorkspace.bind_main_cache(kv_cache)` 零拷贝绑定 base/base+256 元素、stride=512。
  - `test_qsa_stride_gpu.py`：交错缓存路径 vs contiguous 路径 attn partial/hc_ro/inj 全部 exact=True；写入 K/V 与 contiguous 参考逐位一致。`QSA_STRIDE_GPU_PASS`。
  - 已重编译 `libq4qsaprepare.so`/`libq4qsacoretail.so`（备份 `.bak_prestride`）。
- 未完成（下一步）：
  - vLLM Model Runner overlay 真实接线（生产 `Qwen4ExpDecoderLayer.forward` 尚未调用 mono；当前测试是独立进程直接调用 mono_engine）。
  - QSA Indexer 真实语义（index_qk_proj/compress ratio4 池化/budget 2048 top-k）仍为原型；PLE layer1 未实现（Hybrid 应保留 Modular）。
  - 共享同一份 GPU 权重：本轮 mono 从 checkpoint 独立 pack 了 32.13GiB/rank；尚未改成直接 alias vLLM 参数存储，因此三模式共享权重尚未达成，后续必须改为 vLLM param 视图绑定而非复制。
  - 三模式实际 A/B 尚未跑。

## 2026-12-24 零拷贝权重 alias 合同与接线阻塞
- 新增 `vllm_weight_alias.py`：按 data_ptr/shape/stride/dtype/device/rank 严格校验把 live vLLM 参数直接绑定为 mono 权重命名空间，保存 owner 强引用；任何拷贝、非连续视图、设备不一致均抛 `AliasError`。
- 支持来源：HC（`input_mix_weight_down_block_inject.weight` [272,8192]、`input_mix_weight_up.weight` [8192,256]、`hc_norm.weight` [8192]）；GDN（`in_proj_qkvz.weight` [6144,2048]、`in_proj_ba.weight` [32,2048]、`conv1d.weight` view(4096,4)、A_log/dt_bias local16、norm.weight [128]、out_proj.weight [2048,2048]）；QSA（`qkv_proj.weight` [4608,2048]、`o_proj.weight` [2048,2048]、q_norm/k_norm [256]、indexer.index_qk_proj.weight [640,2048]、q/k_layernorm [128]）；MoE routed `experts.w13_weight` [256,512,2048]、`experts.w2_weight` [256,2048,256]、gate [256,2048]、shared_expert_gate [1,2048]。
- 明确阻塞（不拷贝、不静默绕过）：
  1) 生产 shared expert 目前以独立 `shared_expert.gate_proj/up_proj/down_proj` 或融合进 experts 的形式存在，mono MoE kernel 的 `w13_s [512,2048]`/`w2_s [2048,256]` 需要融合布局；在不允许拷贝的前提下必须给 mono kernel 增加分离 gate/up/down 指针或 extra expert 行寻址 ABI，尚未改 kernel。
  2) PLE 层（layer_idx=1）mono 无 kernel，纯 Monokernel 必须拒绝执行该层，Hybrid 路由给 Modular；后者需要 Model Runner 的分层调度接线。
  3) 生产 vLLM Model Runner 尚未消费 mono；需要从 `get_forward_context().attn_metadata` 提取并注入 slots/block_table/GDN spec state 索引以及 MTP 延迟提交，且验证 graph capture/回放无运行期回退。
- CPU 合同测试 `test_vllm_alias_cpu.py` 通过（验证拒绝非 CUDA、data_ptr 拷贝检测、owner 生命周期）；尚未在 CUDA 上跑通真实 live 模型绑定。
- 临时停服测试结束，已重新启动生产 bundle（start.sh），等待模型加载验证 health。
