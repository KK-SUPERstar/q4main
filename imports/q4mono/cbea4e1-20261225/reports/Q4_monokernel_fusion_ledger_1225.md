# Q4 MonoKernel 跨段融合账本与实机验证（2026-12-25）

## 0. 当前结论

- `base1220`（8117）仍为冻结 reference / 回退服务，`health=200`；未改生产 overlay、site-packages 或旧动态库。
- 本轮没有继续历史 `next_v9` 追溯，回到 **GDN → HC mlp → MoE/Shared 跨段融合** 主线，完成两项实际代码/构建/真机验证：
  1. 修正测试脚本 ctypes ABI（`HP.lora_ld`、`GP.accepted_dev`、`MP.w_s_*`），此前 TP2 `rc=-4` 是测试结构体落后于 C++ `Params`，不是内核失败。
  2. 为 MoE 共享专家新增**分离 gate/up/down 指针零拷贝 ABI**，打通 live vLLM `shared_expert.gate_proj/up_proj/down_proj` alias 阻塞；不加 launch、不拷贝、与融合布局逐位一致。
- 跨段链正确性（链内单核 vs 两核 split）：输出 `bi_attn/gdn_out/bi_mlp/moe_out/sg`、router ids/weights、GDN `conv_state/ssm_state` 全部 **max_abs=0, exact=1.0 PASS**。
- 生产 token 级正确性/整链 A/B：**NOT TESTED**。本轮所有性能均为隔离随机权重 M=3 真机数据，不能替代生产端到端验收。

## 1. 版本、构建与证据绑定

- Git commit：`07ec1f1deca890095ae09bea6cdcdd1b05a0d462`（`q4mono` 原无 `.git`，本轮初始化并绑定修改文件）。
- 编译器：`dcc 25.10.0 / hipcc (clang 17.0.0)`
- 编译命令：`hipcc -O3 -shared -fPIC -std=c++17 --offload-arch=gfx936 -I/workspace/q4mono <src> -o /workspace/build/ledger_cur/<lib>`
- 新库（未覆盖旧生产库）：
  - `libq4layersplit_sh.so` `e6f6c77dd93086ed35fce3e17ad37be2d41b6d5fc31095fa6078c182ff440294`
  - `libq4gdnlayer_sh.so` `1984413c745594ab012a68473aeb0a0306ff093c3dae49f7c517c0e7303acf2c`
  - `libq4gdnlayerprof_sh.so` `87ba3cccfb45c72362a830ebbeee2904647240f5ba9dbfd1c7fc8dde04c28d41`
  - `libq4chaingm_sh.so` `798f50dd2b2d1ac56d1f07dc41d565755bd93cb7e0720cdd15f2f71733fe0b8e`
- 源码 SHA256、evidence 日志 SHA256 与结构化记录见 `Q4_monokernel_fusion_ledger_1225.json`。

## 2. 跨段融合账本（M=3，gfx936，隔离随机权重）

| 融合段 | Launch/层 | Grid barrier/层 | 名义 HBM 中间量节省 | 真机耗时（µs） | 正确性状态 |
|---|---|---:|---:|---|---|
| 单核完整 GDN 链（HC attn→GDN→HC mlp→MoE+Shared） | 1 | 9（+MoE mailbox 轮询） | 0 B（当前仍落全局 workspace；需 PMC 量化实际 DRAM） | event 256.6；旧独立 4 启动 359.9；split 2 核 255.3 | 链内 split vs 单核 bit-exact **PASS**；对生产 Modular **NOT TESTED** |
| TP2 split GDN 链（mixer→AR→mlp→AR） | 2 custom + 2 RCCL (~4) | 8 | 0 B（同全局 workspace）；通信边界 2 次 | mixer 103.2；mixer+AR 142.2；mlp 139.6；mlp+AR 185.6；整层 334.5；两次 AR 合计 91.8 | allreduce 语义/rank 一致性 **PASS**；无 AR 负对照按预期分叉 **PASS**；生产 token **NOT TESTED** |
| MoE Shared 分离 ABI | 0 增量 | 0 增量 | 避免 3.15 MB/rank/层一次性拷贝（30 层 94.4 MB）与额外共享副本 | 同核 139.5 vs 139.5（Δ=0.0，噪声内） | split vs fused 逐位 **PASS**；alias 7 条 data_ptr 绑定 **PASS**；融合共享专家被拒 **PASS** |

单核分段周期（`libq4gdnlayerprof_sh.so`，clock64）：hc_attn 49372、barrier1 6556、gdn 121108、barrier2 2384、hc_mlp 48108、barrier3 7576、moe 132408，总 367512 cycles；按 1.8GHz 折算 204.2µs，与 event 256.6µs 差异属实际运行频率（约 1.43–1.45GHz）折算差，报告以 event 时间为准。

关键结论：**当前跨段融合的真实收益来自 Kernel Launch 与 grid barrier 减少、L2 驻留改善；还没有减少全局中间缓冲的名义 HBM 读写量（0 B）**。下一步若要主张显存带宽收益，必须做纯 Decode 的 DRAM counter / rocprof 取证，并用融合把 `xn/lora/qkvz/conv_out/norm_out/H/gu` 等中间量留在 LDS/寄存器或减少往返后再验收。

## 3. 生产 40 层 trace 基线（未清洗，仅作排序候选）

来源：`/public/home/libaibai2/q4-release-dist/q4-release/runs/single100.7riwuQbH/ledger/mtp_step_trace_tp0_pid157280.json`（包含 Prefill / MTP verify / 重叠，未过滤纯 Decode）。

| 排序 | Kernel | calls | 总耗时 µs |
|---:|---|---:|---:|
| 1 | fused_moe_kernel | 84 | 4523.3 |
| 2 | q4gemvsk::gemv_nt_splitk_mk<4,true> | 123 | 2633.3 |
| 3 | q4gemvsk::gemv_nt_splitk_fused_cg<4> | 245 | 2524.2 |
| 4 | ncclDevKernel_Generic_4 | 89 | 2000.7 |
| 5 | up_gate_mix_warp_silu<4,2048> | 87 | 1156.7 |
| 6 | _qsa_sparse_paged_gqa_splitk_kernel | 12 | 978.7 |
| 7 | DtoD memcpy | — | 940.0 |
| 8 | elementwise | 156 | 865.3 |
| 9 | gemv_splitk_mk<1,true> | 6 | 849.4 |
| 10 | topk_gating_softmax | 42 | 485.2 |
| 11 | fused_sigmoid_gating_delta_rule_update | 30 | 458.8 |
| 12 | _hc_combine_norm | 83 | 454.3 |
| 13 | silu_and_mul | 82 | 452.7 |
| 14 | _q4_head_lin | 1 | 407.4 |
| 15 | _causal_conv1d_update | 30 | 179.7 |
| 16 | gated_norm | 30 | 164.0 |
| 17 | _qsa_prepare | 12 | 123.0 |

按原始调用次数估算 Modular 每层约 27–30 次 device kernel（未过滤纯 Decode）。这解释了为何单核/双核链在当前隔离测试中可比 4 次旧启动快约 100µs/层；但**该对比对象是旧独立库，不是生产 Modular 链路**，不能直接宣布生产收益。下一步必须先在停服窗口内采集纯 Decode + FULL CUDA Graph trace，重新按关键路径和可消除延迟排序，再做真实 A/B。

## 4. 四门禁状态（本阶段）

| 门禁 | 状态 | 证据 / 缺口 |
|---|---|---|
| 算子一致性（链内 split vs 单核） | **PASS** | `test_chain_vs_split_gpu.log`：bi_attn/gdn_out/bi_mlp/moe_out/sg/resid/inj 全部 max_abs=0，router ids/wt 全等 |
| 状态一致性（GDN conv/ssm） | **PASS**（链内） | 同日志 conv_state/ssm_state max_abs=0 exact=1.0；跨请求隔离、MTP 拒绝回滚、Graph Replay 生产集成 **NOT TESTED** |
| Token 一致性（生产 256-token） | **NOT TESTED** | 未改生产服务，未做真实权重整链 A/B |
| 性能收益（生产端到端） | **NOT TESTED** | 隔离 M=3 数据仅证明启动/同步优化方向；生产 A/B 未做 |
| Shared 分离 ABI | **PASS** | `test_shared_expert_abi_gpu.log`：逐位一致、alias 零拷贝、融合共享专家拒绝、耗时 Δ=0.0µs |

## 5. 本轮修改清单

1. `moe_seg2_chain.inc`：`Params` 末尾新增 `w_s_gate / w_s_up / w_s_down`；共享专家 gate/up 按 row 指针分离读取，down 读取 `w_s_down`，非空时绕过 `w13_s/w2_s`；零新增 launch/barrier/中间量。
2. `mono_engine.py`：`MP` 同步新增 3 指针；`MoEWeights` 与 `_moe_param` / QSA `mlp` 路径传递可选的分离共享专家权重。
3. `vllm_weight_alias.py`：`_bind_moe` 绑定 live `shared_expert.gate_proj/up_proj/down_proj` 为 `w_s_gate/w_s_up/w_s_down`（零拷贝、data_ptr/shape/dtype 校验）；融合 shared 布局继续显式 `AliasError`，不静默拷贝。
4. 测试 ABI 修复与新增：
   - 修复 `test_gdn_layer.py`、`test_gdn_split.py`、`test_tp2_gdn_layer.py`、`test_gdn_layer_prof.py` 的 `HP/GP/MP` 字段。
   - 新增 `test_shared_expert_abi_gpu.py`、`test_chain_vs_split_gpu.py`、`bench_gdn_tp2_ledger.py`。
5. 未改：`base1220`、旧生产目录、旧动态库、`q4_mono_hybrid.py` 生产 hook 默认路径。

## 6. 阻塞与下一步

1. **零拷贝共享专家已解除**，但生产 GDN/MoE hook 仍未接入 base1220 overlay：需要停服窗口或隔离副本，验证 live vLLM 参数 alias 后跑 256-token。
2. `Q4_MONO_SEGMENTS` 中 `gdn/qsa/moe/mtp` 仍无生产 hook；接入前不要让它们“静默生效/静默忽略”，应在接线时显式校验并记录 dispatch 路径。
3. 下一步优先做：纯 Decode FULL CUDA Graph trace → 生产同硬件同输入 A/B（先 GDN→MoE/Shared 两核 split，带 RCCL）→ 256-token `reference_exact/repeat_exact` → 再用真实数据决定是否把 mixer/mlp 压成单核或 PeerComm 单核，以及是否值得消除全局中间 workspace 的 HBM 往返。
4. QSA indexer、PLE、MTP verify/commit 生产接线继续保留 NOT TESTED；所有测试继续 PASS/FAIL/NOT TESTED 三态并保留原始日志。
