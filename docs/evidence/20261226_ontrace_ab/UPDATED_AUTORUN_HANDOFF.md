# Q4 200 TPS 自动续跑交接（2026-12-26 02:23 CST）

## 硬目标与红线

- 目标：2026-12-26 08:00 前在 gfx936 双卡、BF16、TP2、MTP K=2、单路生产链路达到并由真实 benchmark 证明 >200 tok/s。
- 禁止伪造收益、把理论回收量相加、把错误 token/无效高 TPS 当结果、跳过 reference/repeat exact 与跨请求隔离。
- 每个候选必须单变量、可回退、记录源 commit/文件 SHA、原始 JSON/日志和重启 A/B/A。
- 已证伪方向不得重复：du_mma/fragment/top-k/低 M GEMV 枚举、QSA 短上下文直通、旧 HC HIP 单段替换、copy 黑名单、NCCL LL/Ring、MTP K=1/K=3、多个 MoE tile 局部候选、未推进 GDN state index 的假高 TPS 路径。

## 连接

在云主机 `vm` 使用本目录脚本：

```bash
/home/user/Doubao/chats/38458947902360322/q4r_ssh.sh 'bash -s' <<'REMOTE'
hostname
REMOTE
```

脚本通过持久 askpass 读取本机 secret 文件；不得把口令、私钥、Cookie 写入文档、Git、日志或总结。若 secret 失效，停止并请求用户重新提供迁移实例登录方式。

- 迁移实例：`ssh -p [REDACTED_PORT] [REDACTED_USER].[REDACTED_ID]@[REDACTED_HOST]`，远端工作用户/进程属主为 root。
- 生产根：`/root/q4-release`
- q4mono 源：`/root/private_data/q4mono`，HEAD `cbea4e1690a5e21439198bb3f38eccc861036159`
- q4main 本地：`/root/private_data/q4main`，本地含 provenance 提交；远端 `KK-SUPERstar/q4main`。

## 当前最佳真实结果

Host P0 + GDN Strided + 同源码重建 Mono L15 MoE hybrid，n=256：

- Mono ON r1：127.323 TPS，TPOT 7.854 ms。
- Mono OFF：115.043 TPS，TPOT 8.692 ms。
- Mono ON r2：127.325 TPS，TPOT 7.854 ms。
- reference_exact/repeat_exact 全 true；最终 ON 跨请求 A→B→A→C→A 与客户端中断后顺序请求黑盒通过，logprob 最大差 0。

口径：`Q4_MONO_SEGMENTS=moe` 实际进入 `HybridMoE.run()`，包含 MLP HC combine/mix + routed MoE + shared expert，不是单独 routed GEMM。重建库 SHA256 `bc6c5f27dd56b788fac139693896621dd57e8b202df45e92b374d75aa1c8f660`，不是旧冻结二进制 `5883654cc5a2347da9aa67591052837f054fe86550e912132ec9ff739cf9d216`。

## 本轮新增负收益配置

- `Q4_TARGET_GREEDY=1`：exact 通过，但 126.289/126.315 TPS，约 −0.8%，不启用。
- `NCCL_IB_DISABLE=1`：exact 通过，126.402/127.271 TPS，相对噪声内无收益，不保留。
- 已恢复 `/root/q4-release/evidence/20261226_host_gdn_l15/integration_l15.env` 默认集成 ON，`/health` 正常，32-token 冒烟 SHA256 `216b4ba8b2eac168a8fdacc929d16cba07b380a13b930b50b28df0e1eb4a1153`。

## 性能缺口

n=128 稳态 ledger 中位：`step_gpu_ms=16.7315`、target 13.777、sample 2.880、propose 2.277、draft0 1.161、draft_next 1.077、verify 0.537、head 0.488；`exec_host_us=7157.7`、`sample_host_us=6254.8`。

MTP 平均有效 token E≈2.125 且 Host/GPU 充分重叠时，200 TPS 对应约 10.625 ms/step；当前仍差约 6.1 ms。开关微调无法补齐，需要结构性融合/重叠。

## 下一研发优先级

1. **先补同版本 OFF trace 与 ON trace kernel/memcpy A/B**，确认 GDN strided 实际消除的 copy 数，避免凭类别聚合宣称收益。
2. **P1 非 MoE 全层融合**：GDN/QSA→HC 中间张量零拷贝、重复 norm/copy/fill/elementwise 小核、HC 与后续 kernel boundary、安全 workspace 复用。HC 单段替换历史约慢 4%，必须做跨段融合而非重复单 kernel。
3. **P2 MTP 尾段**：draft 整层融合、draft head+argmax epilogue、减少 logits 搬运/launch；保持接受率和采样语义。
4. **通信重叠只做小试**：当前生产 attention 输出已由 vLLM/RCCL 归约；`q4_split_moe_ar_launch` 的核内 peer AR 对象是 `hc_mlp.prev_block`，不能误当 MoE 输出 AR。`q4_peer_allreduce_launch` 有 n≤8192、偶数、单 block 限制，不适合直接覆盖 M=3、8192 维 MoE 输出。
5. GDN `Q4_GDN_FUSED=1` 的旧 conv+scan 候选只覆盖单 token，且历史评审要求先验证 graph slot、FP32 state、MTP rollback；不得在未完成门禁前直接默认开启。

## 证据位置

- 集群：`/root/q4-release/evidence/20261226_host_gdn_l15/`
- 云主机完整初版包：`/home/user/Doubao/chats/38458947902360322/q4_host_gdn_l15_integration_20261226.tar.gz`，SHA256 `21d681ed47bdb00b94b2a1a0886c08c7ac15482f9aca648f66fcf25b96a18738`。
- 云主机配置 A/B 包：`/home/user/Doubao/chats/38458947902360322/q4_config_ab_negative_20261226.tar.gz`，SHA256 `013d386812c97c647c67b7c8c4e3bd1c972794e107363215abdccd5634e45b8d`。
- GitHub 分支：`q4/host-gdn-l15-integration-20261226`；精简摘要提交 `12bdaea901ba06c7b6931549ff24ca7c3141f8c3`，负收益 A/B 提交 `553f4edd6af33b861f83975601f64cc4f47a697a`。完整原始证据尚未全部进 Git。

## Benchmark 方法

```bash
E=/root/q4-release/evidence/20261226_host_gdn_l15
PY=/root/q4-release/q4home/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10
cd /root/q4-release
Q4_PORT=8117 "$PY" app/tools/q4acc/bench_tpot_dist.py \
  --tag <tag> --out "$E/<file>.json" --n 256 \
  --reference results/p1_gdn_strided_on_ab2_256_r2.json
```

重启必须 source 对应 env；服务端口固定 8117；启动后模型加载可能 3–7 分钟，健康检查超时后继续轮询，不要误判进程失败。

## 2026-12-26 03:05 自动续跑更新

- 未达到 200 TPS；默认 Mono ON 服务复现稳定：n=256 r1/r2 分别 **127.434 / 127.433 TPS**、TPOT 7.847 ms，reference/repeat exact 均通过。
- n=128 诊断轮的 exact=false 是 128 vs 256 参考长度截断（首个差异位置 129），repeat exact=true，不能当作数值分叉或正式性能成绩。
- 单步 trace 归因已存集群 `/root/q4-release/evidence/20261226_night_mono/CURRENT_TRACE_ATTRIBUTION.json`：TP0 event sum 17.458 ms，`hc_moe` 5.968 ms、split-K GEMV 4.493 ms、RCCL 2.000 ms；TP1 RCCL event 8.436 ms，优先怀疑 rank 到达偏斜/等待自旋，需同版本 ON/OFF 对齐 trace，不能直接当作传输带宽。
- q4mono 中 GDN/full-layer chain 与 `q4_split_gdn_mixer_*` 只有隔离链内证据；生产 token、MTP rollback、slot graph replay、跨请求隔离未闭环，不能直接宣称生产融合收益。`Q4_GDN_FUSED` 仅 M=1 非 spec，不覆盖当前 M=3 verify。
- 本地 q4main 提交 `722180202a3ebdc3ba339f3b54961b0f1e2c56b9`；GitHub `q4/host-gdn-l15-integration-20261226` 已推送 `evidence/20261226_night_mono/README.md`（远端 blob/commit 见 MCP 返回）。
- 云主机证据目录：`/home/user/Doubao/chats/38458947902360322/q4_night_evidence_20261226/`。
- 下一轮若继续：先检查远端 `/tmp/q4_autorun_20261226.lock` 与 benchmark/重启进程；优先做 ON/OFF 同口径 trace，再选择 GDN/QSA→HC 边界拷贝/workspace 或 MTP head epilogue；禁止直接开启未完成状态回滚门禁的实验核作为默认路径。

## 2026-12-26 02:58 CST 同版本 ON/OFF ledger A/B 与恢复

- 仍未达到 200 TPS；本轮没有落地新的融合代码，因此不宣称新的端到端收益。
- 使用当前同源码重建库与冻结 env（SHA256 `0bd69ff5ace0122eaa177114bb30da9fdec077c26b144d2d518e2314d476765d`）完成同版本重启对照。带 CUDA event ledger 的 n=256：
  - Mono ON：126.750 TPS、TPOT 7.890 ms，reference/repeat exact=true。
  - Mono OFF：114.503 TPS、TPOT 8.733 ms，reference/repeat exact=true。
  - 该轮有 ledger 插桩开销，正式成绩仍以无 RECORD marker 的 benchmark 为准。
- 最后 80 个 FULL_DECODE_ONLY、M=3 step 的 TP0/TP1 高度对称；TP0 中位：`step_gpu` ON 16.7323 ms / OFF 18.5250 ms（−1.7926 ms），`target_gpu` 13.7794 / 15.5507 ms（−1.7713 ms），`sample_gpu` 2.8817 / 2.9046 ms（仅 −0.0229 ms）。ON host 中位 `exec_host=7.117 ms`、`sample_host=6.189 ms`，host 与 GPU 异步，不能相加。
- sample 嵌套段 ON 中位：`propose=2.2774 ms`、`draft0=1.1613 ms`、`draft_next=1.0770 ms`、`verify=0.5387 ms`、`head=0.4891 ms`；这些 event 存在嵌套/重叠，不能直接求和。结论：Mono MoE 收益在 target/exec 段，MTP draft/head/sample 是独立结构池。
- OFF 对照后已重启恢复 Mono ON；无 ledger n=256 恢复成绩 **127.683 TPS、TPOT 7.832 ms**，reference/repeat exact=true。
- 恢复后跨请求黑盒：A→长B→A→短C→A→客户端中断→A/异长B/A，A 的 token/text/logprob 全一致，最大 logprob 差 0；abort 请求 HTTP 200 后 `/health=200`。原始结果：`cross_request_restore_20261226.json` SHA256 `15e80c8fd523f6287c91944fe83e4472f40939c569741e7e42e09bb7ece09e47`。
- 证据目录：集群 `/root/q4-release/evidence/20261226_ontrace_ab/`；q4main 分支 `q4/host-gdn-l15-integration-20261226` 本地提交 `ccd03a4645a675e4e0093b6a570bcaafbc4c4369`（`docs/evidence/20261226_ontrace_ab/`）。
- 云主机证据包：`/home/user/Doubao/chats/38458947902360322/q4_ontrace_ab_20261226_0300.tar.gz`，SHA256 `cf248c744de7ba3c3fc1e5cc8b7ddc224c6f65782c81a609ec9138d7d917486e`。
- 下一轮结构判断：优先在真实生产 `Qwen4ExpDecoderLayer.forward` 上做 GDN/QSA→HC、HC→MoE 输入/norm、MoE→HC/residual 的边界零拷贝与小 kernel 消除；MTP 侧单独评估 draft 整层与 head+argmax epilogue。`mono_engine.GDNLayer`/`q4_split_gdn_mixer_*` 仍是带独立 workspace/参数布局的隔离原型，未绑定真实生产 state、MTP rollback 与变化 slot graph，不能直接开为默认路径。
