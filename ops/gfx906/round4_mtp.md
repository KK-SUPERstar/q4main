# 第四轮：MTP 投机解码专项 + 统一优化注册表

2026-12-09。MTP 提升至 P0，与 GDN、QSA 同轮推进。
平台 gfx906 + DTK 26.10，编译全部在 login01 CPU 节点。
语义来自已验收的 N5 资产（`optests/t_n5_*`，36 + 75 PASS），本轮只做性能与状态管理，
不重复验证语义。

---

## 1. GDN SSM 状态回滚：不需要拷贝，代价在 L2

N5 已确认语义（`gdn_attention.py`@559-569）：**token t 之后的状态写槽 t，
回滚 = 从槽 `num_accepted-1` 续算**。所以回滚是槽指针赋值，不是 memcpy。

本轮测的是"写不同槽"相对"原地反复写"的代价：

| K | 写 K 个不同槽 | 原地写同一槽 | 每步代价（槽 / 原地） |
|---|---|---|---|
| 1 | 97.99 µs | 98.04 µs | 97.99 / 98.04 µs |
| 4 | **471.57 µs** | **386.81 µs** | 117.89 / 96.70 µs |

结论一：**K=1 时两者完全一致**（98.0 vs 98.0），证明多槽寻址本身零开销——
只是基址不同。

结论二：**K=4 时多槽慢 22%**（471.6 vs 386.8）。原因不是拷贝，是工作集：
原地写始终碰同一个 2 MiB，L2（4 MB）全命中；4 个槽摊开成 8 MiB 工作集，
每次冷访问。pressure 组 472.25 µs 与普通组一致，说明这 22% 是真实的
工作集效应，不是被压力冲刷出来的假象。

结论三：**回滚成本 0**。槽索引赋值，无 memcpy、无 kernel。

**显存代价（用户明确要求单独记录）**：
- 单层 1 槽 = 32 head × 128 × 128 × 4 B = **2 MiB**
- 投机窗口 K=4 → 5 槽 = 10 MiB/层
- 30 个 GDN 层 → **300 MiB 额外常驻**

这是 MTP 在 16 GB 卡上的真实预算项。可以用"只对投机窗口开槽、历史段单槽"
把 5 槽降到 5 槽（无法再降），或用 bf16/fp16 存槽把 300 MiB 压到 150 MiB
（但 SSM 状态是 fp32 累加，降精度需重新验收）。

注：本基准用的是 v1 结构（每 lane 一列串行 128 行，42.8 GB/s），
绝对值不代表最优（`b05.gdn_decode_v2` 同尺寸是 53.8 µs / 78.9 GB/s）。
**22% 的相对差在 v2 结构上需要重测**，因为 v2 更快、更吃 L2，
槽摊开的惩罚可能更大而不是更小。

---

## 2. 多 Token 并行验证：只拿到 1.53×，理论上限 8×

真实 lm_head：`[248320, 2048]`，970 MiB。

| K | 总耗时 | 带宽 | 每 token | 相对 K=1 |
|---|---|---|---|---|
| 1 | 2023 µs | 503 GB/s | 2023 µs | 1.00 |
| 2 | 3283 µs | 310 GB/s | 1642 µs | 1.23 |
| 4 | 5738 µs | 178 GB/s | 1435 µs | 1.41 |
| 8 | 10544 µs | 97 GB/s | 1318 µs | **1.53** |

权重只读一次，K 个 token 分摊，**理论上限是 8×**，实测只有 1.53×。

原因查清了：`verify_k` 用 `float acc[8]` 加运行时下标 `acc[q]`，
K 是运行期变量，编译器无法把累加器放进寄存器，全部 spill 到 local memory；
每读一次权重就要对 local memory 读 K 次写 K 次。K=1 时 503 GB/s（read 上限
721 的 70%）说明单 token 路径是对的，K>1 全被 spill 吃掉。

另外 512 线程配置全线更差（279 GB/s @ K=1）：每 CTA 只读一行 4 KB，
512 线程分摊等于每线程 8 B，反而破坏了 128 B 事务。

**结论：当前实现不能作为 MTP 的验证路径。** 修法明确——把 K 做成编译期模板
参数（`verify_k<4>`），累加器落寄存器，预期能到 4–6×。这一条列为下一轮
第一优先，因为它决定 MTP 有没有正收益：如果 verify 只省 1.5×，
而 draft head 又额外花一次 lm_head，MTP 整体就是负收益。

**这条是 MTP 的生死线，必须先解决再谈接线。**

---

## 3. Rejection Sampling：融合是负收益，应做 epilogue

greedy 语义（`rejection_sampler.py`@726）：接受直到 `draft != target_argmax`，
拒绝位填 **target argmax**（不是 draft）。本轮 `nacc` 全部正确：
K=1→1、K=4→2、K=8→2。

| K | 融合 ballot | 仅写 draft |
|---|---|---|
| 1 | 4.54 µs | 3.88 µs |
| 4 | 5.24 µs | 4.13 µs |
| 8 | 5.76 µs | 3.94 µs |

**融合反而慢**，因为 ballot + 逐位扫描的成本高于省下的那一次 launch。
两者都在 3–6 µs，全是 launch 下限。

结论：**不要单独 launch rejection kernel**。它应该作为 verify kernel 的
epilogue（此时 logits 已在寄存器/共享内存里，不需要再读一遍），
或者干脆留在 host 侧——K=8 时 5.76 µs 相对 verify 的 10.5 ms 只占 0.05%。

---

## 4. Draft Head 计算

本轮没有单独跑完整 draft head（fc → attn → moe → lm_head），因为第 2 节
已经证明 lm_head 的 verify 路径本身不成立，串起来测会得到一个由缺陷支配的
数字，没有信息量。已单独验证的两块：
- `fc_embedding` 融合：29.98 µs / 560 GB/s（20.7×，上一轮）
- `lm_head` verify：见上，待模板化后重测

**MTP 完整链路的本轮判定：不具备接线条件。** 阻塞点在 verify 的
寄存器 spill，不在算法、不在回滚、不在 rejection。

---

## 5. 统一优化注册与自动放行机制

新增 `ops/common/opt_registry.py`（不依赖 torch / vLLM，可在无卡节点自测）
与 `ops/common/test_opt_registry.py`（9 组、24 项断言，全部 PASS）。

**每个功能记录 11 个字段**：`fid / board / name / impl / hw / status /
correctness / speedup / preconditions / default_policy / fallback / acceptance`。
`speedup` 强制写清基线（"vs hipblasGemmEx(m=1) 26.82 ms"），
没有基线的数字不算结果。

**四种状态**：`EXPERIMENTAL`（未端到端测）→ `BENCH_VERIFIED`（微基准有数）→
`HW_VERIFIED`（目标卡正确性+性能+稳定性通过）→ `REJECTED`（实测无收益/不安全，终态）。

**自动放行**：`resolve()` 的判断顺序是
1. `REJECTED` → 永久关闭，理由带实测结论（即使 policy 写 ON 也不开）
2. 架构不在 `hw` 集合 → 关闭，理由写架构
3. 前置条件不满足 → 关闭，理由点名是哪一条；**未知谓词一律 fail closed**
4. 该架构有完整 acceptance → **开启，并覆盖过期的 OFF 默认值**
   （reason 写 `auto-promoted`，不需要任何人手改启动参数）
5. 否则按 policy 走

**"禁止实验状态永久关闭"** 靠第 4 条落实：一旦验收记录完整，`default_policy`
是 OFF 也会被提升为启用。反过来，**验收通过却被关掉会进 `warnings`**，
并由回归测试覆盖。

**调用验证**：`note_call(fid)` 累计实际进入优化路径的次数，
`assert_effective()` 只认 `enabled 且 calls>0`。**开关打开但从未被调用，
一律算未启用。** 这正是用户要求的"禁止仅检查配置开关"。

**启动日志**（gfx906 实跑输出节选）：

```
[opt] capability arch=gfx906 warpSize=64 cu=64 dtype=fp16 tp=1 dtk=26.10
[opt] enabled 7/12
[opt] ON  b01.gemv_dispatch   BENCH_VERIFIED backend=...gemv_dispatch  policy AUTO, bench verified
[opt] off b03.router_v2       BENCH_VERIFIED backend=fp32 dot + serial top-8  policy OFF
[opt] off b04.mlp_full_fusion REJECTED       backend=two-stage launch  no gain: one CTA per expert
[opt] ON  b05.gdn_decode_v2   BENCH_VERIFIED backend=...v2_warp_coalesced  12.3x
...
```

**回归测试覆盖的边界**（全部 PASS）：
- 同名功能重复注册 → 拒绝
- 非法 status / policy → 构造即报错
- REJECTED 即使 policy=ON 也不开
- 未知前置条件 fail closed 且理由明确
- 在某架构验收通过不会启用另一个架构
- 验收通过但被前置条件挡住 → 产生告警且点名
- 验收通过且无阻塞 → 自动提升，**不**产生告警
- `status_dict()` 可 JSON 序列化且含全部必需字段

**已登记 12 项**，覆盖 8 个板块：B01 GEMV、B03 Router、B04 grouped / MLP 融合
（后者 REJECTED）、B05 GDN decode、B06 indexer / sparse（后者 OFF 待验收）、
C02 查表 / PLE 融合、C03 Graph（REJECTED）、C04 MTP fc / SSM 槽。
D01/D02 无授权，不登记；A 系列是硬件基线不是优化项。

**尚未完成的部分（明确记录，不含糊）**：
- 注册表目前是独立模块，**还没有接进 vLLM 启动路径**。接入点是
  `EngineArgs.__post_init__` 之后调 `resolve()`、`build_logger` 时输出
  `boot_log()`、每个优化 kernel 的 C++ 侧在首次进入时回调 `note_call`。
- gfx936 的 `acceptance` 字段全部 `False`，因为没上过机。**没有任何一项
  被标成 HW_VERIFIED**，所以 gfx936 上不会有功能被自动提升。
- `detect()` 的 arch 探测依赖 `hy-smi` 输出匹配，未在多机型上验证。

---

## 6. 卡时

| 作业 | 内容 | 卡时 |
|---|---|---|
| 130661634 | 数组 6 任务（ssm/verify/reject × 普通/压力） | 10 s |
| 累计 | | **210 s = 0.0583 DCU·h** |

编译零卡时。队列已清空。

---

## 7. 下一轮（MTP 前置）

1. `verify_k` 模板化 K∈{1,4,8}，累加器落寄存器，目标 4–6× amortisation。
   达不到 3× 就判定 MTP 在 gfx906 上无正收益，转 gfx936 重测。
2. GDN decode v2 结构下的 SSM 多槽重测（第 1 节的 22% 是 v1 结构数据）。
3. verify 的 epilogue 吸收 rejection，砍掉一次 launch。
4. 注册表接入 vLLM 启动路径 + `note_call` 埋点。
5. gfx936 目标编译（`--offload-arch=gfx936`）覆盖本轮新增 kernel。
