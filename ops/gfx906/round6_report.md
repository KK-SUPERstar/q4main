# 第六轮：MTP verify 四结构对照、GDN 多槽状态定论、registry 接入 vLLM

2026-12-09。gfx906 / DTK 26.10，编译在 login01 CPU 节点，测试跑 Job Array。

---

## 一、MTP verify：换掉结构，不是修参数

上一轮把 K 做成模板参数反而慢了 5 倍。根因不在模板，在**行并行结构本身**：
一个 CTA 算一个输出行，248320 个 CTA 每个都要读完整的 K 行 X，K=8 时是
7.9 GB 重复读。本轮改结构，四个候选同场对照，同一份权重、同一份输入、
同一份 fp64 参考。

### 1.1 结果

| 实现 | K | 时间 | 有效带宽 | maxAbsErr | top-1 |
|---|---|---|---|---|---|
| per_token（生产现状） | 1 | **1.379 ms** | 737.8 GB/s | 4.19e-03 | — |
| per_token | 2 | 4.196 ms | 484.9 | 4.19e-03 | — |
| per_token | 4 | 5.386 ms | 755.4 | 4.19e-03 | — |
| per_token | 8 | 10.941 ms | 743.7 | 4.19e-03 | — |
| regx T32 Q2 | 2 | **1.555 ms** | 1308 | 7.39e-03 | 2/2 |
| regx T32 Q4 | 4 | 1.814 ms | 2243 | 7.39e-03 | 4/4 |
| regx T64 Q4 | 4 | **1.689 ms** | 2408 | 7.39e-03 | 4/4 |
| regx T32 Q4 | 8 | **3.534 ms** | 2302 | 7.68e-03 | 8/8 |
| regx T32 Q8 | 8 | 4.904 ms | 1659 | 7.68e-03 | 8/8 |
| tile T32 | 8 | 6.459 ms | 1260 | 7.68e-03 | 8/8 |

对 per_token 的加速：**K=2 2.70×、K=4 3.19×、K=8 3.10×**。

单次完整权重通过（970 MiB @ 645 GB/s）是 1.577 ms。K=2 的 1.555 ms
已经低于这个数，说明实测 HBM 带宽高于 645（per_token K=1 拿到 737.8 GB/s）。

### 1.2 结构说明

`regx`：X 常驻 VGPR，W 流式读，每个 wave 负责一行，K 个点积全在寄存器里
累加，最后跨 64 lane 做 K 次归约。X 的重复读次数从"N"降到 1。

`tile`：X 常驻 LDS。全线慢于 regx，因为 LDS 带宽低于寄存器，且 32 KB
动态共享内存把 occupancy 压到 1 CTA/CU。

**寄存器实测（`hipFuncGetAttributes`，不是推测）**：

| 配置 | numRegs | scratch | 判定 |
|---|---|---|---|
| regx K=1 | 33 | 0 | 好 |
| regx K=2 | 73 | 0 | 好 |
| regx K=4 | 103 | **0** | 好，2 wave/CU |
| regx K=8 Q4 | 108 | **0** | 好 |
| regx K=8 Q8 | 181 | **0** | 无 spill，但 occupancy 减半 → 慢 39% |
| tile K=8 | 169 | 0 | — |

**scratch 全为 0**，说明上一轮怀疑的"累加器溢出到 local memory"在模板化后
确实消失了。Q8 变慢不是 spill，是 181 个 VGPR 让每 CU 只能挂 2 个 wave。
所以 K=8 的正解是**分两批、每批 4**，不是一步到位。

### 1.3 精度：half 累加够不够

X 与 W 都是 fp16，乘法在 `__hmul2`，每个 lane 先做 4 项 half 累加，再转
float 跨 lane 归约。误差 6.7e-03 ~ 7.7e-03（logits 量级约 500，相对 1.4e-5）。

**关键验证是 top-1 而不是 absErr**：15 个 (K, 实现) 组合的 argmax 全部命中
参考（2/2、4/4、8/8、1/1）。但 7.7e-03 的绝对误差足以在**近似相等的
top-2 logits** 上翻转，而本轮输入是随机权重。这一条与 router 的教训一致，
必须在 gfx936 上用真实权重复测，不能由随机输入外推。

### 1.4 分派规则

K=1 时 per_token（1.379 ms）远快于 regx（3.349 ms）：单 token 没有可摊销
的权重读，行并行的高并发反而占优。**K=1 保持生产结构，K≥2 用 regx。**

### 1.5 rocblas 对照无效，如实记录

`hipblasGemmEx(m=K)` 报 5.0 µs 且结果与参考一致（err 4.19e-03）。但
K=1 时 2×1×248320×2048 = 1.02 GFLOP / 5 µs = 203 TFLOP/s，gfx906 的
FP16 峰值远低于此，物理不可能。判断为调用未真正执行完或被异步吞掉，
**本轮不把它当有效对照**，后续需要单独确认（是否 k 维被折叠、是否
`HIPBLAS_GEMM_DEFAULT` 走了不走 kernel 的快路径）。不写没有证据的结论。

---

## 二、MTP 成本模型（不以"verify 3 倍"为唯一放行条件）

用户要求综合 verify、draft、接受率、每轮 token 数与额外开销。用本轮实测：

- 串行单 token lm_head 成本 C1 = **1.379 ms**
- verify 一轮成本 C(K)：K=2 → 1.555，K=4 → 1.689，K=8 → 3.534 ms
- rollback：槽索引赋值，实测 0 额外 kernel（见第三节）
- draft head：单层，量级远小于 lm_head，本轮未单测，记为未测

**盈亏平衡点**：一轮产出 nacc 个 token，只要 `nacc × C1 > C(K)` 就正收益。

| K | C(K) | 串行等价 | 需要 nacc | 对应接受率 |
|---|---|---|---|---|
| 2 | 1.555 | 2.758 | ≥ 2 | ≥ 100% |
| 4 | 1.689 | 5.516 | ≥ 2 | ≥ 50% |
| 8 | 3.534 | 11.032 | ≥ 3 | ≥ **37.5%** |

K=2 要求 100% 接受才不亏，**不实用**。K=4 要求 50%，K=8 要求 37.5%。
典型投机解码接受率在 60–80% 区间，所以 K=4 与 K=8 都有明显正收益空间，
而 K=2 收益窗口太窄。

**这取代了"verify 必须 3×"这条单一门槛**：K=4 只拿到 3.19×，但配合
50% 接受率仍成立。真实接受率与整机加速必须留 gfx936 验收，本轮不宣称。

---

## 三、GDN SSM 多槽状态：六个场景全部一致

用 decode v2 结构（一 CTA 一个 value head）重做多槽测试，槽位为环形
（每轮最多占 K 个新槽，`slot = (cur+t) % 9`），覆盖用户点名的全部情形。

| 场景 | 轮数 | 接受 token | 终止槽 | 与串行重算的 maxAbsErr |
|---|---|---|---|---|
| 全部拒绝 | 1 | 0 | 0 | **0.000e+00** |
| 部分接受 2/4 | 1 | 2 | 2 | 1.19e-07 |
| 全部接受 4/4 | 1 | 4 | 4 | 4.77e-07 |
| 部分接受 3/8 | 1 | 3 | 3 | 2.38e-07 |
| 全部接受 8/8 | 1 | 8 | 8 | 7.15e-07 |
| 连续 8 轮混合 | 8 | 22 | 4 | 2.38e-06 |

全部拒绝时状态零变化（误差恰好 0），回滚就是槽索引复用、零拷贝零 kernel。
连续 8 轮（含 0 接受与 8 接受交替）漂移 2.4e-06，是 fp32 累加的正常量级。

**槽寻址成本**：

| K | 多槽 每 token | in-place 每 token | 差 |
|---|---|---|---|
| 1 | 74.7 µs | 76.8 µs | −3%（无额外成本） |
| 2 | 59.1 | 54.2 | +9% |
| 4 | 50.5 | 43.9 | +15% |
| 8 | 49.2 | 39.6 | +24% |

K≥4 时多槽慢 15–24%，因为工作集从 2 MiB 摊到 8–18 MiB，超出 L2。
注意本测试的 kernel 是 42.8 GB/s 量级（v1 结构），v2 的 53.8 µs / 78.9 GB/s
结构下这个相对差需要重测——这一条未完成，如实列出。

**显存**：2.00 MiB/槽/层 × 9 槽 × 30 层 = **540 MiB 常驻**。
增量（相对单槽）为 8 × 2 MiB × 30 = 480 MiB。占 15.98 GiB 的 3.3%。

---

## 四、统一注册表接入 vLLM 启动路径

`ops/common/opt_registry.py` + 新增 `opt_boot.py` + `install_opt_hook.py`。

### 4.1 接入方式

`install_opt_hook.py --install` 在 site-packages 建 `q4_opt` 包，并往
`vllm/__init__.py` 末尾追加一段带标记的 try/except。已在本机 venv310 上执行：

```
appended hook to venv310/lib/python3.10/site-packages/vllm/__init__.py
installed q4_opt into .../site-packages/q4_opt
  q4_opt present : True
  hook in vllm   : True
```

`--revert` 删除包并剥掉标记块，`Q4_OPT_DISABLE=1` 运行时短路。

### 4.2 默认策略与人工强制关闭分开

| 手段 | 含义 | 能否被后续验收覆盖 |
|---|---|---|
| `default_policy` | registry 依据状态/硬件/前置条件/验收自行决定 | 可以（验收完整即自动提升） |
| `Q4_OPT_FORCE_OFF` | 运维明确说"这台别开" | **不可以**，永远优先 |
| `Q4_OPT_FORCE_ON` | 运维明确要求开 | 只对 BENCH_VERIFIED 及以上生效，REJECTED 与 EXPERIMENTAL 拒绝 |

force-ON 拒绝的两条实测输出：

```
[opt] b03.router_half2: refused Q4_OPT_FORCE_ON, status is REJECTED
[opt] c04.mtp_verify_tile: refused Q4_OPT_FORCE_ON, never measured end to end
```

### 4.3 新规则：bench 数据只对产出它的架构有效

上一版有个真实漏洞：`AUTO + BENCH_VERIFIED` 会让 gfx906 的成绩在 gfx936 上
也启用。加 `bench_arch` 字段后：

| 架构 | 启用数 | 说明 |
|---|---|---|
| gfx906 | **8 / 16** | 实测所在架构，AUTO 生效 |
| gfx936 | **0 / 16** | `bench numbers are from gfx906; gfx936 has no acceptance record` |

这正是"未经目标硬件验收不得默认启用"，现在由代码强制，不靠人记。

### 4.4 启动日志与状态接口

`on_boot()` 打印每项的启用状态、实际后端、策略来源、回退原因、状态等级：

```
[opt] capability arch=gfx906 warpSize=64 cu=0 dtype=fp16 tp=1 dtk=?
[opt] enabled 8/16
[opt] ON  b01.gemv_dispatch   BENCH_VERIFIED  backend=ops.gfx906.gemv.gemv_dispatch  policy AUTO, bench verified on this arch
[opt] off b03.router_half2    REJECTED        backend=fp32 FMA dot  measured no gain or unsafe: routing collapses on near-ties
...
```

`status_json()` 输出同一份数据的 JSON，供运行状态接口调用。

### 4.5 验收必须看"是否真被调用"

`assert_effective()` 只认 `enabled 且 calls > 0`。当前实测输出：

```
ineffective: ['b01.gemv_dispatch: enabled ... but never called', ... 共 8 条]
```

**8 项全部是 "enabled but never called"**。这是准确的现状：C++ kernel 还没
编进 vLLM 扩展、没有 python 分发层，`note_call` 无处可埋。机制正确地暴露
了这一点，而不是让开关状态冒充验收。这是本轮最重要的一条诚实结论——
**生产接线未完成，登记为 wired=false，不宣称已接入执行链**。

### 4.6 一个边界

ksai 无 GPU、无 ROCm 运行库，`import vllm` 在 `torch._C` 处就失败
（`librocm_smi64.so.2` 缺失），因此**无法在这台机器上验证 hook 在真实启动
路径中的行为**。已验证的是 `q4_opt` 包本身可独立运行并正确输出 boot log
（用 `Q4_OPT_ARCH` 模拟两个架构）。真实启动验证必须等 gfx936 上机。

---

## 五、gfx936 目标编译

`--offload-arch=gfx936` 覆盖全仓库 18 个 `.hip`（不含已废弃的 verify_tmpl）：

```
gfx936 OK=18  FAIL: (none)
```

这是编译通过，不是性能验收。所有功能在 gfx936 上的 acceptance 仍为空，
因此按 4.3 的规则全部不启用。

---

## 六、本轮卡时

| 作业 | 内容 | 卡时 |
|---|---|---|
| 130662867 | 数组 5（首版，state 越界崩溃） | ~24 s |
| 130663068 | 误提交，已取消 | ~5 s |
| 130663121 | 数组 4（数值有效，per_token 归约待修） | ~96 s |
| 130663278 | 数组 4（修正版） | ~96 s |
| 累计 | | **≈ 0.0708 + 0.0611 = 0.132 DCU·h** |

编译零卡时。有 6 个 97 MB 的 core dump 已清理（582 MB）。

---

## 七、下一轮

1. regx 分派接入 gemv_dispatch.h（K≥2 → regx，K=1 → per-token）。
2. GDN 多槽在 v2 结构（78.9 GB/s）上重测，替换 42.8 GB/s 的旧数据。
3. draft head 单测，补全成本模型的未知项。
4. `note_call` 需要 python 分发层先存在；登记为阻塞项，不假装已接。
5. QSA key-parallel、GDN CTA 扩展、N-gram host 侧按行传输，仍待做。
