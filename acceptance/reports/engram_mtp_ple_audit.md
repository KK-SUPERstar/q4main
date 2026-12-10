# B12 Engram / B13 MTP / PLE — BoltOPs 未覆盖的 Qwen4 特有算子验收审计

- 仓库：`/public/home/ac9nhstknb/q4main`（main）
- 基线 HEAD：见作业日志 `git rev-parse --short HEAD`（sbatch 记录）
- 架构目标：gfx936:sramecc+:xnack-，DTK 26.04，编译 `-O3 -std=c++17 -fPIC -shared`
- 范围边界：不重写 GEMM/GEMV/MoE/GDN/QSA/FA/MLA（BoltOPs 已覆盖，直接 vendor 集成）；本专项只做 Engram / MTP / PLE 三个 Qwen4 特有部分。
- 精度红线：未启用 fast-math；新算子输入 `__hip_bfloat16`、fp32 累加；BF16 未被悄悄降成 FP16。

## 1. 模型事实锚点（`model_qwen4_exp/config.json:18-117`）

| 项 | 值 |
| --- | --- |
| 层数 / hidden | 40 / 2048 |
| 词表 vocab | 248320 |
| 专家 / top-k | 256 / 8 |
| KV head / head_dim | 2 / 256 |
| ngram_size / heads_per_ngram | 3 / 8 |
| ngram_heads | (3-1)*8 = 16 |
| ngram_head_dim | ple_embed_dim 2048 / 16 = 128 |
| ngram_vocab_base / split_parts / pad | 10,000,000 / 128 / 512 |
| TP/ETP 单分片行数 | padded 160,003,584 / 128 = **1,250,028** |
| PLE 通道 | hc_count 4 * hidden 2048 = **8192** |
| PLE 卷积 | kernel 4，dilation ngram_size 3，state_len (4-1)*3 = 9 |
| EOS | 248044 |

## 2. 六件套完成总表

状态档位：**已实现**（代码落库）/ **CPU 已验证**（pytest 真算通过）/ **编译已验证**（离线编到 gfx936 出产物并审计）/ **待真机验证**（需 DCU 实跑）/ **待 16GB 卡验证**（受显存容量限制）。

| 算子 | ① CPU Reference（双实现） | ② 真实形状测试 | ③ 边界测试 | ④ 精度测试 | ⑤ 编译产物审计 | ⑥ 待真机 benchmark | 当前档位 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Engram 哈希索引 + gather | ✅ naive 标量 + vec 两条独立推导 (`reference_b12.ngram_ids_naive/vec`, `gather_naive/vec`) | ✅ 16 头 × 128 维、真实素数桶/偏移、TP2 分片 mask；表体按 CPU 可承载规模缩减，索引维度为真实值 | ✅ 空输入、单 token、非对齐长度、哈希冲突同桶、EOS 跨界、分片外映射零行 | ✅ BF16 回环 max_abs 7.81e-3 / max_rel 2.06e-3（`measure_cpu_b12.json`） | ✅ 2 kernel，见 §5 | ✅ `bench_shapes.json` decode/prefill 形状 + 判据 | CPU 已验证 + 编译已验证；**待真机验证** gather 访存合并与表体带宽 |
| MTP 贪心验证 + 接受率 | ✅ naive + vec；`acceptance_stats` 接受率口径；legacy `mtp_accept_prefix` 交叉核对 | ✅ vocab 248320、batch B=1/4/8/32、spec_len 1..7、ragged 每请求长度 | ✅ beam=1 与 >1、全接受/全拒绝/部分接受、padding draft、非贪心跳过、空 batch | ✅ 整数控制流，naive 与 vec 逐元素完全一致（`verify_exact_match=true`） | ✅ 1 kernel，见 §5 | ✅ 接受率/全接受比例实测清单 | CPU 已验证 + 编译已验证；**待真机验证** 批量扩展与流调度 |
| PLE 门控分组归一 + 空洞深度短卷积 | ✅ gate naive/vec、conv naive/vec；prefill/decoder 状态延续一致 | ✅ 真实 C=8192、head=2048、HC=4、K=4、dilation=3、state_len=9 | ✅ 单 token、非对齐通道、kernel=1 退化、长序列、流式续跑 == 单次 prefill | ✅ BF16 路径 gate gated rel 2.25e-3 / normed 1.90e-3、conv rel 4.63e-3，均在 `8·BF16_EPS·√K` 界内 | ✅ 2 kernel，见 §5 | ✅ decode/prefill 形状 + 状态延续判据 | CPU 已验证 + 编译已验证；**待真机验证** 门控归约与卷积时序 |

> 通用 GEMM（kv_proj/value_proj/fc_embedding/fc_hidden）不在本表：归 BoltOPs/通用线性算子，本专项未重写。

## 3. Engram（B12）

### 3.1 语义取证
- 哈希布局（splitmix64、素数桶、奇数乘子、累计偏移、512 对齐）：`common/ngram_embedding.py`（nvidia/amd 同构），乘子/素数构造 `ngram_embedding_nv.py:44-139`。
- 哈希正文（当前 token × mult0，按 order 吸收 shift 项，XOR，逐头 mod，加偏移；EOS 跨界后旧位置读 EOS）：`common/ops/ple.py:25-98`（`_ple_ngram_ids_kernel`），封装 `ple_ngram_ids:153`。
-  gather：分片外 id 映射零行（`ple.py` gather mask 语义）。

### 3.2 CPU 参考与测试
- `reference_b12.ngram_ids_naive`：逐 token、逐头 Python 标量循环，int64 回绕按 torch 语义模拟。
- `reference_b12.ngram_ids_vec`：numpy 向量化，同一套数学，另一条代码路径。
- 两实现在真实维度输入上逐 id 相等；桶范围、EOS 跨界、冲突同桶、TP2 分片 mask、空/单/非对齐边界均有断言（`test_engram.py`，13 例）。

### 3.3 cpu_offload 与 UVA 冲突——正面处理方案

**故障来源（取证）**：
- `common/ngram_embedding.py:430-431`：`if not is_uva_available(): raise RuntimeError("Engram CPU offload requires UVA support")`。
- `common/ngram_embedding.py:444`：`self._uva_weight = get_accelerator_view_from_cpu_tensor(self.weight)`，把 pinned 主机表包装成加速器视图，Triton kernel 直接从 GPU 侧解引用该主机指针。
- `tools/hygon_ngram.py:4-5`：Hygon 报告 UVA 不可用（HCU 无 `get_cuda_view_from_cpu_tensor`），该 kernel 无法运行。这就是历史故障“Engram CPU Offload 与 UVA 冲突”的来源。

**本实现的规避方案（不绕过，正面约束指针来源）**：
1. **设备 kernel 只解引用设备驻留指针**。`engram_gather_kernel` 的 `table` 入参必须是 device buffer；源码注释明确禁止把 pinned 主机指针以 UVA 形式传入。
2. **主机 gather + 异步 H2D 预取**（沿用 `tools/hygon_ngram.py:33,47` 已验证的原型）：表留 pinned 主机时，主机按 hash 行 `index_select` 取出所需行，经侧路流 `non_blocking` 拷到设备预取缓冲，事件定序后主流再读该缓冲。kernel 全程不触碰主机地址。
3. **显存允许时走设备驻留表**（`Qwen4ExpPLEDeviceEmbedding` 路径），跳过主机 gather；TP2 后表约 0.90 GiB/卡，属于“待 16GB 卡验证”项。
4. 冲突本身：哈希为开放桶，不同后缀可能落同桶（软冲突，多行共享一行），gather 按同桶返回同一行——`test_hash_collision_returns_the_same_row` 锁定该语义；不做链式冲突消解（与参考实现一致）。

### 3.4 待真机 / 待 16GB 卡项
- gather 访存合并效率（相邻 lane 连续 bf16 字）与 DRAM 带宽相对 roofline。
- 1,250,028 行 × 128 维 BF16 分片表在 16GB 卡上的驻留可行性；主机 offload 预取流的事件定序实测。

## 4. MTP（B13）

### 4.1 语义取证
- 贪心验证：`optests/t_n5_spec_accept_diff.py:122-140`（`ref_greedy`）；bonus 仅在整段 draft 全部接受时追加（`rejection_greedy_sample_kernel:774-780`）。
- draft fc_embedding / fc_hidden / decoder layer 为通用线性与通用层，归 BoltOPs；本专项只做接受控制流。

### 4.2 接受率口径（CPU 可复现）
- **位置级接受率** `acceptance_rate = accepted_tokens / draft_positions`：逐请求取最长匹配前缀长度求和，除以 batch 内 draft 总位置数。
- **全接受比例** `fully_accepted_fraction = fully_accepted / B`：整段匹配的请求占比。
- 输出语义：每个被接受位置写目标 argmax；首个不匹配位置写恢复的目标 token；仅当零拒绝时在位置 n 写 bonus。
- 另有 legacy 口径（`reference.py:198`：首个错误位置也补一个目标 bonus），与官方 vLLM 口径不同，已在 `mtp_accept_prefix` 保留作交叉核对，不混入主口径。

### 4.3 CPU 实测值（`measure_cpu_b12.json`，固定种子）
| 口径 | 值 |
| --- | --- |
| 随机种子 batch（B=8, spec_len=5, 30 draft 位）接受位置 | 8 / 30 = **0.2667** |
| 全接受请求 | 1 / 8 = **0.125** |
| naive ↔ vec 输出 | 完全一致（整数，零误差） |
| 手算锚点 2/3 + 3/3 | 5 / 6 = **0.8333**，全接受 1/2 = **0.5** |

> 接受率随 draft/目标分布变化，上表是固定种子的复现值，不是模型接受率结论；模型侧 drafter 索引器正确性仍列待真机项。

### 4.4 待真机项
- batch 扩展（B=32）下的 block/request 映射与流调度；bonus 写入与接受计数回读；非贪心请求跳过路径在真机采样器中的对接。

## 5. 编译产物审计（离线 gfx936，`compile_audit_b12.py` → `audit_b12.json`）

管线：`.hip --clang++ -x hip --cuda-device-only -O3 -S -emit-llvm--> .ll --llc -mcpu=gfx936--> .o --readelf/objdump--> 清单`。未开设备、未载权重。

| Kernel | 指令数 | v_mmac | v_pk_fma | v_fma | v_mac | VGPR | SGPR | LDS(B) | Scratch(B) | 全局 load |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| engram_hash_idx_kernel | 409 | 0 | 0 | 0 | 2 | 43 | 54 | 0 | 0 | 5 (+wide 4) |
| engram_gather_kernel | 114 | 0 | 0 | 0 | 0 | 48 | 59 | 0 | 0 | 2 (+wide 1) |
| mtp_verify_greedy_kernel | 265 | 0 | 0 | 0 | 0 | 32 | 44 | 0 | 0 | 14 |
| ple_gate_kernel | 501 | 0 | 0 | 40 | 0 | 75 | 66 | 8192 | 0 | 6 |
| ple_conv_dw_kernel | 264 | 0 | 0 | 8 | 0 | 47 | 56 | 0 | 0 | 7 |
| **合计** | **1553** | **0** | **0** | **48** | **2** | — | — | **8192** | **0** | **34 (+wide 5)** |

- 本专项是访存型 gather / 整数控制流 / 深度可分短卷积，**不产出 MMMA/PK-FMA 矩阵指令**属预期；矩阵乘归 BoltOPs。`v_fma 48` 来自 PLE 门控归约与卷积 tap 累加（fp32）。
- 五个 kernel scratch 均为 0，无 private 段溢出；门控 kernel 静态 LDS 8192 B（2048 slot 归约缓冲，real head=2048）。
- 静态指令统计 ≠ 实测性能；时序、占用、带宽待真机 benchmark（`bench_shapes.json`）。

## 6. PLE

### 6.1 语义取证
- 门控：`common/ops/ple.py:186`（`_ple_gate_kernel`），封装 `ple_gate:304`：key/query 分组 RMSNorm（1+w 仿射），点积 /√H，`g = sigmoid(sign(d)·√max(|d|,1e-6))`，`gated = g·value`，再对 gated 做分组 RMSNorm 喂卷积。
- 空洞深度卷积：`_ple_conv_kernel:320`，tap `h = j + dilation·k`，历史读 state、当前读输入；`acc = Σ w[c,k]·tap`，SiLU；残差 eager 边界（先 residual+conv 取整，再加 outer residual）`ple.py:444-458`；状态滚动写回 `_ple_conv_writeback_kernel:493`，封装 `ple_conv:575`，`state_len=(K-1)·dilation:598`。

### 6.2 CPU 参考与精度
- `ple_gate_naive/vec`、`ple_conv_prefill_naive/vec` 两对独立实现；流式逐 token 续跑与单次 prefill 结果一致（状态 carry 不变量）。
- BF16 路径相对 fp64 精确解：gate gated max_rel **2.25e-3**、normed **1.90e-3**、conv **4.63e-3**；界 `8·BF16_EPS·√K`（BF16_EPS=3.906e-3，K=4）内。

### 6.3 待真机项
- 门控 block-per-group 的跨 warp 归约时序；卷积 state 在 decode 续跑时的滚动写回；8192 通道下的 LDS/占用。

## 7. 精度与签名约定
- 新 kernel：`__hip_bfloat16` 输入，fp32 累加。注意生产仓 `libq4*.so` 现存符号是 `__half`（FP16）签名、registry 默认关；本专项新算子**不沿用**该 FP16 签名，对接时需按 BF16 注册。
- 未使用 fast-math；未把 BF16 降成 FP16。

## 8. 落库文件
- `ops/gfx906/src/engram/engram_gather.hip`
- `ops/gfx906/src/mtp/mtp_verify.hip`
- `ops/gfx906/src/ple/ple_shortconv.hip`
- `acceptance/checks_b12/reference_b12.py`（三算子共享 CPU 参考）
- `acceptance/checks_b12/test_engram.py` / `test_mtp.py` / `test_ple.py`
- `acceptance/checks_b12/compile_audit_b12.py`、`audit_b12.json`
- `acceptance/checks_b12/measure_cpu_b12.py`、`measure_cpu_b12.json`
- `acceptance/checks_b12/bench_shapes.json`
- `acceptance/slurm/b12_engram_mtp.sbatch`

## 9. 作业台账（CPU-only 离线作业）

| 项 | 值 |
| --- | --- |
| Job ID | 1397883 |
| 分区 / 资源 | [REDACTED_CLUSTER]，`--cpus-per-task=8 --mem=24G --gres=none`，节点 [REDACTED_NODE]06 |
| HEAD | a6f4401 |
| State / ExitCode | COMPLETED / 0:0（sacct，Elapsed 00:00:06） |
| pytest | **PASS=40 FAIL=0 SKIP=0**（13 Engram + 15 MTP + 12 PLE） |
| 离线审计 | sources=3 ok=3 failed=0，kernels=5，instructions=1553，v_mmac=0，v_pk_fma=0，v_fma=48，v_mac=2 |
| rc | pytest=0 measure=0 audit=0 |

> 静态指令统计 ≠ 实测性能；本作业未开设备、未载权重、未触 [REDACTED_PORT]。

## 10. 待办（真机）
1. 三算子在 DCU 上跑 `bench_shapes.json` 清单：带宽/时序/接受率/状态延续，对照 CPU 参考判据。
2. Engram 主机 offload 预取流事件定序；16GB 卡上表体驻留可行性。
3. MTP drafter 层与索引器在 CPU 路径之外的真机正确性（模型侧专项并行）。
4. BF16 算子在 registry 的显式注册（区别于旧 `__half` 符号）。
