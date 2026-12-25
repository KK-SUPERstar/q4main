# Q4 历史性能回归审计 · 阶段报告（2026-12-25）

## 0. 当前状态

- 已暂停 GDN/QSA/MoE 新算子开发，执行 A 线历史高性能路径复现与数值根因隔离；B 线 Monokernel 跨段融合本轮未新增代码。
- 生产原目录 `/public/home/libaibai2/q4-release-dist/q4-release` 保持不动，未覆盖其 site-packages / overlay / 动态库。
- 独立干净基线包 `/public/home/libaibai2/q4ablation/base1220` 当前在 **8117** 提供服务（`health=200`），基于 `q4-release-20261220.tar.xz` 提取的原始 app + 原始 site `vllm/`，`Q4_MONO_MODE` 等实验开关全部 unset。
- 该干净基线在 256-token 校验中 `reference_exact=true`、`repeat_exact=true`，四行 `tps` 为 107.144 / 100.049 / 95.229 / 114.943，中位数 **100.049 tok/s**。
- 注意：`--verify tag 128` 在 4 行均报 `first_difference_1based=[129,129,129,129]`，是校验窗口边界（输出长度超过比较参考）造成的固定现象，不能用于判定算子正确性；本报告全部结论均以 256-token 校验为准。

## 1. 历史性能口径复核（沿用已审计事实）

| 版本/记录 | 数值校验 | 单路吞吐 | 性质 |
|---|---|---|---|
| `moeb_tp2_v1.out` 行 4 | `reference_exact=false`，首差 token 40 | 154.368 tok/s | 单行探索峰值，不可作基线 |
| `next_v9.out` | `reference_exact=false`，首差 token 91 | 中位数 135.442 tok/s，单行最高 147.05 | 待修复的高性能实验参考 |
| `final1.json` | `reference_exact=true` | 中位数 111.472 tok/s，TPOT 8.971 ms | 目前唯一数值合法的历史最高中位数 |
| 当前生产树污染版本 | `reference_exact=false`，`first_diff=[44,22,3,44]` | 106.877 tok/s | 禁止作为验收基线 |
| 干净基线 `base1220`（本轮） | `reference_exact=true`，`repeat_exact=true` | 100.049 tok/s | 校准用干净基线 |

结论：140～160 tok/s 记录均来自数值未通过或单行峰值；当前合法基线仍以 **111.472 tok/s**（待同环境多轮复测冻结）为上限，**135.442** 仅作为 A 线待修复参考。

## 2. 本轮新增真机实验

### 2.1 干净基线 vs 生产污染树

- 干净包 `base1220`：256-token 校验 `reference_exact=true`、`repeat_exact=true`，`tps_median=100.049`，`tpot_mean_median=9.995 ms`。
- 这证明当前生产树 `reference_exact=false [44,22,3,44]` 不是模型/硬件/随机性导致，而是生产目录中后续实验改动造成。

### 2.2 隔离复现历史 `next_v9` 数值语义

在独立包 `/public/home/libaibai2/q4ablation/exp_v9` 中重建：
- `baseline 20261220` app + site `vllm/`；
- 叠加 `q4prep/next_patch/{moe_modular.py, low_latency_gemm.py, q4_gdn_fast.py}` 与历史库：
  - `libq4moeb.so` SHA256 `7fe39673…1fc12`
  - `libq4gv5.so` SHA256 `e39e21c6…5eeb`
  - `libq4fusedb.so` SHA256 `72dbd3da…2a4e`
- 叠加 `cluster_shim` 的 `q4_fused_b.py` / `q4_ar_inplace.py` / `sitecustomize.py` 与历史 `Q4_HC_DOWN=1 Q4_FUSED_B=1 Q4_MOE_B=1 Q4_GEMV_V5=1 Q4_HC_HIP_CANDIDATE=0`。
- 复测 256-token：`reference_exact=false`，**`first_difference_1based=[91,6,5,91]`**，与历史 `next_v9` 首差 token 91 精确一致；`repeat_exact=true`；`tps_median=114.240`（单行最高 125.645），未复现历史 135.442（可能受机器负载/时钟状态或未纳入的生产环境差异影响，待同口径进一步复测）。

### 2.3 四个开关的独立消融（均在 exp_v9，256-token）

| 变体 | reference_exact | first_difference | tps_median | tpot_ms | tok/event | MTP 接受率近似* |
|---|---|---|---|---|---|---|
| 四开关全开 | false | [91,6,5,91] | 114.240 | 8.754 | 2.259 | 62.9% |
| 仅 Q4_HC_DOWN=0 | false | [91,6,5,91] | 114.759 | 8.714 | 2.279 | 64.0% |
| 仅 Q4_FUSED_B=0 | false | [160,10,5,160] | 120.444 | 8.303 | 2.389 | 69.5% |
| 仅 Q4_MOE_B=0 | false | [57,78,3,57] | 105.166 | 9.509 | 2.260 | 63.0% |
| 仅 Q4_GEMV_V5=0 | false | [91,6,5,91] | 111.539 | 8.965 | 2.288 | 64.4% |

\* MTP 接受率近似按 `(tokens_per_event-1)/2` 估算（K=2）；不同变体准确直方图为：
- 全开：事件 108 个，1/2/3 token 事件数 = 21/26/61（行0），41/28/53（行1）等。
- `Q4_FUSED_B=0`：行0 事件 1/2/3 token = 13/30/61，行1=22/21/64；接受结构明显变化，说明 **FUSED_B 的数值改变会影响 MTP 接受率**，其 120.444 tok/s 不能直接视为“更快”，属于需要排除的潜在虚假性能收益。

### 2.4 初步归因结论

1. `Q4_FUSED_B=0` 与 `Q4_MOE_B=0` 都会改变首个分叉位置（91 → 160 / 57,78,3），说明这两个路径在当前重建环境中确实改变了数值结果，且 FUSED_B 还会改变 MTP 接受率。
2. `Q4_HC_DOWN=0` 与 `Q4_GEMV_V5=0` 在四开关全开的其余背景下首差仍为 91，不能单独归因，仍需单开关开启的独立实验确认。
3. 生产 overlay `hc_fused.py`（0ad3c7f5…，含 strided 直传路径）在本轮 `exp_v9` 中替换回基线 204c1f2c… 后首差仍为 [91,6,5,91]，**不能把当前漂移简单归因于 hc_fused strided 路径**；先前 n=128 下的 [129,129,129,129] 已确认是校验窗口边界假阳性。
4. 当前生产树 `first_diff=[44,22,3,44]` 的污染源尚未逐文件锁定，候选位于生产 site/overlay 相对 20261220 基线的差异文件（model.py、hyperconnection.py、low_latency_gemm.py、ops/moe_modular.py、ops/qsa.py、cluster_shim 等），需继续在隔离包逐文件差分。

## 3. 三态门禁报告

| 项目 | 结果 | 证据 |
|---|---|---|
| 干净基线 256-token reference_exact | PASS | `audit_base1220.json` |
| 干净基线 256-token repeat_exact | PASS | `audit_base1220.json` |
| 生产污染树 reference_exact | FAIL | 历史 `audit_cur_1225.json`、`audit_gdn_empty0.json` |
| exp_v9 复现历史首差 token 91 | PASS | `exp_v9_all4.json` |
| exp_v9 数值正确性 | FAIL | `exp_v9_all4.json` |
| exp_v9 复现历史 135.442 tok/s | NOT TESTED / 未复现 | 实测 114.240 tok/s |
| HC_DOWN 单开关独立正确性 | NOT TESTED | 仅完成其余三开关开启时关它；首差不变 |
| GEMV_V5 单开关独立正确性 | NOT TESTED | 仅完成其余三开关开启时关它；首差不变 |
| FUSED_B 影响首差与接受率 | PASS（现象确认） | `off_fused_b.json` 首差 160，tok/event 2.389 |
| MOE_B 影响首差 | PASS（现象确认） | `off_moe_b.json` 首差 [57,78,3,57] |
| 生产 overlay SHA 门禁 | FAIL（已知缺口） | `stage_single100.py` copy overlay 不校验目标 SHA |
| 稳定服务 8117 健康检查 | PASS | `base1220` 端口 8117 `health=200` |

## 4. 固定证据与 SHA256

本地归档：`/home/user/q4mono/audit_135/evidence_1225.tgz`，解压目录 `audit_135/evidence_1225/`；含全部 benchmark JSON、消融日志、消融脚本和 `manifest_sha256.txt`。

关键 SHA256：
- `q4-release-20261220.tar.xz`: `196d3c8af980f4effe17f3d5769117729294e8bc0c456e9d87ed96ffca5ef80d`
- `libq4moeb.so`: `7fe396738a28ae94cbe8cab0038d243dac2450084e9cccfee4b693c45cd1fc12`
- `libq4gv5.so`: `e39e21c6aa109c6aefe79be7377e94eeba5b5c308341b26b96253404e0e65eeb`
- `libq4fusedb.so`: `72dbd3da3689f87bd28a760fcf7421089845d4359ec2b1ebfbfed315a1be2a4e`
- 生产 overlay `hc_fused.py`: `0ad3c7f56efe5453e7a674c278783e4a86a252ab3f909f3b588c10754cba071e`
- 基线 overlay `hc_fused.py`: `204c1f2c144bb9993e82371306f3f55528c3aa1577ea73f02671b8e141a00258`
- exp_v9 site `low_latency_gemm.py`: `c22a33533dc8525b56810882a3bed867c6eb1d58c4859bb9266be5fa3038e40e`
- exp_v9 site `ops/moe_modular.py`: `41bf73412221e311190d4afffee1143157eb19b1a653920b3bdf4a2cbfcd4c5b`
- `stage_single100.py`（生产）: `79ae9032470065f75d0dad75799f705b03f7dd3d2e70da6e630dbb255a0eed42`

## 5. 下一步（不改变生产，不重写非瓶颈算子）

1. 保持 8117 干净基线在线；旧生产目录冻结为只读取证，不再用其启动服务。
2. 在 exp_v9 做“全关 → 单开关逐个打开”的 5 点实验，确认每个开关独立数值责任；优先修 FUSED_B 和 MOE_B 的数值语义，同时监控 MTP 接受率，防止错误计算带来的虚假吞吐。
3. 用 layer/tensor/元素级 hook 定位 `first_diff=40/91` 的首个异常算子、层与元素（next_patch/自研库），再做随机差分与边界测试。
4. 补齐 `stage_single100.py` 对 production_overlay 目标文件的 SHA 校验，并把 `next_patch` 与实验参数归档到绑定 commit+SHA 的独立分支。
5. 数值正确的 135 tok/s 路线冻结后，再进入 B 线 MoE/GEMV 跨段融合与 per-token 关键路径账本（纯 Decode、FULL CUDA Graph、M=3）优化。