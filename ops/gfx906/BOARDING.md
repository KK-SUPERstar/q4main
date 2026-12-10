# gfx936 上机执行清单

本文件是 gfx906 研发阶段的收口，也是 gfx936 真机第一轮的唯一入口。
所有数字都来自 gfx906 实测；**gfx936 上这些阈值必须重测，不得沿用**。

---

## 0. 当前状态一句话

- 已产出收益且通过数值验证：GEMV 9.07×、MoE grouped 2.06–3.80×、GDN decode 1.80×（v3）、
  Router 11.9×、QSA indexer 1.74×、PLE 1.46×、MTP verify 3.19×。
- 已能通过 dlopen 真实调用：GEMV / GDN / MoE 三个 `.so`。
- gfx936 上自动放行数为 **0**：bench 数据来自 gfx906，没有该架构的验收记录。
- 未知/未做：gfx936 上任何一项的实际性能、完整模型端到端、MTP 真实接受率。

---

## 1. 机器检查（先做，不做就等于白测）

```
rocminfo | grep -E "Name|gfx|Uuid"          # 确认 gfx936 与卡数
rocm-smi --showhw --showmeminfo vram        # 每卡显存，别再用估算值
hipcc --version                             # DTK/dcc 版本
ls /opt/dtk*/lib/libhipblas*                # 确认 hipblas 存在（gfx906 上 GemmEx 返回 INVALID_VALUE）
```

**必须重新确认的物理量**：每卡显存、waveSize、CU 数、HBM 实测带宽、launch 延迟。
gfx906 上这四个数分别是 15.98 GiB / 64 / 64 / 645 GB/s / 3.04 µs，gfx936 不能假设相同。

---

## 2. 编译

```
cd <repo>
source <dtk>/env.sh
for f in $(find ops/gfx/*.hip ops/lib/*.hip -name "*.hip"); do
  hipcc --offload-arch=gfx936 -O3 -std=c++17 -c -o /tmp/x.o "$f" -Iops/gemv || echo "FAIL $f"
done
hipcc --offload-arch=gfx936 -O3 -std=c++17 -shared -fPIC -Iops/gemv -o lib/libq4gemv.so ops/lib/q4gemv_api.hip
hipcc --offload-arch=gfx936 -O3 -std=c++17 -shared -fPIC -Iops/gdn  -o lib/libq4gdn.so  ops/lib/q4gdn_api.hip
hipcc --offload-arch=gfx936 -O3 -std=c++17 -shared -fPIC -Iops/moe  -o lib/libq4moe.so  ops/lib/q4moe_api.hip
```

gfx906 上 18 个 `.hip` 全部通过 `--offload-arch=gfx936`，本轮新增的 3 个 `.so` 同样双架构编译。
编译在 CPU 节点做，零卡时。

---

## 3. 必须在 gfx936 重测的阈值（照抄会错）

| 项目 | gfx906 结论 | 为什么不能沿用 |
|---|---|---|
| GEMV dispatch | K≤512→rows8；K<1024 或 N≤512→rows4；N≤1024 且 K≤2048→rows4；其余 row | 阈值由 CTA 数与带宽比决定，CU/wave 不同则交点移动 |
| MoE rows | M=1 用 ROWS=1，M≥2 用 ROWS=4 | 同上 |
| GDN CTA 切分 | split=4（grid 128）比 split=1 快 1.80× | 由 CU 数决定，卡不同最优 split 不同 |
| MTP verify | K=1 用 per-token，K≥2 用 regx Q4 | 由寄存器上限与 occupancy 决定 |
| QSA indexer | B<2048 用 v1，B≥2048 用 v2 | 与 L2 容量相关 |

**方法**：每项至少扫 3 个点，取中位数，报告 numRegs/scratch/occupancy，再定阈值。
`hipFuncGetAttributes` 的 scratch 必须为 0，否则先修寄存器压力再谈性能。

---

## 4. 验收矩阵（填完这张表，功能才会自动放行）

每个功能要在 `opt_registry.py` 里补 `acceptance["gfx936"] = {"correct":..., "stable":..., "perf_ok":...}`。
三项全 True 才会在 gfx936 上自动启用，否则保持关闭并写明原因。

| fid | 正确性判据 | 性能判据 | 稳定性判据 |
|---|---|---|---|
| b01.gemv_dispatch | maxAbsErr ≤ 1e-5 对 fp32 参考 | ≥ 3× 同进程 hipBLAS gemmEx | 连续 1000 次无错，显存不涨 |
| b04.moe_grouped | 与逐专家 launch 逐元素一致 | ≥ 1.5× | 同上 |
| b05.gdn_decode_v3 | maxAbsErr ≤ 1e-6 | ≥ 1.3× v2 | 同上 |
| b05.gdn_conv1d_v1 | maxAbsErr ≤ 1e-3 | ≥ v1 | 同上 |
| b03.router_v2 | **near-equal logits 下 top-8 全对** | 不慢于 half2 路径 | 同上 |
| b06.qsa_indexer_v2 | top-k 索引完全一致 | ≥ 1.5× | 同上 |
| c02.ngram_wave_row | 行内容逐字节一致 | 查表 ≤ 5 µs | 同上 |
| c02.ple_gate_conv_fused | maxAbsErr ≤ 1e-3 | ≥ 1.3× | 同上 |
| c04.mtp_verify_gemv | **argmax 全对，且近似相等 logits 也要对** | K=4 ≥ 3×，K=8 ≥ 3× | 同上 |
| c04.mtp_fc_fused | maxAbsErr ≤ 1e-3 | ≥ 1.2× | 同上 |

**MTP 额外放行条件**（不能只看 verify 倍数，见第 6 节）：
真实接受率 ≥ 37.5% 且端到端吞吐提升 > 0，否则保持关闭。

---

## 5. 接线与调用计数

```
python ops/common/install_opt_hook.py --install --site-packages <venv>/lib/pythonX/site-packages
Q4_OPT_ARCH=gfx936 python -c "import vllm; import q4_opt; print(q4_opt.status_json())"
```

判定"真的在用"的唯一口径：`assert_effective()` 为空。它只认 `enabled 且 calls > 0`。
gfx906 上三个 `.so` 已打通该路径（冒烟见 `results/a16_gemv_so.jsonl`），其余模块仍是
`enabled but never called`，**不得当作已接入**。

每次调用计数只在该次 launch 返回 0 后 +1，失败或拒绝的调用不计入。

---

## 6. MTP 成本模型（放行判据）

串行单 token lm_head 成本 C1，verify 一轮 C(K)：

| K | C(K) gfx906 | 串行等价 | 需要接受数 | 接受率门槛 |
|---|---|---|---|---|
| 2 | 1.555 ms | 2.758 | ≥2 | 100%（不实用） |
| 4 | 1.689 ms | 5.516 | ≥2 | 50% |
| 8 | 3.534 ms | 11.032 | ≥3 | **37.5%** |

gfx936 上重算这张表，再用真实接受率代入。**接受率低于门槛就关掉 MTP**，
不要因为 verify 快了几倍就默认开启。

---

## 7. 回退

| 手段 | 作用 | 是否会被后续验收覆盖 |
|---|---|---|
| `Q4_OPT_DISABLE=1` | 整个开关层不生效 | 否 |
| `Q4_OPT_FORCE_OFF=b01.gemv_dispatch,...` | 单独关掉 | **否，永远优先** |
| `install_opt_hook.py --revert` | 从 vLLM 剥掉 hook | — |
| 把 `acceptance["gfx936"]` 清空 | 回落到 gfx906 数据不外溢 | 是 |

`.so` 全部为旁路加载，不在 vLLM 扩展里；删除 `lib/` 即完全回到原状。

---

## 8. 验收时必须看的四个数

1. `assert_effective()` 是否为空（是否真被调用）
2. 每个 kernel 的 numRegs / scratch / occupancy（是否在目标卡上仍合理）
3. 冷态、L2 热态、模拟完整模型访存压力三种条件下的差异（防缓存假象）
4. 端到端 tokens/s，而不是单算子 GB/s

单算子快不等于生产快。前几轮已经出现过两次：MoE 全融合慢 62%、Graph capture 只有 1.027×。

---

## 9. 已知硬限制（不要重复尝试）

- `hipblasGemmEx`（fp16 in / fp32 out / fp32 compute）在 gfx906 返回 `INVALID_VALUE`，
  `hipblasHgemm` 同样返回 3。官方 GEMM 基线在 gfx906 上不可用，测不了就记 UNMEASURABLE，
  不要拿失效调用的旧缓冲当数据。gfx936 上先单独验证这两个 status。
- 38.15 GiB n-gram 表装不进 15.98 GiB 显存；全表传输 3.16 s（不是之前误写的 50 分钟），
  但装不下这件事没变，仍要分片或按需。
- 多槽 GDN 状态：9 槽 × 2 MiB × 30 层 = 540 MiB 常驻，K≥4 时因超出 L2 慢 15–24%。
- wave16（wave 内 4 行）在 K=8 时 scratch 1172 B、regs 256，比 regx 慢 6.9×，已放弃。
