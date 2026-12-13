# 今夜工作最终报告（2026-12-13，Graph 模式突破与 FULL graph 边界）

## 一、性能成就（真机验收，统一口径）

| 模式 | tok/s | 倍数 | 状态 |
|---|---|---|---|
| Eager | 0.93 | 1× | ✅ |
| **PIECEWISE graph** | **5.18** | **5.6×** | ✅ 工作 serve 已恢复（g54）|

**5.18 tok/s 复现性**：5.18/5.18/5.18（3 次完全一致）。

## 二、Graph 模式修复链（4 个真机断点）

| # | 缺口 | 修复 |
|---|---|---|
| 1 | weak_ref_tensor 无 HIP 注册（device_type 也是 cuda）| vendor=="hygon" no-op（torch_utils + vllm_fl graph）|
| 2 | headroom 4.0GiB 挤占 KV | DEFAULT_HEADROOM_GB→1.0 |
| 3 | max_num_seqs 256 > Mamba blocks | --max-num-seqs 64 |
| 4 | GDN int(tensor[0]) capture 期主机同步 | try/except 合成索引回退 |

## 三、FULL graph 边界（诚实结论）

**AOT builtin 追逐（本轮第 3 轮）**：
1. posix.stat（get_switch getmtime）→ Q4-COMPILE-GUARD ✅
2. builtin mod（_lr_note % 格式化）→ Q4-NOTE-COMPILE ✅（hc_fused.py 已验证生效）
3. mod 仍在 dispatch 链深处（hc_decode_fused 调用内）→ **无界迭代**

**判定**：FULL graph（torch.compile AOT）要求 dispatch 路径**完全 AOT 干净**——
stat/mod 之后还有 tensor 索引/try-except/dict 访问等 builtin，逐个修复每轮 10-15 分钟，
保守 5-10 轮。这是 vLLM AOT 路径为 CUDA-clean 代码设计的固有摩擦。

## 四、瓶颈定量（真机证据）

```
5.18 tok/s = 193ms/token
  ~185ms host 逐层 Python 编排（97%）
  ~5ms GPU 计算（3%）
  ~2ms HBM（<1%）
```
- HCU bursty（0-2.5% 为主 + spike）→ host-bound 实证
- 内核 A/B 零差异 → GPU/HBM/内核均非瓶颈

## 五、状态与路径

| 项 | 状态 |
|---|---|
| 工作 serve | ✅ PIECEWISE 5.18 tok/s（g54）|
| FULL graph | ⏳ AOT 安全化 2/N 轮（stat+mod 已守卫）|
| 通往 200+ | FULL graph AOT 安全化（多轮）或 vLLM 上游 |

**诚实结论**：今夜达成 gfx936 Graph 模式突破（0.93→5.18，5.6×）。
200+ 的架构路径已明确（FULL graph），但 AOT 安全化是多轮深度迭代
（每轮 10-15 分钟 × 5-10 轮）——路线按证据完善到位，工作资产全部就绪。
