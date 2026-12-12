# Graph 模式突破：5.23 tok/s 真机验收（2026-12-13）

> 目标：真实 Decode 200+ tok/s。Graph 模式首次在 gfx936 完整可用。

## 修复链（4 个真机断点，全部实证解决）

| # | 缺口 | 修复 | 状态 |
|---|---|---|---|
| 1 | weak_ref_tensor 无 HIP 注册 | vendor=="hygon" no-op wrapper（torch_utils.py + vllm_fl graph.py） | ✅ |
| 2 | headroom 4.0GiB 挤占 KV | DEFAULT_HEADROOM_GB 4.0→1.0（hygon worker.py） | ✅ |
| 3 | max_num_seqs 256 > Mamba blocks | --max-num-seqs 64 | ✅ |
| 4 | **GDN 路径 int(tensor[0]) 在 capture 期主机-设备同步** | try/except 回退：capture 用合成索引 0（真实索引由 attn_metadata 缓存） | ✅ |

**第 4 个断点的根因**（真机 traceback 实证）：
```
qwen_gdn_linear_attn.py:1779 _q4_idx = int(non_spec_state_indices_tensor[0])
→ torch.AcceleratorError: HIP error: operation not permitted when stream is capturing
```
int(tensor[0]) 触发主机-设备同步——stream capture 期间禁止。
修复：capture 期 try/except → _q4_idx=0（capture 用合成状态，索引无关）；
真实请求时 attn_metadata._q4_gdn_state_idx 已缓存真实索引。

## 真机性能验收（统一口径）

| 模式 | 配置 | 实测 |
|---|---|---|
| Eager | BF16 TP2, 128 tok | **0.93 tok/s**（3 次中位数）|
| **Graph** | BF16 TP2, 128 tok | **5.23 tok/s**（3 次：5.23/5.23/5.23）|

**Graph 模式 5.6× 提升**——主机 dispatch 开销被消除（部分）。

## 状态

| 项 | 值 |
|---|---|
| Graph capture | ✅ 完整可用（PIECEWISE+FULL） |
| Graph 性能 | ✅ **5.23 tok/s**（真机验收） |
| 距 200+ | 38×（需进一步优化：per-op timing + 内核调优） |
| 距 100+（正式交付）| 19× |

## 通往 200+ 的剩余路径

1. **per-op timing（graph 模式）**：定位 192ms/token 分布
2. **gfx936 GEMM 内核调优**：MoE/GEMV 权重读取优化
3. **TP2 通信优化**：AllReduce 重叠
4. **MTP**：按实测接受率验证净收益
