# B10/B11 逐层差分与变形测试报告（CPU，随机权重）

- Job ID: `1397820`
- pytest: `17 passed in 3.57s`

> **重要声明**: 本报告使用固定 seed 的**随机权重**，比对的是两条 CPU 实现路径是否数学等价。**这不是真实权重精度验收**；真实权重精度、算子 GEMM/注意力数值正确性必须在真机（gfx936/DCU）上验证。

## 1. Tiny 模型逐层差分（naive 手循环 vs ops_cpu 向量化 reference）

- 配置: vocab=12, hidden=16, layers=2, experts=2, heads=2, head_dim=4
- 容差: atol=0.0001, rtol=0.001（fp32 计算路径；bf16 存储 epsilon 2^-8≈3.9e-3）

| 层 | 最大绝对误差 | 最大相对误差 | 容差内 |
|----|--------------|--------------|--------|
| 0 | 7.492e-08 | 1.041e-07 | PASS |
| 1 | 2.380e-07 | 2.384e-07 | PASS |
| logits | 2.583e-07 | 2.262e-07 | PASS |

**首次超差层: 无**（全部层与最终 logits 均在容差内）。

- 总判定: 全部等价 PASS
- 声明: Random-weight diff: verifies the two CPU paths are mathematically equivalent. NOT a real-weight precision acceptance; real accuracy is 待真机 on the actual card.

## 2. 正式宽度算子级差分（随机权重，CPU 小 batch）

正式维度: H=2048, E=256, I=512, Q=4096, KV=512

| 算子 | 最大绝对误差 | 最大相对误差 | 容差内 |
|------|--------------|--------------|--------|
| router [E,H] x x | 4.857e-17 | 8.620e-16 | PASS |
| expert gate_up [2I,H] x x | 5.378e-17 | 6.844e-16 | PASS |
| expert down [H,I] x x | 2.862e-17 | 8.198e-16 | PASS |
| Q proj [Q,H] x x | 4.857e-17 | 6.504e-16 | PASS |
| O proj [H,Q] x x | 7.459e-17 | 7.118e-16 | PASS |
| K proj [KV,H] x x | 4.163e-17 | 6.516e-16 | PASS |
| V proj [KV,H] x x | 4.857e-17 | 7.827e-16 | PASS |

**首次超差算子: 无**；总判定: 全部等价

- 声明: Formal-width operator equivalence on random weights. Kernel-level GEMM/attention correctness on the real card remains 待真机.

## 3. 变形测试

| 变形 | 结论 | 最大绝对误差 | 最大相对误差 | 说明 |
|------|------|--------------|--------------|------|
| TP=1 vs TP=2 | equivalent | 1.788e-07 | 1.876e-07 | row-parallel partial sums reduced (all-reduce) in numpy |
| batch 1/2/4/8 | equivalent | 3.576e-07 | 3.292e-07 | first row is causal-isolated; later rows attend within the packed sequence |
| cache prefill->decode vs full forward | equivalent | 2.235e-07 | 3.397e-07 |  |
| prefill vs decode hidden state (last token) | equivalent | 1.735e-16 | 1.700e-16 | GDN state and PLE n-gram tail travel with the cache |

**变形总判定: 全部等价**

- 声明: Random-weight CPU deformation checks. Serving-path equivalence on the real card (RCCL all-reduce, paged KV, scheduler chunking) is 待真机.

## 4. 待真机项

- 真实权重加载与参数名/形状逐一对齐（含 packed 变体与索引器）。
- 正式宽度 FusedMoE grouped GEMM、GQA 注意力、RoPE 部分旋转的数值正确性。
- TP2 RCCL all-reduce 语义、paged KV cache、调度器分块在真机上的等价性。
- 共享专家是否 replicate（replicate_shared_expert）在真实量化/打包配置下的取值。
- MTP drafter 层与索引器（QSA indexer）在真机前向中的正确性。
- BF16/FP32 混合精度下的层间误差累积与最终 logits 精度。
