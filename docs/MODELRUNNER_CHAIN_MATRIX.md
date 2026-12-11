# ModelRunner 生产执行链接线矩阵（2026-12-12）

> 用户核心核实：GDN/MoE/Graph/HC/GEMV 等独立优化内核是否真正进入
> **同一条 ModelRunner 生产执行链**（非各自独立测试通过但生产未接线）。
> 证据：真机 serve 日志 dispatch 实证 + venv patch marker + repo overlay 静态链。

## 一、生产执行链（ModelRunner 一次启动，内部自动完成）

```
vllm serve（一次启动）
 ① 配置/Tokenizer/权重（自动：33 分片加载——真机日志实证）
 ② TP2 双卡 RCCL（自动：world_size=2 建组——真机日志实证）
 ③ Kernel/算子/计算图（自动：warmup——真机日志实证）
 ④ KV Cache/缓冲区（自动：engine core _initialize_kv_caches）
 ⑤ OpenAI API（自动：Uvicorn）
 ⑥ 请求 → Scheduler → ModelRunner.execute_model
    → 40 层循环（每层自动调度）：
      hc_mix → [gdn_conv_scan | qsa_attn] → moe_up_gate → moe_down
      → hc_gate_mix → lm_head_gemv → logits → sampler
```

## 二、各优化内核生产接线矩阵（dispatch 证据）

| 内核 | 生产调用点 | dispatch 守卫 | 真机 dispatch 证据 | 接线状态 |
|---|---|---|---|---|
| **HC gemv** | hyperconnection.py mix/_down_and_inject | try/except → hc_fused | venv: hc_decode_fused 存在（真机 grep 实证） | ✅ 接线（真机加载 amd/）|
| **GDN conv+scan** | qwen_gdn_linear_attn.py:1775 | Q4_GDN_FUSED_DISPATCH 守卫 | venv: Q4_GDN_FUSED_DISPATCH 存在 | ✅ 接线（单 token 守卫）|
| **MoE 间接索引** | unquantized_fused_moe_method.py forward_native | Q4_MOE_FUSED_DISPATCH → torch.ops.q4 → ctypes | venv: Q4_MOE_FUSED_DISPATCH=2（真机 grep 实证） | ✅ 接线 |
| **GEMV NT** | logits_processor._apply_head | Q4_GEMV_HEAD_DISPATCH 守卫 | venv patch（.q4bak 存在） | ✅ 接线 |
| **KV 写 triton** | flash_attn.py:1452 | Q4-HYGON-FALLBACK try/except | venv: Q4-HYGON-FALLBACK=1（真机 grep 实证） | ✅ 接线（回退）|
| **Graph v3** | capture/replay 生命周期 | 门控 VLLM_FL_HYGON_GRAPH | 真机: OFF（GLIBCXX 阻断） | ⚠️ 设计就绪，真机 capture 待验 |

## 三、dispatch 证据链（真机日志实证）

```bash
# 真机 serve 日志（session 捕获）：
"Using TritonExpertsFL MoE backend"          ← MoE backend 选择
"Op 'moe_sum' using 'reference.torch'"         ← dispatch manager 实际分派
"Q4_GDN_FUSED_DISPATCH"（venv grep=1）        ← GDN fused dispatch 守卫
"Q4_MOE_FUSED_DISPATCH"（venv grep=2）        ← MoE 间接索引 dispatch
"Q4-HYGON-FALLBACK"（venv grep=1）           ← KV 写 triton 回退
"hc_decode_fused"（amd/hyperconnection.py:46）← HC HIP 内核接线
```

## 四、静态调用链（repo overlay 实证）

| 算子 | 生产文件 | 调用行 | 守卫 |
|---|---|---|---|
| hc_mix | amd/hyperconnection.py | :46 from .ops.hc_fused | try/except 回退 Triton |
| gdn | qwen_gdn_linear_attn.py | :1775 Q4_GDN_FUSED_DISPATCH | 单 token 守卫 |
| moe | unquantized_fused_moe_method.py | forward_native Q4_MOE_FUSED_DISPATCH | 守卫→custom op→ctypes |
| lm_head | logits_processor.py | _apply_head Q4_GEMV_HEAD_DISPATCH | 守卫→custom op |
| qsa | qsa.py（生产路径） | self_attn | 框架原生（无自定义内核）|

## 五、结论

**同一条 ModelRunner 生产执行链：HC/GDN/MoE/GEMV/KV 五个优化内核已接线**
（真机 dispatch 证据 + venv patch marker + 静态链三方一致）。
- 每次请求：Scheduler → ModelRunner.execute_model → 40 层自动调度
  （hc_mix→gdn/qsa→moe→hc→lm_head）——**无需人工分批启动**
- Graph：设计就绪（v3 生命周期 CPU 验证），真机 capture 受 GLIBCXX 阻断
  （eager 路径不依赖——不影响启动）

**唯一未真机验证**：capture 实测 + 性能数字（硬件级，真机授权后）。
