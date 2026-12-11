# R00 算子兼容性矩阵（真机证据 + CPU 验证）

## kv_cache_write: BLOCKED（patch 未经验证；需真机重启验证）
- call_chain: qsa.py:597 impl.do_kv_cache_update -> flash_attn.py:1452 reshape_and_cache_flash -> torch.ops._C_cache_ops
- hygon_impl: ❌ 无（错误实证：'only available for these backends: [Meta, ...]' 不含 Hygon）
- triton_impl: ✅ vllm/v1/attention/ops/triton_reshape_and_cache_flash.py（triton_attn.py:38-40 导入，:783/:800 使用）
- flaggems_impl: ✅ flaggems/impl/attention.py:478 用 triton writer（stride-aware，packed K/V 布局）
- dispatch: flaggems companion flaggems_vllm 缺失（serve 日志：Failed to register FlagGems operators）
- status: BLOCKED→patch 已设计（try/except→triton fallback）

## flash_attn_compute: PASS-with-fallback
- call_chain: qsa.py -> FlashAttentionBackend forward
- hygon_impl: ❌ 无直接实现
- triton_impl: ⚠️ triton_attn backend 存在（TritonAttentionBackend）
- flaggems_impl: ✅ flaggems_vllm.flash_attn_varlen_func（companion 缺失）
- dispatch: flaggems_vllm 缺失 → reference.torch fallback
- status: FALLBACK（reference torch 语义正确，性能待真机）

## moe_fused_experts: PASS（CPU 已验证；真机 dispatch 待验）
- call_chain: moe_runner -> routed_experts.forward -> quant_method.
- hygon_impl: reference torch
- triton_impl: ⚠️ triton moe kernel（companion 缺失未注册）
- flaggems_impl: ⚠️ companion 缺失
- dispatch: vllm_fl dispatch → reference；**q4 自定义内核已接线**（libq4moe_bf16 间接索引，CPU 差分+Z3+Hypothesis 全过）
- status: WIRED（q4 内核）+ framework fallback

## gdn_conv_scan: PASS（CPU 已验证）
- call_chain: qwen_gdn_linear_attn.py:1775 Q4_GDN_FUSED_DISPATCH
- hygon_impl: ✅ libq4gdncs.so（q4_gdn_conv_scan.hip，gfx936）
- status: WIRED（交接已接线；CPU 数值验证在位）

## hc_gemv: PASS（CPU 已验证）
- call_chain: hyperconnection.py:46 from .ops.hc_fused import hc_decode_fused
- hygon_impl: ✅ libq4hc_gemv.so（CPU 差分过）

## lm_head_gemv: PASS（CPU 已验证）
- call_chain: logits_processor._apply_head -> gemv_fused.gemv_bf16_nt
- hygon_impl: ✅ libq4gemv_bf16_nt.so（NT 布局，CPU 差分过）

## sampling: PASS（源码审计）
- call_chain: logits -> sampler（框架原生）
- status: 框架 native；开销 << GEMV（非关键路径）

## tp2_comm: PASS（真机环境验证：双 HCU）
- call_chain: TP2 allreduce（RCCL vendor hygon）
- hygon_impl: ✅ RCCL（platform.py:989 hygon 走 RCCL）
- status: vendor 注册（真机 hy-smi 双卡可见）

## hip_graph: BLOCKED（真机项）
- call_chain: capture/replay（VLLM_FL_HYGON_GRAPH=1 门控）
- blockers: ['vllm_fl._C GLIBCXX_3.4.32（镜像 dlopen 失败）', '无 gfx936 graph 验收记录']
- status: OFF（门控关闭；platform.py:921 support_static_graph_mode）

## engram_ple: PASS（参数修复后；真机加载验证到 33 分片完成）
- call_chain: ple_layer.py n-gram 查表

## 硬件准入清单
- kv_cache_write triton fallback: patch 已设计未运行验证 → 真机 serve 重启 → prefill/decode KV 写入 → cache 逐元素差分
- flash_attn compute: reference torch fallback 性能未测 → 真机 prefill/decode 吞吐
- hip_graph capture/replay: vllm_fl._C GLIBCXX + 无验收记录 → VLLM_FL_HYGON_GRAPH=1 真机 capture
- moe q4 dispatch 真机: CPU 验证完成，真机 dispatch 未验 → 真机 decode 时 MoE 内核实际选择统计
- 带宽/吞吐/峰值显存: 全部 UNMEASURED → S1-S5 Benchmark