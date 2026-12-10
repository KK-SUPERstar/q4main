# A08 Triton Interpreter / CPU Reference 覆盖表

> 口径声明：**解释执行（CPU interpreter）通过 ≠ GPU 算子验证通过**。
> 本表只记录 CPU 侧 interpreter 与 CPU Reference 的对照结果；真机 DCU 上的
> 算子正确性、性能与数值稳定性仍需在硬件上另行验收。

## 环境探针

- triton 导入成功：**False**
- triton 版本：`None`
- numpy 版本：`1.26.4`
- libc：`glibc 2.28`
- 导入错误：`ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so)`
- 说明：triton 无法在本环境导入；CPU interpreter 随之不可用。常见根因：bundled libtriton.so 要求更新的 glibc / libstdc++，而节点系统库较旧。

## 内核覆盖表

| # | 内核 | 分支 | 源文件:行 | 状态 | 最大相对误差 | 原因 / 备注 |
|---|------|------|-----------|------|--------------|-------------|
| 1 | `_grouped_gemma_rmsnorm_kernel` | amd | `amd/ops/hc.py:13` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); 调用 tl.extra.cuda GDC/PDL 扩展指令，CPU interpreter 无对应后端 |
| 2 | `_hc_silu_kernel` | amd | `amd/ops/hc.py:82` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); 调用 tl.extra.cuda GDC/PDL 扩展指令，CPU interpreter 无对应后端 |
| 3 | `_hc_gate_mix_kernel` | amd | `amd/ops/hc.py:126` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); 调用 tl.extra.cuda GDC/PDL 扩展指令，CPU interpreter 无对应后端 |
| 4 | `_hc_combine_kernel` | amd | `amd/ops/hc.py:189` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); 调用 tl.extra.cuda GDC/PDL 扩展指令，CPU interpreter 无对应后端 |
| 5 | `_hc_combine_norm_kernel` | amd | `amd/ops/hc.py:267` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); 调用 tl.extra.cuda GDC/PDL 扩展指令，CPU interpreter 无对应后端 |
| 6 | `_qsa_mqa_paged_kernel` | amd | `amd/ops/qsa.py:20` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); QSA 跨 kernel 分块协作（split-K/merge/store/compress/indexer/metadata），依赖 KV/状态 cache 与 slot 映射，单 kernel 解释无法复现端到端语义 |
| 7 | `_expand_qsa_indices_kernel` | amd | `amd/ops/qsa.py:117` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); QSA 跨 kernel 分块协作（split-K/merge/store/compress/indexer/metadata），依赖 KV/状态 cache 与 slot 映射，单 kernel 解释无法复现端到端语义 |
| 8 | `_qsa_sparse_paged_gqa_splitk_kernel` | amd | `amd/ops/qsa.py:188` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); QSA 跨 kernel 分块协作（split-K/merge/store/compress/indexer/metadata），依赖 KV/状态 cache 与 slot 映射，单 kernel 解释无法复现端到端语义 |
| 9 | `_qsa_merge_splitk_kernel` | amd | `amd/ops/qsa.py:357` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); QSA 跨 kernel 分块协作（split-K/merge/store/compress/indexer/metadata），依赖 KV/状态 cache 与 slot 映射，单 kernel 解释无法复现端到端语义 |
| 10 | `_store_qsa_rows_kernel` | amd | `amd/ops/qsa.py:401` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); QSA 跨 kernel 分块协作（split-K/merge/store/compress/indexer/metadata），依赖 KV/状态 cache 与 slot 映射，单 kernel 解释无法复现端到端语义 |
| 11 | `_compress_qsa_groups_kernel` | amd | `amd/ops/qsa.py:438` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); QSA 跨 kernel 分块协作（split-K/merge/store/compress/indexer/metadata），依赖 KV/状态 cache 与 slot 映射，单 kernel 解释无法复现端到端语义 |
| 12 | `_norm_rope` | amd | `amd/ops/qsa_prepare.py:50` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); 纯逐元素候选；未为本环境构造 bespoke 输入/grid |
| 13 | `_to_dst_dtype` | amd | `amd/ops/qsa_prepare.py:123` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); 纯逐元素候选；未为本环境构造 bespoke 输入/grid |
| 14 | `_store_rotated` | amd | `amd/ops/qsa_prepare.py:133` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); 纯逐元素候选；未为本环境构造 bespoke 输入/grid |
| 15 | `_qsa_prepare_kernel` | amd | `amd/ops/qsa_prepare.py:151` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); QSA 跨 kernel 分块协作（split-K/merge/store/compress/indexer/metadata），依赖 KV/状态 cache 与 slot 映射，单 kernel 解释无法复现端到端语义 |
| 16 | `_lookup_ple_embedding_from_pinned_kernel` | common | `common/ngram_embedding.py:378` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); 访问 pinned host 内存（UVA），interpreter 无 pinned 内存后端 |
| 17 | `_ple_ngram_ids_kernel` | common | `common/ops/ple.py:25` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); 调用 tl.extra.cuda GDC/PDL 扩展指令，CPU interpreter 无对应后端 |
| 18 | `_ple_gate_kernel` | common | `common/ops/ple.py:186` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); 调用 tl.extra.cuda GDC/PDL 扩展指令，CPU interpreter 无对应后端 |
| 19 | `_ple_conv_kernel` | common | `common/ops/ple.py:320` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); 调用 tl.extra.cuda GDC/PDL 扩展指令，CPU interpreter 无对应后端 |
| 20 | `_ple_conv_writeback_kernel` | common | `common/ops/ple.py:493` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); QSA 跨 kernel 分块协作（split-K/merge/store/compress/indexer/metadata），依赖 KV/状态 cache 与 slot 映射，单 kernel 解释无法复现端到端语义 |
| 21 | `_build_qsa_metadata_kernel` | common | `common/qsa_cache.py:207` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); 调用 tl.extra.cuda GDC/PDL 扩展指令，CPU interpreter 无对应后端 |
| 22 | `_grouped_gemma_rmsnorm_kernel` | nvidia | `nvidia/ops/hc.py:13` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); NVIDIA 分支；本专项目标架构为 AMD/gfx936，该副本不在本侧验证范围 |
| 23 | `_hc_silu_kernel` | nvidia | `nvidia/ops/hc.py:82` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); NVIDIA 分支；本专项目标架构为 AMD/gfx936，该副本不在本侧验证范围 |
| 24 | `_hc_gate_mix_kernel` | nvidia | `nvidia/ops/hc.py:126` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); NVIDIA 分支；本专项目标架构为 AMD/gfx936，该副本不在本侧验证范围 |
| 25 | `_hc_combine_kernel` | nvidia | `nvidia/ops/hc.py:189` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); NVIDIA 分支；本专项目标架构为 AMD/gfx936，该副本不在本侧验证范围 |
| 26 | `_hc_combine_norm_kernel` | nvidia | `nvidia/ops/hc.py:273` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); NVIDIA 分支；本专项目标架构为 AMD/gfx936，该副本不在本侧验证范围 |
| 27 | `_qsa_sparse_paged_gqa_splitk_kernel` | nvidia | `nvidia/ops/qsa.py:32` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); NVIDIA 分支；本专项目标架构为 AMD/gfx936，该副本不在本侧验证范围 |
| 28 | `_qsa_merge_splitk_kernel` | nvidia | `nvidia/ops/qsa.py:237` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); NVIDIA 分支；本专项目标架构为 AMD/gfx936，该副本不在本侧验证范围 |
| 29 | `_store_qsa_rows_kernel` | nvidia | `nvidia/ops/qsa.py:294` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); NVIDIA 分支；本专项目标架构为 AMD/gfx936，该副本不在本侧验证范围 |
| 30 | `_compress_qsa_groups_kernel` | nvidia | `nvidia/ops/qsa.py:331` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); NVIDIA 分支；本专项目标架构为 AMD/gfx936，该副本不在本侧验证范围 |
| 31 | `_qsa_mqa_paged_uniform_kernel` | nvidia | `nvidia/ops/qsa_indexer.py:19` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); NVIDIA 分支；本专项目标架构为 AMD/gfx936，该副本不在本侧验证范围 |
| 32 | `_qsa_mqa_paged_prefill_kernel` | nvidia | `nvidia/ops/qsa_indexer.py:111` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); NVIDIA 分支；本专项目标架构为 AMD/gfx936，该副本不在本侧验证范围 |
| 33 | `_expand_qsa_indices_kernel` | nvidia | `nvidia/ops/qsa_indexer.py:222` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); NVIDIA 分支；本专项目标架构为 AMD/gfx936，该副本不在本侧验证范围 |
| 34 | `_norm_rope` | nvidia | `nvidia/ops/qsa_prepare.py:11` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); NVIDIA 分支；本专项目标架构为 AMD/gfx936，该副本不在本侧验证范围 |
| 35 | `_to_dst_dtype` | nvidia | `nvidia/ops/qsa_prepare.py:84` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); NVIDIA 分支；本专项目标架构为 AMD/gfx936，该副本不在本侧验证范围 |
| 36 | `_store_rotated` | nvidia | `nvidia/ops/qsa_prepare.py:94` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); NVIDIA 分支；本专项目标架构为 AMD/gfx936，该副本不在本侧验证范围 |
| 37 | `_qsa_prepare_kernel` | nvidia | `nvidia/ops/qsa_prepare.py:112` | blocked-env | — | 环境阻塞：ImportError: /lib64/libm.so.6: version `GLIBC_2.29' not found (required by /public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/triton/_C/libtriton.so); NVIDIA 分支；本专项目标架构为 AMD/gfx936，该副本不在本侧验证范围 |

## 状态计数

- `blocked-env`: 37

- 内核总数：**37**
- 可解释执行（interpretable）：**0**

## CPU Reference 算子族对照

| 参考族 | CPU Reference 实现 | 本包 triton 内核对应 | 覆盖情况 |
|--------|--------------------|----------------------|----------|
| gemv | `gemv_naive / gemv_vec` | 本包内无 triton.jit（GEMV 走 HIP/CuTe 路径） | 无对应 triton 内核 |
| moe grouped GEMM | `moe_grouped_naive / vec` | 本包内无 triton.jit（grouped GEMM 走 low_latency_gemm / CuTe） | 无对应 triton 内核 |
| QSA attention | `qsa_naive / qsa_vec` | amd/ops/qsa.py、common/qsa_cache.py 各内核（状态化分块协作） | 有对应，待真机/可用环境核验 |
| GDN (gated delta rule) | `gdn_naive / gdn_vec` | 本包内无 triton.jit（GDN 在 HIP 源码 ops/gdn） | 无对应 triton 内核 |
| PLE n-gram embedding | `ple_ngram / ple_ngram_vec` | common/ops/ple.py、common/ngram_embedding.py 各内核 | 有对应，待真机/可用环境核验 |
| MTP draft verify | `mtp_accept` | 本包内无 triton.jit（mtp.py 为组合逻辑） | 无对应 triton 内核 |
| TP shard / offload | `tp_row_reduce / offload_roundtrip` | 纯 CPU 参考，无对应 GPU 内核 | 无对应 triton 内核 |

> 说明：参考族的数学正确性由 `acceptance/ops_cpu/test_ops_cpu.py`、`test_tiny_model.py` 在 CPU 上固定；上表只标注 triton 内核对应关系，不代表 GPU 算子已验证。
