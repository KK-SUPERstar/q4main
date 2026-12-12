# 生产调用链覆盖矩阵（六级证据）

> 由 tools/audit/chain_matrix.py 生成；UNKNOWN ≠ PASS，FALLBACK = 未走自研核。

| 算子 | L1 源码 | L2 编译 | L3 接线 | L4 加载 | L5 执行 | L6 数值 |
|---|---|---|---|---|---|---|
| hc_mix | OK | OK | OK | NOT_LOADED | UNKNOWN | TESTS_PRESENT |
| gdn_conv_scan | OK | OK | OK | OK | UNKNOWN | TESTS_PRESENT |
| moe_indirect | OK | OK | OK | NOT_LOADED | FALLBACK | TESTS_PRESENT |
| head_gemv | OK | OK | OK | OK | FALLBACK | TESTS_PRESENT |
| decode_dispatcher | OK | N/A | OK | NOT_LOADED | UNKNOWN | N/A |
