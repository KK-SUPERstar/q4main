# q4acc GDN strided staging

本目录对应生产 release 的 `app/tools/q4acc/`。q4main 不镜像完整 vLLM site-packages，因此这里保存：

- `q4_gdn_strided.py`：GDN MTP verify packed-stride Triton helper（默认关闭）。
- `q4acc_gdn_strided.patch`：对 `adapt_single100.py` 与 `stage_single100.py` 的最小注入/stage 补丁。
- `test_gdn_strided_equiv.py`：DCU 上与原 FLA kernel 的输出/state 等价探针。

完整验收数据、失败实验、运行命令、回滚和来源说明见
`evidence/20261225_p1_gdn_strided/P1_GDN_STRIDED_REPORT.md`。

运行开关：`Q4_GDN_STRIDED=1` 启用；未设置或为 `0` 时全部走原 rearrange + FLA 路径。仅支持单请求、MTP K=2、严格 3-token spec verify；其他形状自动 fallback。

2026-12-25 生产 n=256：on/off 均 `reference_exact=true`、`repeat_exact=true`；4 次 on 中位均值 114.593 TPS，2 次 off 111.304 TPS（+2.96%）。状态为 EXPERIMENTAL：跨请求隔离、profiler kernel 回收和绝对性能阈值仍未完成。
