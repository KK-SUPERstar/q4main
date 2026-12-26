# Q4 Split-K GEMV 无损优化候选 (mode=4)

针对 gfx936 BF16 `M<=4` Split-K GEMV (`q4_gemv_bf16_nt_splitk_fused_cg`) 的 drop-in 位精确优化库源码。

## 文件
- `gemv_opt.hip`: Round 1–4 源码（mode 0–4 与回落原函数 `_orig`）。
- `gemv_opt_r3.hip`: 全模型验证实际加载的版本（mode 0–14，本候选固定使用 `mode=4`；另支持 `mode=14` 按 `Q4_GEMV_OPT_TABLE` 逐 shape 查表，本批未启用）。
- `build_gemv_opt.sh`: CPU 侧 `hipcc` 构建脚本，产物 `build/libgemv_opt_r3.so`（实测库 SHA256 见构建脚本注释）。

## mode=4 位精确原理
1. 不改动 `plan_split` / `real_split` / `kper` 的 K 切分映射与 `rs`（`rs` 仅支持 `{1,2,4,8}` 且 `M<=4` 时命中，`rs=1` 用编译期精确 `MCAP=M` 模板展开；其余 shape 直接回落原 `q4_gemv_bf16_nt_splitk_fused_cg`）。
2. 仅将每线程加载改为按递增 `i` 顺序的 `4xuint4` 批量预载（`CW=2` 或 `CW=1` 按 shape 固定），FP32 累加仍按递增 `i` 顺序 `acc[m][0]/acc[m][1]` 与 `acc2` 累加。
3. warp 内归约保持与原实现完全一致的 `shfl_down` 宽度顺序 `(16,8,4,2,1)`，最后 `a0+a1` 相加顺序不变；K 维 split 累加顺序（`zz` 递增）不变。
4. 在 M=1..4 × 4 随机种子 + 非对齐边界 N/K + Graph 回放全矩阵校验中输出与基线 0 bit 差异；完整 40 层模型 `reference_exact`、`repeat_exact`、14 长度 `gate_sweep` 与跨请求隔离全部通过。

## 生产启用（不改生产文件）与回滚
- 启用（仅设置进程环境变量后重启服务）：
  `Q4_GEMV_SPLITK_SO=<libgemv_opt_r3.so 绝对路径>`、`Q4_GEMV_OPT_MODE=4`、`Q4_GEMV_SPLITK_FUSED=1`、`Q4_GEMV_SPLITK_CG=1`。
- 回滚：取消上述 4 个环境变量并重启生产，即恢复生产原始 `libq4gemv_nt_splitk_fused.so`（生产原始 `.so` 从未被修改）。

## 实测结论摘要（详见 evidence/20261226_gemv_moe_p0/REPORT.md）
- 200 次代表 GEMV 微基准：3.3066 ms → 2.5858 ms（净省 0.7208 ms）。
- 完整模型 256-token 两次（B1/B2）：`tps_median` 132.179 / 132.148 TPS（同机基线 127.343 / 冻结 A1 127.381），净增约 +4.8 TPS (+3.8%)，exact 全过。
