# Qwen4 v0.1 发布清单（最小可发布版本）

基线：`q4main` @ `6e02388` ｜ 模型 Qwen4-35B-A3B BF16 TP2 ｜ 硬件 Hygon BW1000 ×2（gfx936）｜ DTK 26.04

---

## 1. 推理系统镜像（Runtime Image）

| 组件 | 入库/来源 | 校验 |
|---|---|---|
| Linux 用户态 | `~/.q4py/cpython-3.10.22`（仓外，需打进镜像） | — |
| Python 依赖 | `release/venv310_freeze.txt` 重建 | `vendor/wheels/SHA256SUMS`（17 wheel） |
| PyTorch / vLLM / FlagOS | 同上 venv | 同上 |
| 海光适配层 / HIP | DTK 26.04（`/public/software/compiler/dtk-26.04`，仓外挂载或打包） | `docs/ABI_SANDBOX_FINGERPRINT.txt` |
| ABI 隔离库 | `libs/gcc13`、`libs/glog1` | 各自 `SHA256SUMS` |
| 自研内核源码 | `ops/gfx936/lib/*.hip`（8 个） | 入库 |
| 自研内核二进制 | `release/lib_gfx936/`（仓外，`release/` 已 gitignore） | `release/install_manifest_head.json` 的 `so` 段 |
| 模型/算子接线 | `production_overlay/`（20 个 py，含 `low_latency_gemm.py`） | `release/install_manifest_head.json` 的 `py` 段 |
| HIP Graph 执行 | `production_overlay/vllm_fl/platform` 门控 + `tools/serve_tp2_decode.sh` | — |
| OpenAI API | vLLM 原生 | — |
| 启动 / 停止 / 健康 | `packaging/scripts/{start,stop,health}.sh` | 本次新增 |
| 性能与诊断 | `tools/bench_gemv_sk.hip`、`bench_gemv_splitk.py`、`verify_decode_tp2.py`、`verify_gdn_recurrent_consistency.py`、`verify_splitk_prefill_consistency.py`、`real_machine_runner.py`、`preflight.py`、`q4ctl.py` | 入库 |

**进镜像的 5 个已接线 .so**（其余不进 v0.1）：

- `libq4moe_bf16.so`（MoE 间接索引）
- `libq4gemv_bf16_nt.so`（lm_head NT GEMV）
- `libq4gdncs.so`（GDN conv+scan）
- `libq4hc_gemv.so`（HC up/gate/mix）
- `libq4gdn_fused.so`（GDN 融合）

## 2. 模型权重（Model Package，独立下载/独立存储）

| 内容 | 要求 | 当前 |
|---|---|---|
| 33 个 `*.safetensors` 分片 | 106 GB，逐文件 sha256 | **校验清单待生成** |
| `config.json` | 附 sha256 | 待生成 |
| tokenizer 全套（`tokenizer*`、`*.model`、`merges.txt`） | 附 sha256 | 待生成 |
| `model.safetensors.index.json` | 附 sha256 | 待生成 |
| MTP 相关分片 | 仅当 index 内含 `mtp.*` 时打包；否则标注"MTP 不可用" | 待核 |
| `SHA256SUMS` | 由 `packaging/checksums/gen_weights_sha256.sh <model_dir>` 生成 | 待执行 |

权重包与镜像包**解耦**：镜像不含权重，服务启动时以只读挂载方式提供。

## 3. 明确不进 v0.1

- `libq4gemv_nt_splitk.so`、`libq4topk.so` 及 split-K GEMV / top-K 内核（未生效或无收益证据）
- `tools/legacy/`（18 个一次性 patch/fix/gq 脚本，已归档但不进镜像）
- `acceptance/`（619 个证据文件，39 MB）、`release/build_test`
- `docs/` 中过程性审计报告（保留在仓库，不打包）

## 4. 打包步骤

```bash
# 1) 冻结源码（先提交工作区未提交的三处改动）
git -C ~/q4main status --porcelain

# 2) 重建安装清单（py 20 + so 11 + 当前 HEAD）
cd ~/q4main && python3 tools/audit/regen_manifest.py

# 3) 编译内核
cd ~/q4main && source /public/software/compiler/dtk-26.04/env.sh && tools/build_ops.sh gfx936

# 4) 生成权重校验
packaging/checksums/gen_weights_sha256.sh /root/private_data/model_qwen4_exp

# 5) 起停与健康
packaging/scripts/start.sh
packaging/scripts/health.sh
packaging/scripts/stop.sh
```

## 5. 发布门禁（5 条全过才发）

| # | 门禁 | 判据 |
|---|---|---|
| 1 | 工作区干净 | `git status --porcelain` 无 `M`/`??` |
| 2 | 安装清单与源码基线一致 | `install_manifest_head.json` 的 `head` == 发布基线的 commit（允许其后仅有 docs/chore 提交） |
| 3 | 权重校验齐全 | `SHA256SUMS` 行数 == 33 + 4，`sha256sum -c` 全过 |
| 4 | 服务可起可停 | `health.sh` 返回 200；`stop.sh` 30 s 内退出 |
| 5 | 单序列基线复现 | 48-token sha 稳定，tok/s ≈ 20.5 |

## 6. 并发一致性状态

`6e10500` 已对齐 GDN 两条 recurrent 的 state 口径（`inplace_final_state=True`、`ssm_state_indices` 全量）与 prefill GEMV 算术（`Q4_GEMV_SPLITK_PREFILL=1`）。**整链回归尚未执行**：27 样本并发一致性、混合 prefill/decode 第 3 token 翻转都需复测。回归通过前，v0.1 按单序列交付（`--max-num-seqs 1`，27/27 一致，20.62 tok/s）。
