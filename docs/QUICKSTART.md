# QUICKSTART — 从环境准备到启动 OpenAI 兼容 API 服务

> 本文说明**生产默认路径**（vLLM/FlagOS + Q4 算子覆盖层）的部署步骤，以及 Mono Runtime 预发布覆盖包的定位。Mono Runtime 默认关闭，首次部署生产基线时请保持默认关闭。

## 1. 开始之前：必须知晓的外部依赖

本仓库**不随附**模型权重、编译好的 `.so` 二进制或完整虚拟环境。直接 `git clone` 后不能立刻在没有外部运行包的机器上启动服务。

| 依赖项 | 已验证版本 / 规格 | 获取与存放说明 |
| --- | --- | --- |
| 硬件 | 2× 海光 HCU **gfx936**（各 65,520 MiB），DTK 驱动已安装，`hy-smi` / `rocm-smi` 可见双卡 | 两卡需属于同一 TP 节点且互通 RCCL |
| DTK SDK | **DTK 26.04**（源码构建用 `source /path/to/dtk-26.04/env.sh`） | 厂商 SDK，不在本仓内；厂商许可需自行遵守 |
| Python 环境 | CPython **3.10.22**，PyTorch **2.10.0**（hip 6.3.26113），vLLM **0.32.0+flagos**，vllm-plugin-FL `0.5.0.dev0+g4856534`，FlagGems `5.4.0` | 历史生产环境使用 `~/.q4py` / `venv310`（见下文路径说明） |
| 模型权重 | Qwen4-35B-A3B BF16（105.84 GiB，33 个 `safetensors` 文件） | 需外部准备；可用 `packaging/checksums/gen_weights_sha256.sh` 生成校验 |
| 编译产物 `.so` | `libq4gemv.so`、`libq4gdn*.so` 等生产算子库（ABI 见 [ABI_FREEZE.md](ABI_FREEZE.md)） | 不入 git；运行前核对 `release/install_manifest_head.json` 中记录的 SHA256，或按 `ops/gfx936/` 源码用 `hipcc` 自行编译 |
| 基线运行包 | 历史生产快照包 `q4-release-20261220.tar.xz`（1.8 GB，SHA256 `196d3c8af980f4effe17f3d5769117729294e8bc0c456e9d87ed96ffca5ef80d`） | 外部归档交付件（非 GitHub Release 附件）；含生产目录骨架 |
| Mono Runtime 覆盖包（可选候选） | `q4_mono_runtime_v1_20261226.tar.gz`（351,596 B，SHA256 `f178ff69b867ad942a11facf4519960e10fb14344030c6890fe66b749dcd04f2`） | 在 GitHub Pre-release `v0.1.0-rc.1` 下载；**仅用于实验评估，默认关闭** |

## 2. 路径约定与已知机器特定硬编码（重要）

仓库部分脚本保留了原研发机器上的绝对路径，外部用户**必须先检查再启动**：

- `tools/serve_tp2_decode.sh` 内部硬编码：`cd /root/private_data/qwen4_vllm`、使用 `venv310/bin/python venv310/bin/vllm serve model_qwen4_exp ...`，默认监听端口 **`--port 8101`**，且仓库版脚本 `Q4_MTP_TOKENS` 默认取 `1`（K=1）。
- **2026-12-26 正式生产快照**（127.683 TPS 基线所在实例）实际运行目录为 `/root/q4-release`、服务端口 **`8117`**、MTP **K=2**，其启动环境来自生产快照而非未修改的仓库默认脚本。
- 因此外部部署有两种稳妥方式：
  1. **按基线快照包部署（推荐，最接近 127.683 TPS 口径）**：将基线运行包解到目标目录，按其 `app/` 与适配启动脚本核对 `ROOT`/端口/权重路径后启动（脚本参考 `packaging/README.md` 与 `packaging/MANIFEST.md`）。
  2. **按仓库源码方式部署**：创建与硬件匹配的 venv，应用 `production_overlay/` 覆盖文件与 `ops/gfx936/patches/`（或安装带覆盖补丁的 vLLM 包），把模型目录放到可访问路径，并按本地路径修改 `tools/serve_tp2_decode.sh` 的 `cd` 目录、Python/vllm 路径与 `--port`。如需对齐生产 K=2 配置，按快照配置设置 `num_speculative_tokens=2`（注意仓库脚本的 `case` 分支仅放行 `0/1`，修改 MTP K 需同步调整参数构造并做 reference 门禁验证）。

## 3. 硬件与软件自检

```bash
# 1) 检查双卡可见与显存空闲
hy-smi --showmeminfo vram || rocm-smi --showmeminfo vram

# 2) 检查 DTK 环境
source /opt/dtk-26.04/env.sh 2>/dev/null || source /public/software/compiler/dtk-26.04/env.sh
python3 -c "import torch, vllm; print(torch.__version__, torch.cuda.is_available(), vllm.__version__)"
# 在 venv310 环境中执行则使用 venv310/bin/python；预期 vllm==0.32.0 系，2 卡可见

# 3) 检查 NUMA 拓扑（核绑定按各卡 PCI 节点自动计算）
numactl --hardware
```

## 4. 启动、健康检查与 OpenAI API 调用

### 4.1 启动与停止

仓库标准入口（`packaging/scripts/start.sh` 只是转发器，**不自行拼装参数**）：

```bash
# 默认转发到 tools/serve_tp2_decode.sh；PORT 环境变量会被 start.sh 打印，但具体监听端口由 serve 脚本内 --port 决定
bash packaging/scripts/start.sh

# 健康检查：检查 /health 与 /v1/models，非 200 退出 1
PORT=<实际端口> bash packaging/scripts/health.sh

# 优雅停止（30s 后 SIGKILL 兜底）
PORT=<实际端口> bash packaging/scripts/stop.sh
```

若使用 12-26 生产快照目录（端口 8117），请使用该快照自带的 `start.sh` / `health.sh` / `stop.sh` 三件套，确保启停同一套配置。

### 4.2 调用 OpenAI 兼容接口

模型名以启动时 `--served-model-name` 为准（仓库脚本为 `qwen4`）。将 `<PORT>` 替换为实际端口（如 `8101` 或快照的 `8117`）：

```bash
curl http://127.0.0.1:<PORT>/health

curl http://127.0.0.1:<PORT>/v1/models

curl http://127.0.0.1:<PORT>/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4",
    "messages": [{"role": "user", "content": "用一句话介绍海光 DCU"}],
    "temperature": 0,
    "max_tokens": 128
  }'
```

## 5. 正确性与性能验收

服务启动后，先验证数值一致性再测速度：

- **串行/一致性验证**：`tools/verify_decode_tp2.py`、`tools/verify_gdn_recurrent_consistency.py`（先阅读脚本参数说明）。
- **标准 TPOT / TPS 基准**：`bench_tpot_dist.py`（快照见集成分支 `evidence/20261226_gemv_moe_p0/scripts/bench_tpot_dist.py`）：
  ```bash
  # 先采集一份基线 --out baseline.json（不带 --strict 或先用已知好基线）
  # 再对候选执行严格对比（Q4_PORT 须指向实际服务端口）：
  Q4_PORT=<PORT> python bench_tpot_dist.py --tag baseline_check --n 256 --strict \
    --reference <冻结基线.json> --out candidate_check.json
  ```
  必须同时看到 `reference_exact=true`、`repeat_exact=true`、`performance_pass=true` 才算通过（`--strict` 失败返回退出码 1）。统计口径解释见 [BENCHMARK.md](BENCHMARK.md)。

## 6. Mono Runtime 候选评估（可选，仅限测试环境）

首次部署生产**不要开启**。若已备好测试环境需要评估 Mono Runtime v1：

1. 从 tag `v0.1.0-rc.1` 获取完整源码（`runtime/mono_runtime/`），或下载 Pre-release 附件 `q4_mono_runtime_v1_20261226.tar.gz` 并核对 SHA256（`f178ff69...`）。
2. 按 `runtime/mono_runtime/build_native.sh` 和包内说明构建原生库（构建建议放 CPU 侧，编译机需 gfx936 offload 工具链，产出 `.so` 不入 git）。
3. 阅读 `runtime/mono_runtime/config.py` 中的开关与冲突声明，所有特性默认关闭；必须显式设置 `Q4_MONO_RUNTIME=1` 才会进入 Mono Runtime 路径（回滚只需 `Q4_MONO_RUNTIME=0`）。
4. 通信评估若涉及 Host AR（`Q4_MONO_TP_COMM=hostar`），建议同时开启超时守护 `Q4_MONO_COMM_GUARD=1`（见 `HOSTAR_GUARD.md`），避免超时后单 Rank 切换 RCCL 导致另一 Rank 永久等待。
5. 完整模型验收必须使用统一门禁（reference、repeat、动态 INV、跨请求隔离、abort/slot 复用、MTP rollback）与同窗 A/B/A，不得用独立 40 层 Graph 的净回收 0.78 ms/step 代替生产验收。

## 7. 回滚原则

- 所有候选 env 开关移除或置 0（`Q4_MONO_RUNTIME=0`、`Q4_MONO_LAYER_ENTRY=0`、`Q4_FUSE_QSA_HC_PREP=0`），恢复基线启动环境后重启。
- 若替换过生产覆盖 `.so` 或 `.py` 文件，按发布前的 SHA256 清单恢复原版文件；优先通过整组重启（两个 TP Rank 一起停启）恢复一致状态。
- 详见 [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) 和 [packaging/RELEASE_NOTES.md](../packaging/RELEASE_NOTES.md)。
