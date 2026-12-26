# packaging —— 发布与交付说明

本目录提供生产启动/停止/健康检查三件套与打包清单说明。**本目录本身不含模型权重或预编译 `.so` 二进制**（二进制与权重为外部交付件，哈希记录于 `release/install_manifest_head.json` 与发布说明）。

## 快速导航

- **从零部署到 OpenAI API**：请先阅读 [docs/QUICKSTART.md](../docs/QUICKSTART.md)（含外部依赖清单与机器特定路径说明）。
- **当前发布说明**：见 [RELEASE_NOTES.md](RELEASE_NOTES.md)（当前正式基线 127.683 TPS、Mono Runtime `v0.1.0-rc.1` Pre-release 及候选开关说明；早期 20.5 TPS 原文已归入历史附录）。

| 文件 | 用途 |
|---|---|
| [MANIFEST.md](MANIFEST.md) | 镜像包 / 权重包两份清单、排除项、打包步骤、发布门禁 |
| [RELEASE_NOTES.md](RELEASE_NOTES.md) | **当前发布说明** + 早期 v0.1 历史附录 |
| `scripts/start.sh` | 启动入口（转发 `tools/serve_tp2_decode.sh`；监听端口由该 serve 脚本内 `--port` 参数决定，当前脚本内写死 `--port 8101`） |
| `scripts/stop.sh` | 按端口优雅停止，30s 后 SIGKILL 兜底（用前核对脚本中的默认端口参数） |
| `scripts/health.sh` | `/health` + `/v1/models` 探活，非 200 退出 1 |
| `checksums/gen_weights_sha256.sh` | 生成权重包 SHA256SUMS |

## Mono Runtime 预发布包与本目录生产包的区别

- `q4-release-20261220.tar.xz` 等**生产基线快照包**：包含完整生产目录结构（`app/`、Python 环境引用、算子 `.so`、模型路径配置），是复现生产基线的环境载体（外部归档分发）。
- `q4_mono_runtime_v1_20261226.tar.gz`（Pre-release `v0.1.0-rc.1` 附件）：**仅包含 Mono Runtime 运行时源码包**，用于候选运行时构建和评估，不能单独拉起生产模型服务。

未收入本目录、但生产启动必需的仓外件：`~/.q4py` / `venv310`、DTK 26.04、`release/lib_gfx936/*.so`（或 `lib` 目录）、模型权重目录（原环境名为 `model_qwen4_exp`）。`release/` 已在 `.gitignore` 中，二进制不入 git，仅以 `release/install_manifest_head.json` 记录 sha256。
