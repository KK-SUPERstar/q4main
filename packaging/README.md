# packaging —— v0.1 发布打包件

| 文件 | 用途 |
|---|---|
| MANIFEST.md | 镜像包 / 权重包两份清单、排除项、打包步骤、发布门禁 |
| RELEASE_NOTES.md | 交付能力、已知缺陷、不承诺项 |
| scripts/start.sh | 唯一启动入口（转发 tools/serve_tp2_decode.sh） |
| scripts/stop.sh | 按端口优雅停止，30s 后 SIGKILL 兜底 |
| scripts/health.sh | /health + /v1/models 探活，非 200 退出 1 |
| checksums/gen_weights_sha256.sh | 生成权重包 SHA256SUMS |

未收入本目录、但发布必需的仓外件：`~/.q4py`、DTK 26.04、`release/lib_gfx936/*.so`、`/root/private_data/model_qwen4_exp`。
`release/` 已在 .gitignore 中，二进制不入库，仅以 `release/install_manifest_head.json` 记录 sha256。
