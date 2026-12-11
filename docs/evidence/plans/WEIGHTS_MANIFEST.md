# 模型权重完整性清单（2026-12-09）

- 实体目录：`/root/private_data/qwen4_vllm/model_qwen4_exp`（33 个 safetensors 分片）
- 第二路径：`/root/private_data/SothisAI/model/Aihub/Qwen4-35B-A3B/main/Qwen4-35B-A3B`，**硬链接**指向同一 inode
- 同 inode 分片：**33/33**；分片总字节：113,646,722,552
- 校验方式：全量 SHA256，两目录逐行比对 **33/33 一致，0 mismatch**
  （原始值：`backup_20261209/sha/A.sha256`、`B.sha256`、`compare.tsv`）
- 逐分片明细：`docs/weights_manifest.tsv`

## config.json（刻意保留两份不同版本）

| 路径 | md5 |
|---|---|
| `model_qwen4_exp/config.json` | `5bb04b795c2fad0ab609d3218c4e503e` |
| `SothisAI/.../config.json` | `26ec0111195549914e65e7157cadc425` |

两份 config 不同是有意为之：平台侧那份带平台字段，推理用实体目录那份。
**不得互相覆盖。**

## 只读约束

1. 禁止原地转换（dtype/量化）、覆盖或重写任何 `*.safetensors`。
2. 硬链接意味着对任一名字的原地写会同时改另一份；任何写操作前先 `cp` 出新文件。
3. 任何重新下载/替换权重必须先更新本清单与 `sha/A.sha256`，并重跑 33 分片比对。
