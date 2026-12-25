# 2026-12-25 全量产物同步记录

## 同步包

- Windows/云主机中转包：`q4-push-payload-20261225.zip`
- SHA-256：`59cb03e5164ed383322f3889868d86cd35f9e7d4322ffdbb6a5d044babb7102e`
- 内容：q4mono 最终源码与冻结标签源码包、q4acc 生产工具、cluster_shim、P0/P1 测试结果、日志、补丁、报告和清单。
- 发布前处理：扫描私钥、密码、token 和 SSH 连接特征；q4mono 文本中的个人 SSH endpoint 已替换为 `[REDACTED_Q4_SSH_ENDPOINT]`。

## 远端分支与导入提交

| 分支 | 导入位置 | 最终导入提交 |
| --- | --- | --- |
| `q4/mono-l15` | `imports/q4mono/cbea4e1-20261225/` | `2cc9ea61956801797f93691bd7a5810ea4ed31f1` |
| `q4/tp2-single100-gdn-strided` | `release_snapshots/20261225/q4acc/`、`release_snapshots/20261225/cluster_shim/`、`evidence/20261225_p1_gdn_strided/full_snapshot/` | `a52628976ad43bc7c0f67572733db7b1ff01bca8` |
| `q4/tp2-single100-host-opt` | `release_snapshots/20261225/cluster_shim/`、`evidence/20261225_p0_host/full_snapshot/` | `1367b489b40cbee0a83702728c8e6b8d13a18df4` |
| `archive/20261225-full-production-snapshot` | `snapshots/20261225/` | `945fd301b3ab3f731dbb7f396a263921a6664892` |

导入工作流运行：<https://github.com/KK-SUPERstar/q4main/actions/runs/51813262376>。

## q4mono 原始版本身份

- master 快照：`cbea4e1690a5e21439198bb3f38eccc861036159`
- `exp-mono-l15`：`4824363656cd3b1253b0e85791dc629edabcbae4`
- `exp-mono-exact-l5`：`276f04df90fd455e77a40191a0b2e2ee53a85fae`
- `exp-mono-exact-l2`：`22ce0b6f8e44905adb0207429fa29ce4050a0c8c`
- `exp-mono-exact-l0`：`41c2ad3dbfaa9424a094180bcd36fb303e5f0fb9`
- `exp-mono-prod-117tok`：`0365a5ed34027bb8d22bb4c33caa7bd9afc3e30f`；该实验 `reference_exact=false`，仅作为失败证伪记录保留，不得作为性能交付基线。

各导入目录中的 `IMPORT_MANIFEST.json` 记录文件大小和 SHA-256；`IMPORT_NOTE_20261225.md` 记录导入边界。

## 未直接进入 Git 的资产

以下内容不适合直接写入公开 Git 仓库，未被伪装成已推送：

- 模型权重、完整 `site-packages`、Triton 缓存、运行时 `.so` 大产物和原始服务运行目录。
- `/root/private_data/q4migrate/q4-release-20261220.tar.xz`（约 1.8 GB）等超过 Git 合理体积的发行包。
- 含未脱敏连接历史的 q4mono 原始 Git bundle；当前公开导入的是 endpoint 脱敏后的源码树和逐标签源码包，原始 bundle 保留在受控迁移存储中。
- SSH 私钥、askpass、密码和访问令牌。

这些资产如需远端留存，应使用 Release 附件、对象存储或私有制品库，并另行记录校验值；不能以 Git 单文件提交替代。

## 证据边界

P1 GDN strided 的性能结论仅来自单并发、n=256、on/off/反向 on 小样本 A/B；`performance_pass=false` 是绝对性能窗口阈值未通过，不代表 token exact 失败。跨请求隔离、交错请求、长上下文、profiler kernel 计数和长期稳定性仍未完成。Host P0 与 q4mono L15 `.so` 的组合集成验证也尚未完成。
