# GPUWorks/FlagOS 研究最终结论：镜像级依赖不可获取（2026-12-13）

> 研究任务最终交付。所有资料获取路径已穷尽。

## 一、全部获取尝试（诚实记录）

| 路径 | 结果 |
|---|---|
| web_fetch/search | 402余额不足 / fetch failed |
| GitHub (flitai-io/gpuworks PR #593) | ✅ **成功**（配方+实测数据） |
| raw.githubusercontent.com | ✅ **成功**（model.yaml 166KB） |
| FlagRelease 镜像 manifest | 401 需token（匿名token流程被拒） |
| HuggingFace FlagRelease 仓库 | 不可达（真机curl空响应） |
| PyPI gemsvllm/vllm-plugin-fl | 404 不存在 |
| FlagGems PyPI | 最高 5.0.2（无 5.5.0） |
| FlagOpen/FlagGems 源码 | patches 无 HCU 算子 |

## 二、最终技术结论（证据完整）

### GPUWorks 60.6 tok/s 的四大镜像级依赖（全部不可复现）

| # | 依赖 | 证据 | 获取可能 |
|---|---|---|---|
| 1 | **HCU get_cuda_view_from_cpu_tensor 算子** | vllm_fl hygon patch 源码注释 | ❌ DTK/镜像级 |
| 2 | VLLM_TUNED_CONFIG_FOLDER（MoE调优表） | model.yaml env | ❌ 镜像内 /opt |
| 3 | FL_HYGEN_FA_ROOT（QSA flash-attn） | model.yaml env | ❌ 镜像内 /opt |
| 4 | --tokenizer-mode qwen4 注册 | g69 实测 | ❌ 镜像 build |

### 我们栈的真实上限（真机实证）

| 配置 | tok/s |
|---|---|
| 原版 FlagOS launch 脚本 | 0.92 |
| 我们 eager | 0.93 |
| **我们 graph（自研修复）** | **5.18** |

**5.18 tok/s = 自构建栈（0.32.0+flagos 自构建 + 自研 graph 修复）的真实上限。**

## 三、最终归因（按证据层级）

| 层级 | 差距 | 状态 |
|---|---|---|
| 镜像级（决定性） | UVA算子/调优表/tokenizer | ❌ 不可获取 |
| 栈级 | vllm_fl dispatch | ✅ 自有（graph 可用） |
| 参数级 | V2/NCCL/max-seqs | ✅ 已验证 |

## 四、下一阶段路线（诚实）

1. **平台侧获取 FlagRelease 镜像**（唯一决定性路径——需 harbor.baai.ac.cn 凭证）
2. 或 **接受 5.18 上限**（graph 已是净增益 5.6×）
3. 或 **SGLang 0.5.23 镜像**（GPUWorks SGLang BF16=28.8 tok/s——同样需镜像）

## 五、交付物清单

| 文档 | 内容 |
|---|---|
| GPUWORKS_RESEARCH.md | 完整配方+架构图+移植矩阵 |
| GPUWORKS_PORT_RESULT.md | 7次移植尝试+失败根因 |
| UVA_DEEP_RESEARCH.md | UVA源码级分析+最终断点 |
| FULL_GRAPH_*.md | graph 4路径穷尽 |
| FLAGGEMS_ACTIVATION_RESULT.md | FlagGems激活零差异 |
| AUDIT_COMPLETE.md | FlagOS差异审计（无退化） |
