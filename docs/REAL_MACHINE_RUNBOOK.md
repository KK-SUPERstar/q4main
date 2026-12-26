# 真机验收 Runbook（G0-G9，通用公开版）

> 前置：`FREEZE_MANIFEST.md` 四件套冻结 + 部署漂移审计（drift=0）。
> 约束：TP2 两卡协同同一请求（禁乘二）、BF16 权重、FP32 GDN 状态、`gpu_memory_utilization=0.92`。
> 路径约定：所有本地/集群路径通过环境变量配置（示例：`export Q4_ROOT=/opt/q4main` `export Q4_MODEL_DIR=/data/models/qwen4` `export Q4_EVIDENCE_DIR=/data/q4-evidence/run-$(date +%Y%m%d)`），不要在脚本中硬编码个人账号或共享存储用户名目录。

## 执行顺序

### Phase 0 — 环境核验（30 min）

**0.0 启动前冷热态探测（缺陷 D6 回归项）**
共享文件系统（NFS 等）元数据延迟会让“看起来正常”的环境启动失败：历史实测 507 文件冷态 stat 19.4 s、热态 4.5–7 s；`import torch` 从共享盘 37 s、本地盘 4 s。启动前先跑：

```bash
time python -c "import torch"          # 期望 < 8 s（热态）
time bash -c "ls -l $Q4_ROOT/vllm | wc -l" # 期望 < 2 s
```

超过阈值 → 先做本地缓存预热（缓存必须可重建、由启动器负责），不要把 venv/权重随意复制到容器临时目录后就当作持久备份。

1. `git_sha` 记录（应与 `FREEZE_MANIFEST` 一致）。
2. 容器/运行环境启动：超算环境可加载 `apptainer` 模块后 `apptainer exec`；普通 DCU 服务器直接在已部署 DTK 26.04 的容器中执行。
3. `hipcc --version` 与 DTK 26.04 环境校验（哈希判据与 `FREEZE_MANIFEST` 对齐）。
4. `source "$Q4_ROOT/tools/activate_q4math.sh"`（若部署包包含该脚本）。
5. 自研 `.so` 加载冒烟（`ctypes.CDLL` 逐个加载并核对符号）。

### Phase 1 — 数值正确性（2 h）
1. 启动 vLLM serve（TP2、BF16、`gpu_memory_utilization=0.92`）。
2. 逐层隐藏状态差分（参考实现 vs 生产路径）：相对误差 ≤ 2.5e-3。
3. Logits 相对误差 ≤ 2⁻⁸（采样 100 token）。
4. 状态提交/回滚：MTP 草稿回滚后 KV/GDN 状态一致（`reference exact` 门禁）。

### Phase 2 — 性能 Benchmark（1 h，`realtime_benchmark_def`）
| 场景 | 目标（tok/s） | 历史仿真预测（非实测基线） |
|---|---|---|
| S1 已接线基线 | ≥100 | 121.96 |
| S2 全接线+Graph 40% | ≥147 | 179.77 |
| S3 全接线+Graph 60% | ≥179（挑战200） | 201.43 |
| S4 MTP k=4 a=0.7 | ≥180 | 202.55 |
| S5 鲁棒 jitter ±10% | p50 ≥100 | 169.4 |

> 注：表中“历史仿真预测”列仅为早期模型预测值，不代表实测；当前正式生产基线与候选实测值见 [BENCHMARK.md](BENCHMARK.md)。

指标：单用户 tok/s（不乘二）、p50/p99 ms/token、TTFT、峰值显存、capture pool 字节。

### Phase 3 — 准入项（2 h）
- Worker HIP 模块加载与真实推理调用路径核验（禁止只检查接口空壳）。
- `gpu_memory_utilization=0.92` 显存门真机核验（KV ≥ 291,294 token）。
- 真机带宽锚点校准（lm_head / MoE / GDN / elementwise 四锚点）。
- 峰值显存实测与 dispatch 开销实测。
- 一键验收脚本 G0–G9 真机项。

### Phase 4 — Graph 真机项
- Capture pool 实测值回填准入清单。
- 双 Rank 重放一致性（TP2 两侧同序）。
- 参数改写覆盖核查（DeviceStepParams 全 kernel）。
- RCCL 捕获兼容性。

### 回退预案
- 环境变量 `Q4_*_FUSED=0` 逐项关闭对应融合开关。
- 从部署前的版本备份包恢复被替换的 4 个模块文件（恢复前核对 SHA256）。

## 证据归档
- 每个 Phase 输出归档至 `${Q4_EVIDENCE_DIR}/phase_<N>.md`。
- 每次测试记录 `git_sha`、环境镜像/DTK 版本、完整启动参数与原始输出；对外发布前按 [OPEN_CORE_POLICY.md](OPEN_CORE_POLICY.md) 脱敏账号、作业号与内部路径。
