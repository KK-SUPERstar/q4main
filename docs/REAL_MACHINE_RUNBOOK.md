# 真机验收 Runbook（G0-G9，授权后执行）

> 前置：FREEZE_MANIFEST.md 四件套冻结 + 本轮部署漂移审计（drift=0）。
> 约束：TP2 两卡协同同一请求（禁乘二）、BF16 权重、FP32 GDN 状态、
> gpu_memory_utilization=0.92、--gres=none 之外的 DCU 申请需用户授权。

## 执行顺序

### Phase 0 — 环境核验（30 min）

**0.0 启动前冷热态探测（2026-12-12 新增，缺陷 D6 回归）**
NFSv3 元数据延迟会让"看起来正常"的环境启动失败：实测 507 文件冷态 stat 19.4 s、
热态 4.5–7 s；`import torch` 从 NFS 37 s、本地 4 s。启动前先跑：

```bash
time python -c "import torch"          # 期望 < 8 s（热态）
time bash -c 'ls -l <sp>/vllm | wc -l' # 期望 < 2 s
```

超过阈值 → 先做 local-stage 缓存预热（缓存必须可重建、启动器负责），
**不得**把 venv/权重随意复制到 `/root` 这类关机即丢的位置，也不得把证据写进本地盘。
证据目录固定：`/public/home/scnlt6gwid/q4tmp/EVIDENCE_<date>/`。

1. `git_sha=` 记录（应与 FREEZE_MANIFEST 一致）
2. `module load apps/apptainer/1.3.4` + `apptainer exec` 容器启动
3. `hipcc --version`（dcc 25.10.0-0）+ DTK 26.04 绑定（sha256 判据）
4. `source tools/activate_q4math.sh`（数学工具）
5. 5 个 .so 加载冒烟（ctypes.CDLL 逐个）

### Phase 1 — 数值正确性（2 h）
1. 启动 vLLM serve（TP2、BF16、0.92）
2. 逐层隐藏状态差分（参考实现 vs 生产路径）：相对误差 ≤2.5e-3
3. Logits 相对误差 ≤2⁻⁸（采样 100 token）
4. 状态提交/回滚：MTP 草稿回滚后 KV/GDN 状态一致

### Phase 2 — 性能 Benchmark（1 h，realtime_benchmark_def）
| 场景 | 目标 | 仿真预测 |
|---|---|---|
| S1 已接线基线 | ≥100 tok/s | 121.96 |
| S2 全接线+Graph 40% | ≥147 | 179.77 |
| S3 全接线+Graph 60% | ≥179（挑战200）| 201.43 |
| S4 MTP k=4 a=0.7 | ≥180 | 202.55 |
| S5 鲁棒 jitter ±10% | p50 ≥100 | 169.4 |

指标：单用户 tok/s（不乘二）、p50/p99 ms/token、TTFT、峰值显存、capture pool 字节。

### Phase 3 — 准入项（2 h）
- A03：Worker HIP 卡加载（容器内 6 模块 → 真机 worker）
- P0.2b：0.92 显存门真机核验（KV ≥291,294 token）
- P0.4：真机带宽锚点校准（lm_head/MoE/GDN/elem 四锚点）
- P0.5：PLE 峰值显存实测
- B01：BoltOPs dispatch 性能实测
- C03/G0-G9：一键验收脚本（真机部分）

### Phase 4 — Graph v3 真机项
- capture pool 实测（UNKNOWN → 实测值，准入口径更新）
- 双 Rank 重放一致性（TP2 两侧同序）
- 参数改写覆盖核查（DeviceStepParams 全 kernel）
- RCCL 捕获兼容性

### 回退预案
- 环境变量 Q4_*_FUSED=0 逐项关闭（5 个开关）
- venv .q4bak 备份恢复（4 个文件）
- 仿真口径全部 PREDICTED，硬件实测为准

## 证据归档
- 每个 Phase 输出 → docs/evidence/real_machine_<phase>.md
- 作业号 + git_sha + 命令 + 输出 → Slurm 台账
- 数值反例 → acceptance/math/counterexamples/
