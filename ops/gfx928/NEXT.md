# 续接说明（明天拿到 gfx936 后从这里开始）

前提：**不推倒重来**。现有代码、产物、补丁全部保留，按下面顺序接着做。

---

## 0. 开工前先确认一件事：卡到底是什么架构

```
rocminfo | grep -o 'gfx[0-9a-f]*' | sort -u
rocm-smi --showmeminfo vram | grep -E 'HCU|Used'
```

- 出 `gfx928` → 用 `ops/gfx928/`，`lib/` 里的三架构库直接可用。
- 出 `gfx936` → 用 `ops/gfx936/`，但注意那套产物从未在真机验证过（只编译通过）。
- **无论哪种，都不要改 `--offload-arch` 之外的任何东西**；如果装错架构，
  表现是 kernel 加载失败或数值错，不是慢。

`lib/` 下三个 `.so` 是三架构超集（gfx906+gfx928+gfx936），任何一张卡都能选到正确
code object，可以直接用，不需要重编。

## 1. 第一件事：把 TP2 起起来（唯一的 P0）

```
cd /root/private_data/qwen4_vllm
bash launch_tp2_now.sh          # 现有脚本，bf16，4K，eager，TP2
tail -f $(cat logs/tp2_current_log.txt)
```

**盯这几行，按行判断卡在哪一段**：

| 日志 | 阶段 | 正常耗时 |
|---|---|---|
| `Loading safetensors checkpoint shards` | 权重加载 | ~4 min（33 shard，PARASTOR） |
| `Setting attention block size` | KV cache 布局 | < 1 min |
| `DP group leader ... world_size=2` | 分布式组建立 | < 1 min |
| `Starting vLLM API server` / `Uvicorn running` | ready | — |

**本次停在这里**：`DP group leader` 之后 60 秒无新日志、显存 2 MiB。
所以下一次如果还是停在同一处，直接做这三件事，不要重跑第三次：

```
P=$(pgrep -f "EngineCore" | head -1)
grep -E '^(State|Threads)' /proc/$P/status
for t in /proc/$P/task/*; do cat $t/wchan; echo; done | sort | uniq -c | sort -rn | head
ps --ppid $P -o pid,stat,etime,cmd
```

判据：worker 进程存在且 `etime` 在增长 = 在初始化；worker 不存在 = spawn 失败，
去看日志里 `Worker failed` 那段完整栈。

## 2. 第二件事：先证明接口能用，再谈性能

模型 ready 后按这个顺序，**每一步都要留下原始输出**：

1. `curl -s localhost:8001/v1/models` → 有 `qwen4`
2. 非流式：`/v1/chat/completions` 带 `"stream": false`，max_tokens 32，
   检查返回文本不是乱码、不是空、不是重复
3. SSE：`"stream": true`，确认逐块返回、`[DONE]` 结尾
4. 正确性抽检：问 2-3 个有确定答案的问题（算术、中文常识），人眼比对
5. 只有 1-4 全过，才算"OpenAI 兼容接口正常"

**明确未验证、不能标为通过**：TTFT、Decode TPS、Prefill TPS、TPOT、P50/P95、
KV cache 占用、RCCL 耗时。这些要模型跑起来后单独测。

## 3. 第三件事：MoE 从 reference 拉回原生（性能最大头）

已定位，动手点很明确：

```
vllm_fl/dispatch/backends/flaggems/impl/fused_moe.py:115
    from flaggems_vllm import invoke_fused_moe_triton_kernel   # 模块不存在
```

三个选项，按优先级：

1. **找 `flaggems_vllm` 从哪来**——它可能是平台私有 wheel，问平台或查
   `/opt` 下有无对应安装包。装上就直接通了，改动最小。
2. **换 import 源**：若 `flag_gems` 里有同名 kernel，把第 115 行改指过去。
   验证方式：`python -c "import flag_gems; print(hasattr(flag_gems,'invoke_fused_moe_triton_kernel'))"`
3. **接自己的 `libq4moe.so`**：在 `vllm_fl/dispatch/backends/vendor/` 下挂一个
   hygon 实现，按 `fused_moe` 的 op 名注册，256 专家 / top-8 / intermediate 512
   的真实形状要先单独测通，再上线。

验收标志：日志里不再是
`Op 'invoke_fused_moe_triton_kernel' using 'reference.torch'`，
而是出现 flaggems 或 vendor:hygon；并且**端到端 tokens/s 有可测提升**。
只看配置开关不算。

## 4. 明确不在本轮范围（用户已划出）

MTP、Graph Capture、高性能算子调优、gfx928 兼容性 —— 全部后续。
`--enforce-eager` 保持不变，不要为了"看起来快"去开 graph。

## 5. 现场清单（都在仓库里，已提交）

```
ops/gfx928/HW.md                    硬件与工具链事实（覆盖旧 gfx936 假设）
ops/gfx928/FREEZE_20261210.md       冻结报告：通过/未通过逐条
ops/gfx928/NEXT.md                  本文件
ops/gfx928/lib/*.so                 纯 gfx928 编译产物（证据，可回退）
ops/gfx928/bin/q4ops_smoke          dlopen 冒烟程序
ops/gfx928/start928.sh              我用的启动脚本（参数与 launch_tp2_now.sh 相同，dtype float16）
ops/gfx928/evidence/fail_rotary_import.log   75 KB，含完整失败栈
ops/gfx928/evidence/boot_after_fix.log       修复后那次的启动日志
ops/gfx928/evidence/launch_out.log

lib/*.so                            三架构超集，生产加载路径
ops/gfx936/                         上机前为 gfx936 准备的一切，原样保留，未验证
ops/gfx906/                         研发期源码与数据，原样保留

venv310/.../rotary_embedding/common.py        已打补丁（第 223 行）
venv310/.../rotary_embedding/common.py.bak_q4 原始备份
```

## 6. 一条命令恢复补丁（如果环境被重建）

```bash
F=venv310/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py
sed -i '223s|from vllm.vllm_flash_attn.layers.rotary import apply_rotary_emb|from flash_attn.layers.rotary import apply_rotary_emb  # q4: ROCm has no _vllm_fa2_C|' "$F"
```

环境重建后**必须**重打这个补丁，否则模型一起服务就崩，且报错信息误导性很强
（说 flash_attn 不是包，实际是 ROCm 上 vllm_flash_attn 主动 raise）。

## 7. 验收标准（达不到就不算通过）

| 项 | 通过条件 | 当前 |
|---|---|---|
| TP2 启动 | 日志出现 API server ready，且 `/v1/models` 返回 qwen4 | ✗ 未达 |
| 双卡都吃到权重 | 两卡显存各 ~53 GiB | ✗ 停在 2 MiB |
| 非流式生成 | 返回可读中文，无乱码/空/循环 | ✗ 未测 |
| SSE 流式 | 逐块返回 + `[DONE]` | ✗ 未测 |
| 数值正确性 | 3 个确定答案问题人眼比对通过 | ✗ 未测 |
| 稳定性 | 连续 20 次请求无错、显存不增长、不 OOM | ✗ 未测 |
| MoE 原生 | 日志不再出现 reference.torch，且 tokens/s 提升可测 | ✗ 未做 |
| 性能指标 | TTFT / Decode TPS / Prefill TPS / TPOT / P50/P95 五项齐全 | ✗ 未测 |
