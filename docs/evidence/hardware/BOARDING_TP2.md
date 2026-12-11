# gfx936 双卡 TP2 部署清单

复用现有 TP2 稳定路径（`launch_tp2_now.sh` / `serve.sh`），不重设架构。
本文件只回答一件事：重启之后，按什么顺序把这一堆东西装上去并确认它在跑。

---

## 1. 五个落点

| 项 | 位置 | 现状 |
|---|---|---|
| 权重 | `$ROOT/model_qwen4_exp`，33 个 shard，`model-00001..00033-of-00033.safetensors` | 106 GiB，config.json 齐全 |
| 运行环境 | `$ROOT/venv310`（python 3.10） | torch / vllm 已装；需确认能 `import torch` 且 `device_count==2` |
| 环境变量 | `$ROOT/config/env.sh` | 已有；`install_tp2.sh` 幂等追加 `Q4_OPS_LIBDIR`、`Q4_OPT_ARCH=gfx936` |
| 算子库 | `$ROOT/lib/libq4{gemv,gdn,moe}.so` | 双架构（gfx906+gfx936），gfx936 镜像已编入 |
| 启动脚本 | `$ROOT/launch_tp2_now.sh` | 现成：`--tensor-parallel-size 2 --dtype float16 --max-model-len 2048 --enforce-eager --gpu-memory-utilization 0.95` |

`--enforce-eager` 已经在启动脚本里，所以没有 graph capture 挡路，`.so` 可以直接接。
端口 8001，日志写 `$ROOT/logs/serve_tp2_<ts>.log`，当前路径记在 `logs/tp2_current_log.txt`。

---

## 2. 重启后的五步

```
cd $ROOT
bash deploy/check_tp2.sh          # 只读，0 fail 才继续
bash deploy/install_tp2.sh        # 装 so + hook + env，幂等
bash launch_tp2_now.sh            # 起 TP2 服务
tail -f $(cat logs/tp2_current_log.txt)
```

第四步看两行东西：`[q4.opt]` 的 boot 摘要（哪些功能启用、为什么没启用），
以及 vLLM 自己有没有报 OOM 或 RCCL 错。

第五步验证服务真的活着：

```
curl -s localhost:8001/v1/models | head -c 300
curl -s localhost:8001/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"1+1="}],"max_tokens":8}'
```

---

## 3. 三个必须先算的数

**每卡显存**。106 GiB 权重在 TP2 下每卡约 53 GiB，还没算 KV cache 和激活。
`--gpu-memory-utilization 0.95`。若单卡不足 60 GiB，这个组合起不来，
要么降 `max-model-len`，要么回 TP1。`check_tp2.sh` 会把每卡总量打出来，先看那个。

**MTP 状态显存**。540 MiB/卡常驻（2.00 MiB × 9 槽 × 30 层），双卡共 1.08 GiB。
gfx906 上占 16 GiB 的 3.3%，gfx936 上占比更小，但它是**额外**的，不在 53 GiB 里。

**RCCL 开销**。TP2 每层两次 AllReduce。gfx906 单卡环境从没测过多卡通信，
这是唯一一个完全没有数据的环节，也是单算子收益最可能被吃掉的地方。

---

## 4. 阈值全部作废，现场重测

gfx906 上的分派阈值一个都不能照抄，原因是 TP2 把 N 全改了：

| 张量 | TP1 | TP2 每卡 | 影响 |
|---|---|---|---|
| `lm_head` | 248320×2048 | 124160×2048 | GEMV 走哪条路要重选 |
| `in_proj_qkv` | 8192×2048 | 4096×2048 | 同上 |
| `q_proj` | 8192×2048 | 4096×2048 | 同上 |
| `k_proj/v_proj` | 512×2048 | 256×2048 | 已经很小，可能不值得上 |
| `out_proj` | 2048×4096 | 2048×2048 | 同上 |
| experts `gate_up` | 256×1024×2048 | 128×1024×2048 | MoE ROWS 分派要重验 |
| experts `down` | 256×2048×512 | 128×2048×512 | 同上 |
| GDN `value_heads` | 32 | 16 | decode v3 的 split 要重扫 |

**vocab 并行有个语义坑**：TP2 下每卡只算自己那 124160 行 logits，
sampling 前要 gather。GEMV 替换 lm_head 时必须保持"只算本片"的语义，
不能让 kernel 以为自己在算全 vocab，否则结果错但不报错。

重测方法：每个形状扫 3 个点取中位数，看 numRegs / scratch / occupancy，
再定阈值。scratch 非 0 就先修寄存器压力，别急着比时间。

---

## 5. 默认全关，这是对的

gfx936 上 registry 自动放行 0 项——bench 数据带 `bench_arch=gfx906`，
没有该架构的验收记录。所以现在起服务，跑的是**原始 vLLM 路径**，
性能等于基线，不会因为装了 `.so` 而变慢或算错。

要开收益，按这个顺序做，每步单独对照：

1. 先测基线：TP2 原样跑，记 tokens/s、prefill/decode 分段
2. 开 GEMV（`b01`）：只影响 lm_head 和前向投影，最独立，风险最低
3. 开 MoE（`b04`）：贡献最大，但要确认 128 专家下 grouped 还有收益
4. 开 GDN（`b05`）：decode v3 的 split 要按 16 value heads 重扫
5. MTP 最后开，且要先有真实接受率

每开一项写 `acceptance["gfx936"]`，三项（correct / stable / perf_ok）全 True 才会自动启用。

---

## 6. 出问题怎么退

| 症状 | 动作 |
|---|---|
| 起不来、OOM | `Q4_OPT_DISABLE=1` 再起，排除优化层；仍 OOM 就是显存不够 |
| 结果不对 | `Q4_OPT_FORCE_OFF=b01.gemv_dispatch` 单项关，定位到具体算子 |
| 变慢 | 同上，单项关，保留其余 |
| 想彻底恢复 | `python ops/common/install_opt_hook.py --revert`，再删 `$ROOT/lib` |

`Q4_OPT_FORCE_OFF` 永远优先，后续验收也不会把它覆盖回去。

---

## 7. 开机后第一批要回答的问题

1. 每卡多少显存，TP2 装不装得下 53 GiB 权重
2. 双卡 P2P / RCCL 跑不跑得通，AllReduce 一次多少 µs
3. `check_tp2.sh` 是不是 0 fail
4. `import torch` 是不是真的看到 2 张卡
5. 基线 tokens/s 是多少（这是后面所有收益的分母）

这五个数出来之前，任何"加速多少倍"都没有意义。
