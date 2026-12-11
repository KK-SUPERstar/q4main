# Qwen4-35B-A3B @ 2×BW1000 (gfx936) decode MoE 快路径 —— 代码审查报告

- 审查对象：`/root/private_data/qwen4_vllm/` 下的 decode MoE 快路径（注入式）+ gfx936 Triton decode MoE kernel + 运行态可复现性。
- 审查方式：**只读静态审查**（`cat/sed/grep/md5sum/stat/ls/diff/git log/pip list/py_compile`）。全程未修改任何源码/补丁/venv 文件，未重启或 kill 进程，未运行任何加载 GPU 或 import `vllm_fl`/`triton` 的脚本（两台卡上的推理服务未受任何干扰）。
- 审查时刻：2026-12-08 03:00–03:12 CST。远端 `date` 基线 `2026-12-08 03:11:46 CST`。
- 两条并行审查线交叉核对后合并；对冲突结论已按代码逐行复核（见 §3 R7 说明）。

## 一句话结论

**当前部署配置下（TP=2 / EP=1 / 未量化 / SiLU / 无 expert bias / 无 clamp / `--enforce-eager`）没有发现必然出错的路径（P0=0），运行统计 `error=0`、triton 命中 7565 次、verify 6 条 `max_abs ≤ 1.22e-04`；但有 7 条 P1 是"换配置或换场景就静默算错/验证失效"的口径缺口，其中 3 条（激活未拦截、量化回退不全、verify 口径错）建议在放开任何配置前修掉。**

---

## 1. 审查基线（本报告所有行号以此快照为准）

### 1.1 源码 / 补丁 / 脚本

| 文件 | md5 | mtime | 字节/行 |
|---|---|---|---|
| `qwen4_moe_decode.py` | `c625c0676ea4fe43d0335c9d9edfdfcf` | 2026-12-08 02:56:43 | 9056 / 262 |
| `qwen4_moe_triton.py` | `a11cd5bbfea416732511ee48cad1efcc` | 2026-12-08 02:52:14 | 3789 / 104 |
| `patches/apply_decode_fast.py` | `4ef68de1c36ada3283b6b4826ad2463d` | 2026-12-08 02:07:32 | 1403 / 34 |
| `test_triton_moe.py` | `68574a6b6aeac51d9d8dfd7e77ffc9b5` | — | — |
| `bench2.py` | `482819ab00eecd52d9ccea2810558398` | 2026-12-08 02:56:44 | 1314 / 39 |
| `serve_vllm.sh` | `4b1f4aa5e47e74aee6baf9dd8fe0842d` | 2026-12-07 23:27:19 | 621 |
| `restart18.sh` / `restart19.sh` / `run20.sh` / `run21.sh` | `7cf3057a…` / `18309679…` / `ee571975…` / `05478f09…` | 02:12 / 02:33 / 02:55 / 02:56 | — |

> 截至 2026-12-08 03:11:46 复核，上述三个核心文件 md5 与审查开始时一致（审查期间无并发修改）。若你继续改动，请对照新 md5 重新定位行号。

### 1.2 注入目标与备份

| 文件 | md5 | 字节 |
|---|---|---|
| `venv310/.../vllm_fl/ops/fused_moe/fused_moe_utils.py`（已注入） | `3fcca274ea580129dc2ea3de96deaf76` | 25554 |
| `…/fused_moe/.orig_fast/fused_moe_utils.py`（备份） | `20ad7074aaf0a449e873d6ab1131c049` | 25051 |

`diff -u` 结论：差异**仅**为 11 行 hook（`fused_moe_utils.py:371-381`），无附带修改；MARK `# QWEN4_FAST_MOE_DECODE_HOOK` 唯一存在。

### 1.3 运行态读数（来自日志与统计文件，非推断）

- `logs/fast_moe_stats_r0.txt`：`hit=7565`，`fallback_cond=240`，`error=0`，`tokens_hit=7605`，`triton=7565` → 命中全部走 triton 分支，无计算异常。
- `logs/fast_moe_err_r0.log`：verify 6 条（nt=2），`max_abs` `3.05e-05 ~ 1.22e-04`，`rel` `3.58e-04 ~ 8.84e-04`，`ref_absmax` `4.40e-02 ~ 1.79e-01`。
- 启动参数（serve19/serve22 日志）：`tensor_parallel_size=2`、`dtype=float16`、`quantization=None`、`enforce_eager=True`、`enable_chunked_prefill=True`；`compilation_config.mode=NONE`、`cudagraph_mode=NONE`。
- 版本：torch `2.10.0+das.opt1.dtk2604…`、triton `3.6.0+das185.dtk2604…`、vllm `0.32.0+flagos`、vllm-plugin-fl `0.5.0.dev0+g4856534…`、flag_gems `5.4.0`。

---

## 2. 结论统计

| 级别 | 数量 | 含义 |
|---|---|---|
| P0 | **0** | 当前配置下必然出错/崩溃的路径——未发现 |
| P1 | **7** | 换配置/换场景会静默算错，或验证机制本身失效（当前未触发） |
| P2 | **21** | 防御性、可观测性、性能与工程 hygiene |

定级原则：当前模型配置已确认的事实（`quantization=None`、`hidden_act=silu`、EP=1 无 `expert_map`、无专家 bias、无 clamp、eager）作为"不触发"依据；仅在其他配置/场景下暴露的问题不抬为 P0。

---

## 3. P1 逐条（7 条）

### R1 [P1] Triton 分支不校验激活类型，kernel 硬编码 SiLU

- **文件:行号**：`qwen4_moe_decode.py:157`（算出 `act_name`）、`:164-179`（triton 分支，全程未用 `act_name`）、`:194-199`（激活判断只在兜底分支）；`qwen4_moe_triton.py:42`。
- **问题**：`_gate_up_kernel` 写死 `g = acc_g / (1 + exp(-acc_g))`（即 SiLU）。若配置为 GELU / ReLU2 / SwiGLU-OAI / SITU 等，triton 分支会**静默按 SiLU 算错**，也不会落到 `:199` 的 `NotImplementedError`。
- **影响**：换模型/换激活即出错误结果，且 `error` 计数为 0，无任何告警。当前 `config.json: hidden_act="silu"` 不触发。
- **修复建议**：triton 分支入口加白名单——`act_name not in ("silu","swish","SiLU")` 时计 `fallback_cond` 并 `return False`，落到兜底/原路径。
- **验证方法**：单测构造 `activation=MoEActivation.GELU`，断言 `try_decode(...) is False`。

### R2 [P1] 量化回退条件不完整（漏 int8-w8a16 / int4 标志与量化 scale）

- **文件:行号**：`qwen4_moe_decode.py:132-140`（对照原路径 `fused_moe_utils.py:428-431`、`:460-463`、`:568-571`）。
- **问题**：只查 `quant_config.quant_dtype` 与 `weight_quant_dtype`；未查 `use_fp8_w8a8 / use_int8_w8a8 / use_int8_w8a16 / use_int4_w4a16`，也未查 `a1q_scale / a2_scale / w1_scale / w2_scale`。原路径这些标志全部参与分支选择，`use_int8_w8a16 / use_int4_w4a16` 下激活在进入 fused_experts 前已量化。
- **影响**：某配置 `quant_dtype` 为 None 但走 int8/int4 或带 scale 时，快路径把量化张量当 FP16 直算，数值错且不回退。当前 `quantization=None` 不触发。
- **修复建议**：回退条件补齐 4 个量化布尔标志 + 4 个 scale 非 None 判断，任一非默认即 `return False`。
- **验证方法**：配置桩（`use_int8_w8a16=True`）断言回退；静态逐条对照原路径分支条件。

### R3 [P1] `_verify` 参考口径在 `expert_map≠None` 时是错的，且两分支传参不一致

- **文件:行号**：`qwen4_moe_decode.py:250-262`（`_verify`）、`:168`（triton 分支传映射后 `ids`）、`:211`（兜底分支传原始 `topk_ids`）。
- **问题**：
  1. `:256-257` 调 `fused_experts(x, w1, w2, tw, ti, ...)` **未传 `expert_map`**（该函数默认 `expert_map=None`，`vllm_fl/ops/fused_moe/fused_moe.py:273`）。快路径用的是映射后的**本地** id，参考实现却把本地 id 当**全局** id 取专家 —— 两边口径不同，参考值本身是错的。
  2. 两条分支传的 id 口径还不同（映射后 vs 原始）。
  3. `global_num_experts=w1.shape[0]`（`:257`）在 EP 切分下是本地专家数，不是全局数。
- **影响**：EP 场景下 verify 会把错判成对、或把对判成错，验证彻底失去兜底意义。当前 EP=1、`expert_map=None`，参考口径恰好正确，日志 6 条 verify 有效。
- **修复建议**：`_verify` 增加 `expert_map` 形参并透传；两分支统一传**全局原始** `topk_ids` + `expert_map`；`global_num_experts` 由调用方传入。
- **验证方法**：构造非恒等 `expert_map`（如把全局号重排到本地号），比较快路径与带 map 的参考实现。

### R4 [P1] 热路径 D2H 同步 / 全流同步，无 CUDA Graph capture 守卫（当前仅靠 `--enforce-eager` 兜着）

- **文件:行号**：`qwen4_moe_decode.py:149`（`bool((ids<0).any())`）、`:259`/`:261`（4 次 `.item()`）、`:81`（`torch.cuda.synchronize()`）；启动脚本 `serve_vllm.sh:13`、`restart18.sh:16`、`restart19.sh:17`、`run20.sh:18`、`run21.sh:18`。
- **问题**：这些同步点前**没有** `torch.cuda.is_current_stream_capturing()` 判断。当前安全只是因为五个脚本都带 `--enforce-eager`，日志确认 `mode=NONE`、`cudagraph_mode=NONE`、"Cudagraph is disabled under eager mode" —— 一旦有人去掉该 flag（或开 compile/cudagraph），capture 期出现 `.any()/.item()/synchronize()` 会直接导致 capture 失败或图内语义错误。
- **影响**：这是"配置即安全性"的隐患，不写进代码就会在某次启动脚本改动后炸掉；eager 下每条也仍是白白的同步开销（`:149` 在 `expert_map≠None` 时每层每 call 一次）。
- **修复建议**：(a) 同步点前加 capture 守卫（capture 期 `return False` 或跳过 verify/prof）；(b) 模块 docstring 与启动脚本注释显式写"快路径仅支持 eager"；(c) `expert_map` 的 `<0` 判断尽量移到 host 可预判的分支（例如 EP 场景直接回退，见 P2-5）。
- **验证方法**：测试环境去掉 `--enforce-eager` 做一次 capture 冒烟；静态检查 capture 路径无 D2H 算子。

### R5 [P1] kernel 侧对 `x / out / topk_weights` 无 stride 与连续性校验，末维 stride 硬编码为 1

- **文件:行号**：`qwen4_moe_triton.py:36`（x 地址 `X + t*stride_xm + offs_h`）、`:62`（`TOPKW + t*TOPK + k`）、`:71`（`OUT + t*H + offs_h`）、`:88-103`（只对 `ids` 做了 `.contiguous()`，`x/out/topk_weights` 原样传入）。
- **问题**：两个 kernel 都没接收末维 stride，`out`/`topk_weights` 连行 stride 参数都没有；`moe_decode` 内无 `is_contiguous()` / `stride(-1)==1` 断言。对照参考实现 `vllm_fl/ops/fused_moe/fused_moe.py:74-76` 是有显式 assert 的。
- **影响**：一旦传入切片/转置/expand 出来的视图，kernel 不报错、按错误地址读写，**静默错值**，还可能越界读到脏显存。
- **当前是否触发**：**不触发**。`qwen4_moe_decode.py:158` 对 `hidden_states` 做了 `.contiguous()`；`output` 在现网调用链上是连续的（`modular_kernel.py:1137-1138` 的 `_resize_cache` 是 `flatten()[:n].view(...)` 前缀切片，`utils.py:305-311`；别名路径 `modular_kernel.py:1303-1320` 要求 `output_alias.is_contiguous()`）。属契约未固化。
- **修复建议**：`moe_decode` 入口 `assert` 三者连续且 `stride(-1)==1`，不满足则 `.contiguous()` 或抛错由封装层回退；若要支持非连续，补 `stride_xh/stride_wk/stride_oh` 参数。
- **验证方法**：用例 4（见 §6）——非连续 x/w1/w2/out/topk_weights，期望显式报错或结果与连续版一致，不得静默出脏值。

### R6 [P1] expert id 只防了负数、未防上界，`e >= E` 时越界读权重

- **文件:行号**：`qwen4_moe_triton.py:23`、`:61`（取 e）、`:30`、`:63`（算地址）；封装层 `qwen4_moe_decode.py:147-151` 只查 `<0`。
- **问题**：`W1 + e*stride_we` / `W2 + e*stride_oe` 之前没有 `0 <= e < E` 的 mask 或断言。
- **影响**：`expert_map` 配错、或 router 产出越界本地号时，越界读邻接显存并参与 GEMM —— 轻则输出异常难定位，重则触发显存保护直接崩服务（对比"算错"，崩进程的代价高一个量级）。
- **修复建议**：封装层补 `ids >= E_local` 判定并回退；kernel 侧可 `tl.where` 钳位 + 屏蔽贡献。注意：入口若用 `ids.max()` 做断言，会引入一次同步（与 R4 冲突），建议放在 warmup/校验路径只查一次。
- **验证方法**：用例 8 的负例——`topk_ids` 含 `E_local`，期望回退或断言失败，而不是产出脏值。

### R7 [P1] `expert_map` 分支：`topk_ids` 本身含 `-1` 时负索引回绕，`<0` 检查漏过

- **文件:行号**：`qwen4_moe_decode.py:148`（`ids = expert_map.to(torch.int64)[topk_ids.to(torch.int64)]`）、`:149`（`bool((ids < 0).any())`）。
- **问题**：PyTorch 高级索引里负索引会回绕。若 `topk_ids` 中出现 `-1`（部分 EP/填充实现用 `-1` 标记无效专家），`expert_map[-1]` 取到最后一行的**合法**本地专家号，`:149` 的 `<0` 检查因此漏过，后续按错误专家取值。
- **边界说明（已复核，避免误判）**：标准 EP 路径下 `topk_ids` 是全局 `0..E-1`，映射结果是 `-1` 时 `:149` 会**正确拦下并回退**，这条不是当前主路径的 bug；本条只针对"输入 `topk_ids` 自身含 `-1`"的情形。触发条件窄，但一旦触发是静默选错专家，且修复只需一行前置检查。
- **修复建议**：索引**前**先查 `bool((topk_ids < 0).any())`（顺手查 `topk_ids >= global_num_experts`），命中即回退；映射后再查一次 `<0` 兜底。
- **验证方法**：用例 2——`topk_ids` 含 `-1` + 恒等 `expert_map`，断言回退而非进 kernel。

---

## 4. P2 清单（21 条）

### 4.1 输入契约与边界

| 编号 | 文件:行号 | 问题 | 修复建议 | 验证方法 |
|---|---|---|---|---|
| P2-1 | `qwen4_moe_triton.py:85-91`、`:31`、`:87`；`qwen4_moe_decode.py:160` | 未校验 `w1.shape[1]` 为偶数（奇数时 `I=shape[1]//2` 截断、`:31` 的 up 段偏移错位）；未校验 `w2.shape[2]==I`、`w1.shape[2]==H`、`topk_weights.shape==topk_ids.shape`；未拦非 FP16 dtype | `moe_decode` 入口补一组 assert，失败抛清晰异常由封装层回退 | 用例 7（`w1.shape[1]=513`） |
| P2-2 | `qwen4_moe_decode.py:166`、`:212` | 交 kernel 前未断言 `output.is_contiguous()` / `shape==(nt,h_dim)` / dtype；兜底分支的 `output.copy_(out.view_as(output))` 掩盖了布局问题，triton 分支没有这层保护 | 进 triton 分支前统一断言，不满足则回退 | 非连续 view 入参桩用例 |
| P2-3 | `qwen4_moe_triton.py:86`、`:91`、`:92`、`:98` | T=0 / K=1 / I 不整除块 / 非 FP16 在 kernel 层无自防护（现由封装层 `:121` 拦住 T=0，K=1 从未测过） | 入口显式断言/回退；补 K=1、I=200、H=2000 用例 | 用例 5、6、10、12 |
| P2-4 | `qwen4_moe_triton.py:42` | SiLU 在 fp32 下算，`acc_g < -87.3` 时 `exp` 溢出为 inf（`x/inf=0`，不产生 NaN，仅极端情况依赖 OCML 行为）。**公式已逐字核对：`acc_g/(1+exp(-acc_g))` 即 SiLU，gate 因子没有漏乘** | 可加 `tl.where(acc_g<-20,-20,acc_g)` 截断，不改精度 | 用例 13（真实权重下记录 gate 通道 min） |

### 4.2 集成与降级

| 编号 | 文件:行号 | 问题 | 修复建议 | 验证方法 |
|---|---|---|---|---|
| P2-5 | `qwen4_moe_decode.py:147-151` | **设计限制**：开 `--enable-expert-parallel`（EP>1）后，一个 token 的 top-8 几乎必然跨越两个 rank（EP=2 时 8 个专家全部落在本 rank 的概率约 0.4%），`(ids<0).any()` 会让**整批**回退，快路径实际失效 | 若要在 EP 下生效，需改成"对 -1 的 (token,slot) 置零贡献"而非整批回退；否则在 docstring 明确"仅支持 EP=1" | 构造 EP=2 的 `expert_map`，观察 `fallback_cond` |
| P2-6 | `qwen4_moe_decode.py:132-140`；对照 `fused_moe_utils.py:401-403`、`:440-441`、`:472-473` | 未检查 `self.w1_bias / w2_bias / activation_config.clamp_limit`，原路径三个分支都会传。已核实当前模型不触发（权重索引里专家 bias key 数为 0，`config.json` 无 clamp 字段） | 入口加 `bias/clamp 非 None 即回退` | 静态对照；桩配置断言回退 |
| P2-7 | `qwen4_moe_decode.py:3-5`（docstring）、`:121`（唯一门槛） | docstring 写"prefill 保留 stock 路径"，实际门槛只有 `nt <= _MAX_TOKENS`；`enable_chunked_prefill=True` 下 ≤4 token 的 prefill 批次也会命中。数值上没错，但与设计说明不符，且小 prefill 走 gather 的收益未评估 | 要么从上层传 prefill 标志，要么改 docstring 说明"小批次 prefill 也命中" | 抓一次 chunked prefill 的 `hit` 计数变化 |
| P2-8 | `qwen4_moe_decode.py:196-199` | `F.gelu(..., approximate="tanh")` 对应 `gelu_tanh`，与精确 `GELU(erf)` 有细微差；其余激活抛 `NotImplementedError` 由 `:227` 外层接住回退（可接受），但回退计数里看不出是哪种激活 | 按枚举精确匹配近似模式；回退原因记激活名 | 静态 + 单测 |
| P2-9 | `patches/apply_decode_fast.py:16-17`；`qwen4_moe_decode.py:180-183`、`:227-244` | 双层 `except Exception: pass`，补丁层连"快路径整体没加载"都不留痕；且 `_ERR_PRINTED < 3` 之后所有异常不再落盘（共用一个全局计数）。hook import 失败的表现与"env 关闭"完全一样 | 补丁层首次失败写一条 host 日志；异常计数与"已打印条数"分开；按错误类型采样 | 人为制造 import 失败，确认有日志 |
| P2-10 | `patches/apply_decode_fast.py:10-12` | 每次 `apply()` 都做 `sys.path` 成员扫描 + `insert(0,…)`；模块名 `qwen4_moe_decode` 较通用，`insert(0)` 优先于 site-packages，有同名遮蔽风险（首次 import 后走 `sys.modules` 缓存，热路径开销很小） | worker 启动时预 import 一次；模块改唯一名 | 静态 |
| P2-11 | `qwen4_moe_decode.py:22`、`:35-38` | `_USE_TRITON/_ENABLED/_MAX_TOKENS/_VERIFY/_PROF` 都是 import 时快照，改 env 必须重启；`QWEN4_MOE_FAST=0` 时 `:118-119` 直接 return，连 stats 都不写，无法确认 hook 是否已加载 | 启动日志打印开关快照；关闭时也留一行 | 重启前后对比 stats 文件 |
| P2-12 | `qwen4_moe_triton.py:91`；`qwen4_moe_decode.py:187` | 每次调用新建 `[T*K,I]` 的 `inter`；兜底分支 `expand().reshape()` 会物化 `[T,K,H]` | 复用 `workspace13/workspace2`（`fused_moe_utils.py:533-538`）或按 shape 缓存 scratch | 显存分配 profile |

### 4.3 可观测性

| 编号 | 文件:行号 | 问题 | 修复建议 | 验证方法 |
|---|---|---|---|---|
| P2-13 | `qwen4_moe_decode.py:247`、`:253-254` | `_VERIFY_N >= 3` 后进程内**永久**关闭校验，后续换批/换 shape 不再有参考比对 | 改采样率或按 shape 去重校验 | 改配置后重启观察 |
| P2-14 | `qwen4_moe_decode.py:118-119`、`:129-131`、`:136-137`、`:139-140` | 这几处 `fallback_cond += 1` 后直接 return，未 `_dump_stats()`，且不带原因字段；`:118` 连计数都没有。事后无法区分是 arwoi / 量化 / LoRA / 关闭 哪一类挡掉的 | 统一 `_fallback(reason)` 收口：计数 + 原因 + 节流刷盘 | 逐个触发条件看 stats 字段 |
| P2-15 | `qwen4_moe_decode.py:30-32`、`:65-67` | `_RANK` 取 `LOCAL_RANK`→`RANK`→`"0"`；`logs/` 下只有 `_r0`、无任何 `_r1`；r0 err 日志里 `#1/#2/#3` 出现两组重复，提示两个进程可能解析到同一 rank 标签、写同一文件互相覆盖；stats 用 `"w"` 截断写 | 文件名带 `pid`；确认 worker 内 `LOCAL_RANK` 已注入；stats 改追加 | 起服务后看是否出现 `_r1` 且内容独立 |
| P2-16 | `qwen4_moe_decode.py:31-32`；`restart19.sh:7`、`run20.sh:7,26-28`、`run21.sh:7` | 代码写 `fast_moe_*_r{rank}`，部分脚本清理/`cat` 的是无后缀旧名，导致旧文件残留或读不到当前文件（实际产物是 `fast_moe_err_r0.log` / `fast_moe_stats_r0.txt`） | 脚本统一按 `fast_moe_*_r*.{log,txt}` 通配 | 跑一次 restart 后看 `ls logs/fast_moe*` |
| P2-17 | `restart18.sh:11`；`qwen4_moe_decode.py:38` | `export QWEN4_PROF=1` 与代码读的 `QWEN4_MOE_PROF` 不匹配，该次启动 prof 实际未生效（restart19/run20/run21 已改对） | 删掉或改名 | 静态 |

### 4.4 kernel 性能（均为"待实机确认"，本次只读未跑）

| 编号 | 文件:行号 | 问题 | 修复建议 | 验证方法 |
|---|---|---|---|---|
| P2-18 | `qwen4_moe_triton.py:25-26`、`:81-83`、`:96`、`:102` | gfx936 `warp_size=64`（读远端 Triton AMD 后端确认：`backends/amd/compiler.py:80` `warp_size = 32 if gfx_major>=10 else 64`；`:392` 工作组大小 = `num_warps*warp_size`）。`num_warps=4` = 256 lane = 4 个 wavefront，**未被误用**，源码也无 32-lane 硬编码；但 `BLOCK_N=32` 在 64-lane wave 上只有半波有效，n 维利用率约 50% | 试 `BLOCK_N=64`（I=256 → 4 个 n 块）配 `num_warps=4`；寄存器紧张则降 `num_warps=2` | micro-bench 对比两配置 ms 与 vgpr（复用 `moe_bench2.py` 计时框架） |
| P2-19 | `qwen4_moe_triton.py:92-97`、`:98-103` | 两次 kernel launch 未融合（中间隔着 SiLU-mul，不能简单合并）；launch 占 0.14ms 的比例**未实测**，不能下结论 | 用事件埋点分别量 host launch gap 与 device kernel 时长 | `torch.cuda.Event` 包住两次 launch（参照 `qwen4_moe_decode.py:72-95`） |
| P2-20 | `qwen4_moe_triton.py:37-38`、`:68` | gate_up 每轮 32×128 双 FP32 tile、down 128×128 tile，256 lane 下粗估 64–96 vgpr/lane，偏紧；LDS 用量静态无法确定 | 读编译产物：`triton.compile(...).metadata` / `kernel.asm` 查 vgpr、LDS、spill；有 spill 就调小 `BLOCK_H`/`BLOCK_N` | 允许 GPU 编译的时段做，不跑推理 |
| P2-21 | `qwen4_moe_triton.py:33-36`、`:64-67` | 读放大量化：T=1/K=8 下 x 被 gate_up 重读 8 次（≈32KB）、INTER 被 down 重读 16 次（≈64KB）；对照权重流量 w1≈16MB、w2≈8MB，占比 <0.1% | **暂不处理**；若放开 T 上限再优化 | 静态估算（已给数） |

---

## 5. 审查清单逐项对照

| # | 清单项 | 结论 | 位置 |
|---|---|---|---|
| 1 | top-k 权重是否只乘一次 | **是**。triton：`triton.py:69` 只在 down 输出侧乘 `wk`，gate/up kernel 不碰权重；兜底：`decode.py:208-209` 仅降维前乘一次 | — |
| 2 | 输出是否 TP 局部部分和 | **是**。两条路径只对 top-k 维归约（`decode.py:209`；`triton.py:60-71`），源码无集合通信算子 | — |
| 3 | `apply_router_weight_on_input` / 非 silu / 量化回退 | arwoi **正确回退**（`decode.py:129-131`）；非 silu **未拦截**（R1）；量化**不全**（R2） | R1、R2 |
| 4 | `expert_map` None / 含 -1 | None **直通且无同步**（`decode.py:152-154`）；含 -1 主路径**正确回退**（`:149-151`），但 `topk_ids` 自身含 -1 会回绕（R7），EP>1 时整批失效（P2-5） | R7、P2-5 |
| 5 | ids dtype / OOB / 空 token / MAX_TOKENS / 奇数 I / 非连续 / stride | dtype 兼容（`triton.py:88-90`）；空 token、超批量、非 FP16 **均回退**（`decode.py:120-128`）；OOB 上界**无防护**（R6）；奇数 I **无校验**（P2-1）；非连续/stride **无校验**（R5） | R5、R6、P2-1 |
| 6 | 热路径同步与 IO | 残留 3 类同步（R4）；`_dump_stats` 30s 节流写盘、`_log_err` 仅前 3 条、`_dump_prof` 攒 400 事件才 `synchronize()` —— 均有条件触发，代价可接受但未见 capture 守卫 | R4、P2-9、P2-14 |
| 7 | Triton kernel mask / 归约 / 精度 / 块选择 / wave64 | mask 三类越界**全覆盖**（`other=0.0`）；`tl.sum(axis=1)` 归约轴**正确**；**全程 fp32 累加**；`num_warps=4`=256 lane **未被误用**，但 `BLOCK_N=32` 半波空闲；spill 待编译产物 | P2-18、P2-20 |
| 8 | 注入点是否影响 prefill/大 batch | `nt>4` 全部回退（`decode.py:121`），大 batch 不受影响；≤4 token 的 chunked prefill 会命中（P2-7）；`apply()` 提前 return **未漏**必要动作（三条原分支只是把结果 `copy_` 进 `output`，无额外副作用；workspace 仅 npu 分支用） | P2-7 |
| 9 | 异常被吞的风险 | 存在，双层吞 + 前 3 条后静默（P2-9） | P2-9 |
| 10 | env 关闭后能否完全回到原路径 | **能**（`decode.py:118-119` 返回 False → hook 落空 → 走原分支，不写任何张量）；但开关是 import 时快照，需重启（P2-11） | P2-11 |
| 11 | 数值验证是否覆盖真实 TP2 权重 + 真实 decode 输入 + expert_map + 共享专家 | 真实权重/真实输入**部分覆盖**（r0 日志 6 条 nt=2 verify）；`expert_map` **口径错**（R3）；共享专家**不走本 kernel**（已确认，见 §8-11） | R3、§6 |
| 12 | 可复现性 | 版本/校验和/冻结依赖**已有**；但新代码全 untracked、无补丁顺序脚本、checkpoint 外部软链未登记、serve22 无对应脚本 | §7 |

---

## 6. 测试覆盖缺口（`test_triton_moe.py:7-16` 现状：仅随机权重 + `expert_map=None` + int32 ids + 全连续 + T∈{1,4} + I∈{256,512} + K=8 + 只比最终输出）

按优先级排列，每条都可直接扩成参数组：

1. **真实 TP2 布局 + 真实 decode 输入**：`w1[E_local,512,2048]`、`w2[E_local,2048,256]` FP16，x 取一层真实 `hidden_states[T,2048]`（T=1、T=4），tw/ti 取真实 router 输出；期望 `max_abs` 与既有 3.05e-05 同量级，并记录 `ref_absmax`。
2. **`expert_map` 两形态**：(a) 含 -1 占位（含 `topk_ids` 自身为 -1 的情形）→ 期望**回退**、kernel 不被调用；(b) `expert_map=arange` → 与 `fused_experts(..., expert_map=em)` 对齐。
3. **ids dtype 矩阵**：同一组逻辑 id 以 int32 / int64 各传一次，输出逐元素一致（验证 `:89-90` 转换无截断）。
4. **非连续张量**：x（`randn(T,2,H)[:,0,:]`）、w1/w2（transpose 后 view）、out（大 buffer 取 slice）、topk_weights（gather/view）→ 期望显式报错或与连续版一致，**不得静默出脏值**。
5. **T=0**：`x[0,2048]`、`tw/ti[0,K]` → 期望封装层回退；直调 kernel 时记录 grid=0 的实际行为并补断言。
6. **T>4**：T=8/16 → 期望封装层按 `_MAX_TOKENS=4` 回退；同时直调 kernel 验证大 T 数值正确（为将来放开上限留证）。
7. **奇数 `w1.shape[1]`**：`w1.shape[1]=513` → 期望清晰报错，而不是按 256 错位切 gate/up。
8. **E 与 `global_num_experts` 不一致**：`E_local=128` + `global_num_experts=256`，覆盖"全局号→本地号"映射；再补一组 ids 含越界本地号（`=E_local`）的**负例**。
9. **`topk_weights` dtype**：FP32 / FP16 各一次 + 含 0 行、含负值行 → 输出一致（验证 `:62` 的 `.to(tl.float32)` 路径）。
10. **K=1 与 K=8**：两个 TOPK 各一组，与参考对齐。
11. **中间量逐步对齐**：导出 `acc_g`、`acc_u`、`silu*up` 后的 INTER，与参考的 gate/up/`F.silu(gate)*up` 逐元素比 —— 当前只比最终 out，误差来源无法定位。
12. **尾块形状**：I=200（不被 32/128 整除）、H=2000（不被 128 整除）→ 验 mask 尾块无 OOB、无脏值累加。
13. **真实权重幅度下的数值稳健性**：非 `randn×0.02`，记录 gate/intermediate 的 min/max，确认无 exp 溢出、无极端激活。

---

## 7. 最小可重建清单

**已具备**：`tools/install_stack.sh`（版本钉死 + 离线 wheel 校验）、`requirements-frozen.txt`（3.3KB，含 torch/triton/vllm/vllm-plugin-fl/flag_gems/flagtree/flash_attn 版本）、`WHEEL_SHA256SUMS.txt`（7 个 vendor wheel）、`wheels/vendor/*.whl`、前三套补丁已入 git + `vendor_patches/` 快照、`venv310` 内 `.orig_fp16/.orig_hygon/.orig_compat/.orig_fast` 四个备份目录。

**缺口（按影响排序）**：

1. **新代码全未纳入版本管理**：`git status --short` 显示 `qwen4_moe_decode.py`、`qwen4_moe_triton.py`、`patches/apply_decode_fast.py`、`serve_vllm.sh`、`restart18/19.sh`、`run20/21.sh`、`bench2.py`、`test_triton_moe.py`、`moe_bench*.py` 等全部 untracked；venv310 被 `.gitignore` 忽略，注入后的 site-packages 只能靠备份 + 补丁重建。
2. **没有"补丁应用顺序"的可执行记录**：`install_stack.sh` 只装 wheel、不调 patch；四套补丁（fp16 → hygon → compat → decode_fast）的顺序与每步前后 md5 只存在于操作记忆。`install-stack.log` 是解压清单噪音，不含 pip 命令行与补丁时间线。
3. **checkpoint 外部依赖未登记**：`model_qwen4_exp/model-0000{1..33}.safetensors` 全是指向 `/public/home/acsi8ole6t/SothisAI/model/Aihub/Qwen4-35B-A3B/main/Qwen4-35B-A3B/` 的软链；共享路径、checkpoint 版本、`config.json` 改写说明均未进仓库（该目录被 `.gitignore` 忽略）。
4. **运行态 env 无单一留档**：当前在跑的 serve22 没有对应 `run22.sh`；5 个 `QWEN4_MOE_*` 开关散落在各脚本里，无权威启动清单。
5. **旧环境并存**：`venv/` 与 `venv310/` 同时存在，旧 venv 未标废弃。

**建议动作**：① 上述文件 `git add` 提交并把 `.orig_*` 的 md5 登记进仓库；② 新增 `tools/apply_all_patches.sh`（固定顺序、每步打印前后 md5、幂等校验）；③ 仓库文档记录 checkpoint 源路径/版本/config 改写点；④ 固化一份权威 serve 脚本（含全部 `QWEN4_MOE_*` 默认值与 `--enforce-eager` 约束），其余脚本从它派生；⑤ 补一份 `BUILD.md`，与 §1.1/§1.2 的快照对账。

---

## 8. 已确认无问题（核对过、排除嫌疑）

1. **top-k 权重只乘一次**：`triton.py:69`（down 输出侧 `* wk`）、`decode.py:208-209`（降维前乘一次）；gate/up kernel 不碰权重。
2. **输出是 TP 局部部分和**：两条路径都只对 top-k 维归约，无 allreduce，符合模块契约。
3. **`apply_router_weight_on_input=True` 正确回退**：`decode.py:129-131`。
4. **LoRA 检查与原路径一致**：`decode.py:138-140` vs `fused_moe_utils.py:384/412/447`。
5. **空 token / 超批量 / 非 FP16 / 非 2D 回退**：`decode.py:120-128`。
6. **topk_ids int32/int64 兼容**：`triton.py:88-90`；兜底 `index_select` 也接受两类整型。
7. **`expert_map=None` 直通无同步**：`decode.py:152-154`。
8. **mask 与越界读全覆盖**：gate_up `:26/:35/:37-38/:44`，down `:57/:66/:67/:68/:71`，越界位均 `other=0.0`；三类越界（`offs_n>=I`、`offs_h>=H`、`offs_i>=I`）无遗漏。唯一未屏蔽的是专家维 `e`（R6）。
9. **`tl.sum` 归约轴正确**：`wg[BLOCK_N,BLOCK_H] × x[BLOCK_H]` → `axis=1` → `[BLOCK_N]`；`w[BLOCK_H,BLOCK_I] × inter[BLOCK_I]` → `axis=1` → `[BLOCK_H]`。
10. **全程 fp32 累加**：`acc_g/acc_u/acc` 均 `tl.zeros(..., tl.float32)`（`:27-28`、`:58`），载入先 `.to(tl.float32)`，仅在写回前转 fp16；未发现 fp16 累加点。SiLU 公式核对无误（`acc_g/(1+exp(-acc_g))` = SiLU）。
11. **共享专家不走本 kernel（明确结论）**：权重命名独立（`mlp.shared_expert.*` + `mlp.shared_expert_gate.weight` vs routed 的 `mlp.experts.gate_up_proj/down_proj`）；架构上由 `SharedExperts` 在 routed experts 之外单独调用（`modular_kernel.py:1157-1167`）。`w1.shape[0] = 256 = global_num_experts`，**不含共享专家**；`config.json: num_experts=256, num_experts_per_tok=8, shared_expert_intermediate_size=512` 一致。
12. **权重布局与 gate/up 行序正确**：`w1[E,2I,H]` 前 I 行 gate、后 I 行 up（`decode.py:192-193`；`triton.py:31` 的 `base_u = base_g + I*stride_wn`），未反。
13. **`num_warps` 语义未被误用**：源码无 32-lane 硬编码、无 warp 原语；gfx936 `warp_size=64`，`num_warps=4` = 256 lane。
14. **注入补丁幂等、diff 干净**：`patches/apply_decode_fast.py:21-25`（含 MARK 即退出，备份仅首次复制）；远端 `diff -u` 仅 11 行 hook；`py_compile` 三个文件通过。
15. **env 关闭可完全回原路径**：`decode.py:118-119` 返回 False，不写任何张量；hook 落空后走原分支。
16. **`bench2.py` 无集成风险**：纯 OpenAI-compatible 流式客户端，不在服务内做算子假设。

---

## 9. 附：审查过程与限制

- 本报告由两条并行只读审查（kernel 层 / 集成与运行态层）交叉核对后合并；冲突项（`expert_map` 回绕是否影响主路径）已回代码逐行复核，结论见 R7 的"边界说明"。
- 两路原始分报告保留在远端：`REVIEW_kernel.md`（md5 `af2bde45b486aceba5c4ff245afba983`）、`REVIEW_integration.md`（md5 `169cc936a306c76c003c6c53a8e2edc4`），含更细的推导与命令记录。
- 未执行任何 GPU 算子或服务操作。凡标注"待实机确认"的数值/耗时/寄存器结论，需在允许占用 GPU 的时段按各条给出的方法复测；`prof_sections.txt` 记录的是 mlp/attention 分段（mlp 单层 0.47–0.65ms），**不含**本 Triton kernel 的单独分段，不能作为其性能依据。
- 上游既有实测（`max_abs=3.05e-05`、`0.14ms vs 1.37ms`、旧路径单层 14ms、silu 5ms）按事实引用，本次未复跑。
