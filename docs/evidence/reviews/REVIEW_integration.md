# 集成与运行态审查

- 审查对象：远端海光 BW1000（gfx936）双卡 vLLM FP16 推理适配项目 —— decode MoE 快路径、注入补丁、运行态可复现性。
- 审查方式：只读静态审查（`cat/sed/grep/md5sum/stat/ls/diff/git/pip list/py_compile`），未加载 GPU、未 import vllm_fl、未执行任何 `bench*.py`/`test_*.py`，未重启或 kill 进程。
- 审查时刻：2026-12-08 03:05–03:09（CST，UTC+8）；远端时间基线 `date` 返回 2026-12-08 03:00:03 CST。
- 审查范围：`qwen4_moe_decode.py`、`patches/apply_decode_fast.py`、`bench2.py`、启动/重启脚本、`logs/`、已注入文件与其备份；不含 `qwen4_moe_triton.py` 内部 kernel 数学（另案审查），仅做契约层核对。

## 一、快照信息

### 1.1 源码 / 补丁 / 脚本（md5sum + stat）

| 文件 | md5 | mtime | 字节 |
|---|---|---|---|
| `qwen4_moe_decode.py` | `c625c0676ea4fe43d0335c9d9edfdfcf` | 2026-12-08 02:56:43 +0800 | 9056（262 行） |
| `qwen4_moe_triton.py` | `a11cd5bbfea416732511ee48cad1efcc` | 2026-12-08 02:52:14 +0800 | 3789（104 行） |
| `patches/apply_decode_fast.py` | `4ef68de1c36ada3283b6b4826ad2463d` | 2026-12-08 02:07:32 +0800 | 1403（34 行） |
| `bench2.py` | `482819ab00eecd52d9ccea2810558398` | 2026-12-08 02:56:44 +0800 | 1314（39 行） |
| `serve_vllm.sh` | `4b1f4aa5e47e74aee6baf9dd8fe0842d` | 2026-12-07 23:27:19 +0800 | 621 |
| `restart18.sh` | `7cf3057a7fe9d25cd1e9fb5074d24712` | 2026-12-08 02:12:37 +0800 | 883 |
| `restart19.sh` | `18309679b3791226306726ad483c56ad` | 2026-12-08 02:33:59 +0800 | 831 |
| `run20.sh` | `ee571975103c9989f3e7a567bad7d5e4` | 2026-12-08 02:55:17 +0800 | 1129 |
| `run21.sh` | `05478f0946552881df6e521e7fe2c411` | 2026-12-08 02:56:48 +0800 | 871 |

### 1.2 已注入目标文件与备份

| 文件 | md5 | mtime | 字节 |
|---|---|---|---|
| `venv310/lib/python3.10/site-packages/vllm_fl/ops/fused_moe/fused_moe_utils.py`（注入后） | `3fcca274ea580129dc2ea3de96deaf76` | 2026-12-08 02:12:46 +0800 | 25554 |
| `…/fused_moe/.orig_fast/fused_moe_utils.py`（备份） | `20ad7074aaf0a449e873d6ab1131c049` | 2026-12-07 20:50:03 +0800 | 25051 |

`diff -u` 结论：差异仅为 11 行 hook（见 `fused_moe_utils.py:371-381`），除 hook 插入外无其他改动；hook 标记 `# QWEN4_FAST_MOE_DECODE_HOOK` 唯一存在。

### 1.3 运行态产物

| 文件 | md5 | mtime | 字节 |
|---|---|---|---|
| `logs/fast_moe_stats_r0.txt` | `c0bdcc420df48c0d9adb4b2b5257b125` | 2026-12-08 03:08:21 +0800 | 63 |
| `logs/fast_moe_err_r0.log` | `58734730f113b2a8355ed14cc1249e33` | 2026-12-08 03:05:09 +0800 | 522 |
| `install-stack.log` | `835ff1043f032b48aa68b03ee0bf63d4` | 2026-12-07 21:20:24 +0800 | 1008560 |
| `requirements-frozen.txt` | `c837db15f8b2077fe003c33e0e84d947` | 2026-12-07 21:57:13 +0800 | 3345 |
| `WHEEL_SHA256SUMS.txt` | `7885819b2f097cef0a7e9982080c765b` | 2026-12-07 21:57:13 +0800 | 993 |

### 1.4 运行版本（`venv310/bin/pip list`）

- torch `2.10.0+das.opt1.dtk2604.2608131652.g28498c`
- triton `3.6.0+das185.dtk2604.torch2100.2608131719.gb796b1`
- vllm `0.32.0+flagos`；vllm-plugin-fl `0.5.0.dev0+g4856534.d20261125.dtk26.4`
- flag_gems `5.4.0`；flagtree `0.7.1a1+hcu3.6`；flash_attn `2.8.3+das185.dtk2604…`；numpy `1.26.4`；transformers `5.19.0`

### 1.5 当前运行态读数（来自 `logs/fast_moe_stats_r0.txt` / `fast_moe_err_r0.log`，非推断）

- 统计：`hit=7565`，`fallback_cond=240`，`error=0`，`tokens_hit=7605`，`triton=7565`（全部命中走 triton 分支，无 index_select 兜底命中，无计算异常计数）。
- verify 记录 6 条（nt=2）：`max_abs` 区间 `3.05e-05 ~ 1.22e-04`，`rel` 区间 `3.58e-04 ~ 8.84e-04`，`ref_absmax` `4.40e-02 ~ 1.79e-01`。
- 启动参数（serve19/serve22 日志 `core.py:133`）：`tensor_parallel_size=2`、`dtype=float16`、`quantization=None`、`enforce_eager=True`、`enable_chunked_prefill=True`；`compilation_config.mode=NONE`、`cudagraph_mode=NONE`；日志另载 “Enforce eager set, disabling torch.compile, CUDAGraphs, and JIT kernel warmup”、“Cudagraph is disabled under eager mode”。

## 二、结论统计

| 级别 | 数量 | 说明 |
|---|---|---|
| P0（当前配置下即存在的正确性/可靠性缺陷） | 0 | 当前部署配置（未量化、SiLU、expert_map=None、无 bias、无 clamp、eager 模式）下，静态核对未发现必然出错的路径；运行统计 `error=0`。 |
| P1（真实正确性/可信度缺口，当前配置未触发，但换配置或换场景会静默算错或误判验证） | 5 | 见下 2.1–2.5 |
| P2（防御性、可观测性、工程 hygiene 问题） | 14 | 见下 2.6–2.19 |

定级原则：当前模型配置已确认的事实（未量化、SiLU、EP=1 无 expert_map、无专家 bias、无 clamp、eager）作为“不触发”依据；仅在其他配置/场景下才暴露的问题不抬为 P0。

## 三、逐条问题

### 2.1 [P1] Triton 分支未按激活函数拦截，kernel 硬编码 SiLU

- 文件:行号：`qwen4_moe_decode.py:157`、`qwen4_moe_decode.py:164-179`；`qwen4_moe_triton.py:42`。
- 现象：`act_name = getattr(activation, "value", activation)` 在 `:157` 算出，但 triton 分支（`:164` `if _USE_TRITON:` → `:166` `_kt.moe_decode(...)`）全程没有使用 `act_name`，也没有非 SiLU 回退；激活类型判断只存在于 index_select 兜底分支（`:194-199`）。kernel `_gate_up_kernel` 在 `qwen4_moe_triton.py:42` 写死 `g = acc_g / (1.0 + tl.exp(-acc_g))`（SiLU 门控），`out = g * acc_u`。
- 影响：若换成 GELU / ReLU2 / SwiGLU-OAI / SITU 等激活（上游枚举见 `vllm/model_executor/layers/fused_moe/activation.py:26-45`：`silu/gelu/gelu_tanh/relu2/swigluoai/situ/swigluoai_uninterleave/swiglustep/…`），triton 分支会静默按 SiLU 算错，且不会落到 `:199` 的 `NotImplementedError`。当前模型 `config.json: hidden_act="silu"`，今日不触发。
- 修复建议：triton 分支入口增加白名单判断，`act_name not in ("silu", "swish", "SiLU")` 时记 `fallback_cond` 并返回 False（落到兜底/原路径），不要直接进 kernel。
- 验证方法：构造 `activation=MoEActivation.GELU` 的单测，断言 `try_decode` 返回 False；静态确认 kernel 入参不含激活枚举。

### 2.2 [P1] expert_map 分支：先 advanced indexing 后做 `<0` 检查，负 id 会回绕漏检

- 文件:行号：`qwen4_moe_decode.py:147-151`。
- 现象：`:148` `ids = expert_map.to(torch.int64)[topk_ids.to(torch.int64)]` 先完成索引；`:149` 才 `bool((ids < 0).any())` 检查。当 `topk_ids` 含 `-1`（EP 填充/无效专家标记）时，负索引在 PyTorch 高级索引里会回绕到最后一行（`expert_map[E-1]`），得到一个合法的本地专家号，`:149` 的 `<0` 检查因此漏过，后续按回绕出的专家号取值。
- 影响：含 `-1` 填充的 EP 场景下会选错专家且不触发回退。当前 TP=2、EP=1、expert_map=None，不触发。
- 修复建议：索引前先查 `bool((topk_ids < 0).any())`（或 `topk_ids >= global_num_experts`），命中即回退；映射后再查一次 `<0`。
- 验证方法：构造 `topk_ids` 含 `-1`、`expert_map` 为恒等映射的用例，断言回退而非进入 kernel。

### 2.3 [P1] 量化回退条件不完整：未覆盖 int8/int4 激活量化标志与量化 scale

- 文件:行号：`qwen4_moe_decode.py:132-140`。
- 现象：量化门槛只查 `quant_config.quant_dtype` 与 `weight_quant_dtype`（`:134-135`）；未查 `use_fp8_w8a8 / use_int8_w8a8 / use_int8_w8a16 / use_int4_w4a16`，也未查 `a1q_scale / a2_scale / w1_scale / w2_scale / block_shape` 是否为 None。对照原路径 `fused_moe_utils.py:428-431、460-463、568-571` 这些标志都会传给 kernel；`use_int8_w8a16 / use_int4_w4a16` 的注释明确“激活在进入 fused_experts 前已量化”（`fused_moe_utils.py:481-486` 附近、`fused_moe.py:88-92`）。
- 影响：若某配置 `quant_dtype/weight_quant_dtype` 为 None 但激活/权重走 int8-w8a16、int4 或带 scale，快路径会把量化张量当 FP16 直算，数值错误且不回退。当前 `quantization=None`（serve 日志 `core.py:133`），全部量化标志为 False，不触发。
- 修复建议：回退条件补齐四个量化布尔标志与 scale 非 None 判断；任一非默认即返回 False。
- 验证方法：静态对照原路径分支条件逐条列齐；补一个带 `use_int8_w8a18=True` 的配置桩，断言回退。

### 2.4 [P1] `_verify` 参考口径在 expert_map≠None 时是错的，且两条分支传参不一致

- 文件:行号：`qwen4_moe_decode.py:250-262`；triton 调用点 `:167-169`；兜底调用点 `:210-211`。
- 现象：
  1. `:256-257` 调 `fused_experts(x, w1, w2, tw, ti.to(torch.int32), activation=act_name, global_num_experts=w1.shape[0])`，**未传 `expert_map`**（`fused_experts` 签名默认 `expert_map=None`，见 `vllm_fl/ops/fused_moe/fused_moe.py:273`）。当 expert_map 非 None 时，快路径用的是映射后的本地 id（`:148`），参考实现却把本地 id 当全局 id 直接取专家，两边口径不一致，参考值本身错误。
  2. 两分支传的 id 不一致：triton 分支 `:168` 传映射后的 `ids`；兜底分支 `:211` 传原始 `topk_ids`（未映射）。
  3. `global_num_experts=w1.shape[0]`：EP 切分下这是本地专家数，不是全局专家数。
- 影响：expert_map≠None（EP）场景下，verify 可能把错误结果判成通过、或把对的判成错的，验证失去兜底意义。当前 EP=1、expert_map=None，参考口径恰好正确；r0 日志 6 条 verify 均在此前提下有效。
- 修复建议：`_verify` 增加 `expert_map` 形参并透传给 `fused_experts`；两分支统一传同一口径 id（建议都传全局原始 `topk_ids` + `expert_map`）；`global_num_experts` 由调用方传入而非取 `w1.shape[0]`。
- 验证方法：补 expert_map=arange 以外的非恒等映射用例，比较快路径与带 map 的参考实现。

### 2.5 [P1] 热路径 D2H 同步 / 全流同步缺少 CUDA Graph capture 守卫；eager 是当前唯一安全前提

- 文件:行号：`qwen4_moe_decode.py:149`（`.any()`）、`:259` 与 `:261`（`.item()` 共 4 次）、`:81`（`torch.cuda.synchronize()`）；启动参数 `serve_vllm.sh:13`、`restart18.sh:16`、`restart19.sh:17`、`run20.sh:18`、`run21.sh:18`。
- 现象：
  - `:149` `bool((ids < 0).any())` 是一次 D2H 同步（仅 expert_map 非 None 分支）。
  - `_verify` 内 `:259` `d.max().item()` + `ref.float().abs().max().item()`，`:261` 再各一次，共 4 次 D2H 同步（仅 `QWEN4_MOE_VERIFY=1` 时）。
  - `_dump_prof` `:81` `torch.cuda.synchronize()` 全流同步，攒满 400 个事件触发（`:173-174`、`:220-221`，仅 `QWEN4_MOE_PROF=1`）。
  - 代码内没有任何 `torch.cuda.is_current_stream_capturing()` 守卫。
- 影响判断（确定结论）：**当前配置下不会破坏 capture**——五个启动脚本全部带 `--enforce-eager`，serve19/serve22 日志确认 `compilation mode=NONE`、`cudagraph_mode=NONE`、“Cudagraph is disabled under eager mode”，即 vLLM 根本不做 CUDA Graph capture，上述同步在 eager 下只是性能开销。但这一安全前提只写在命令行参数里，代码未固化：一旦有人去掉 `--enforce-eager`（或开启 compile/cudagraph），capture 期出现 `.any()/.item()/synchronize()` 会直接导致 capture 失败或图内语义错误。
- 修复建议：(a) 在 `:149`、`:259`、`:81` 等同步点前加 `if torch.cuda.is_current_stream_capturing(): return False`（或 capture 期跳过 verify/prof）；(b) 在模块 docstring 与启动脚本注释中显式写明“快路径仅支持 eager，禁止开 cudagraph/compile”；(c) 长期把同步条件挪到 host 侧可预判的分支上。
- 验证方法：去掉 `--enforce-eager` 做一次 capture 冒烟（在测试环境，不影响当前在跑服务）；静态检查 capture 路径上无 D2H 算子。

### 2.6 [P2] `output` 连续性/shape/dtype 未断言；triton kernel 按扁平连续布局写输出

- 文件:行号：`qwen4_moe_decode.py:166`、`:212`；`qwen4_moe_triton.py:71`。
- 现象与确定结论：kernel `_down_kernel` 在 `:71` 用 `OUT + t * H + offs_h` 扁平寻址，只认 `[T,H]` 标准连续布局，未传输出 stride。**当前 vLLM 调用链下 `output` 是连续的**，依据：`modular_kernel.py:1137-1138` 工作区输出来自 `_resize_cache(common_workspace, fused_out_shape)`，而 `_resize_cache`（`utils.py:305-311`）是 `x.flatten()[:n].view(*v)`，前缀切片 + view 得到标准连续视图；别名路径 `modular_kernel.py:1303-1310`、`:1317-1320` 要求 `output_alias.is_contiguous()` 才会别名。两条路径产出的 `fused_out` 均连续，`fused_moe_utils.py:377` 把它作为 `output` 传入 hook。
- 残余风险：快路径交 kernel 前没有 `output.is_contiguous()` / `shape` / `dtype` 断言；兜底分支 `:212` 用 `output.copy_(out.view_as(output))` 掩盖了布局问题，triton 分支则没有这层保护。若将来某平台/分片路径传入非连续视图，kernel 会写错地址且不报错。
- 修复建议：进入 triton 分支前断言 `output.is_contiguous()`、`output.shape == (nt, h_dim)`、`output.dtype` 与约定一致；不满足则回退。
- 验证方法：静态核对调用链输出分配；补一个非连续 view 入参的桩用例。

### 2.7 [P2] `w1.shape[1]` 奇偶未校验

- 文件:行号：`qwen4_moe_decode.py:160`。
- 现象：`inter_dim = w1.shape[1] // 2`，未判断 `w1.shape[1]` 是否为偶数；奇数时 gate/up 切片（`:192-193`） silently 错位。上游事实为 `w13_weight=[E,2I,H]`，偶数前提成立，但代码未设防。
- 修复建议：`w1.shape[1] % 2 != 0` 时回退。

### 2.8 [P2] 日志文件名与脚本清理/读取的命名不一致

- 文件:行号：`qwen4_moe_decode.py:31-32`（写 `fast_moe_err_r{rank}.log` / `fast_moe_stats_r{rank}.txt`）；`restart19.sh:7`、`run20.sh:7`、`run21.sh:7`（清理 `fast_moe_err.log` / `fast_moe_stats.txt`，`run21.sh:7` 另删 `fast_moe_stats_r*.txt` / `fast_moe_*.log`）；`run20.sh:26-28`（cat 无 r 后缀旧名）。
- 现象：代码写 `_r0` 带 rank 后缀文件，部分脚本清理/读取的却是无后缀旧名，导致旧 err/stats 残留或脚本读不到当前文件（当前实际产物为 `logs/fast_moe_err_r0.log`、`logs/fast_moe_stats_r0.txt`）。
- 修复建议：统一命名，脚本按 `fast_moe_*_r*.{log,txt}` 通配清理与读取。

### 2.9 [P2] `restart18.sh` 导出的 prof 环境变量名写错

- 文件:行号：`restart18.sh:11`（`export QWEN4_PROF=1`）；代码读取 `qwen4_moe_decode.py:38`（`QWEN4_MOE_PROF`）。
- 现象：变量名不匹配，该次启动 prof 开关实际未生效；`restart19.sh:9`、`run20.sh:11`、`run21.sh:11` 已更正为 `QWEN4_MOE_PROF`。
- 修复建议：删除或更正 `restart18.sh:11`。

### 2.10 [P2] 多条兜底分支不刷 stats，无法从统计文件区分回退原因

- 文件:行号：`qwen4_moe_decode.py:118-119`（`_ENABLED` 关）、`:129-131`（arwoi）、`:136-137`（量化）、`:139-140`（LoRA）。
- 现象：这几处 `fallback_cond += 1` 后直接 `return False`，未调 `_dump_stats()`；对比 `:123`、`:127`、`:225` 有刷盘。`_ENABLED=False` 分支连计数都不加。事后从 stats 文件看不出快路径是被哪类条件挡掉的。
- 修复建议：各兜底分支统一走一个 `_fallback(reason)` 收口，计数 + 带原因字段 + 按节流刷盘。

### 2.11 [P2] 异常双层吞掉，错误日志仅前 3 条落盘后静默

- 文件:行号：补丁层 `patches/apply_decode_fast.py:16-17`（`except Exception: pass`）；decode 层 `qwen4_moe_decode.py:180-183`（triton 异常）、`:227-244`（总异常）；日志上限 `:182`、`:229`（`if _ERR_PRINTED < 3`）。
- 现象：hook 层吞掉 import/调用异常，decode 层吞掉计算异常并返回 False 降级到原路径；设计上可无声降级，但：(a) 同一全局 `_ERR_PRINTED` 计数到 3 后，后续所有异常不再写日志；(b) 补丁层连“快路径整体未加载”都不会留痕。
- 影响：排障时只能看到 `error` 计数，看不到第 4 次之后的报错；若 hook import 失败，表现与“快路径被 env 关闭”完全一样。
- 修复建议：补丁层至少在首次失败时写一条 host 侧日志；异常计数与“已打印条数”分开；`_ERR_PRINTED` 上限提高或按错误类型采样。

### 2.12 [P2] verify 满 3 次后进程内永久关闭

- 文件:行号：`qwen4_moe_decode.py:247`、`:253-254`、`:262`。
- 现象：`_VERIFY_N >= 3` 后直接 return，整个进程生命周期不再校验；后期到达的边界 shape、换批输入不再有参考比对。
- 修复建议：改为采样 N% 或按 shape 去重校验；至少在文档中写明“仅前 3 个批次校验”。

### 2.13 [P2] 模块级环境变量只在 import 时读一次，运行期改 env 不生效

- 文件:行号：`qwen4_moe_decode.py:22`、`:35-38`。
- 现象：`_USE_TRITON/_ENABLED/_MAX_TOKENS/_VERIFY/_PROF` 均为 import 时快照；`QWEN4_MOE_FAST=0` 能在本次进程内完全回到原路径（`:118-119` 返回 False，hook 落空落到原分支），但要改任何开关都必须重启进程。另外 `:118-119` 关闭时不写 stats，无法从产物确认 hook 是否被加载。
- 修复建议：热路径上读 env 改成带缓存的函数，或在启动日志中打印快路径开关快照。

### 2.14 [P2] `sys.path.insert` 每次 apply 调用做成员检查；模块名通用存在遮蔽风险

- 文件:行号：`patches/apply_decode_fast.py:10-12`。
- 现象：每次 `apply()` 都先判断 `"/root/private_data/qwen4_vllm" not in _sys.path` 再 `insert(0, ...)`；模块名 `qwen4_moe_decode` 较通用，`insert(0)` 优先于 site-packages，若环境内存在同名模块会被遮蔽。首次 import 后模块走 `sys.modules` 缓存，后续调用开销主要是一次 list 成员扫描，热路径开销很小。
- 修复建议：模块在 worker 启动时预 import 一次，hook 内只做 `sys.modules` 查找；改用更唯一的模块名。

### 2.15 [P2] 未区分 prefill / decode，仅按 token 数 ≤4 放行，与“prefill 走原路径”的设计意图不符

- 文件:行号：`qwen4_moe_decode.py:121`；docstring `:3-5`。
- 现象：docstring 写明 prefill 保留 stock 路径，但实际门槛只有 `nt <= _MAX_TOKENS`；`enable_chunked_prefill=True`（serve 日志）下，≤4 token 的 chunked-prefill 批次也会进快路径。数值上 gather 路径同样正确，但与设计说明不一致，且小 prefill 批次的权重 gather 流量优势未被评估。
- 修复建议：如需严格 decode-only，应从上层传入请求类型/是否 prefill 标志；或修正 docstring 说明“小批次 prefill 也会命中”。

### 2.16 [P2] GELU 兜底用 tanh 近似；其余激活直接抛错后靠外层兜底

- 文件:行号：`qwen4_moe_decode.py:196-199`。
- 现象：`F.gelu(gate, approximate="tanh")` 对应 `gelu_tanh`，上游 `GELU`（精确 erf）与之存在细微数值差；`relu2/swigluoai/situ/…` 落到 `:199 raise NotImplementedError`，由 `:227` 外层捕获后回退原路径（可接受），但没有白名单日志说明哪些激活被支持。
- 修复建议：按枚举精确匹配近似模式；不支持的激活在回退计数里记明类型。

### 2.17 [P2] 热路径每调用分配 `inter` 中间张量；兜底分支 expand+reshape 物化

- 文件:行号：`qwen4_moe_triton.py:91`（`torch.empty((T*K, I), …)`）；`qwen4_moe_decode.py:187`（`expand(...).reshape(...)` 物化）。
- 现象：triton 分支每次调用在显存上新建 `[T*K,I]` 中间缓冲；兜底分支把 `x` 扩展 `[T,K,H]` 后 reshape 触发拷贝。decode 批小，开销有限，但属于可复用的 scratch 空间。
- 修复建议：比照原路径复用 `workspace13/workspace2`（`fused_moe_utils.py:533-538`），或在模块内缓存按 shape 复用的缓冲。

### 2.18 [P2] 快路径未检查专家 bias 与 activation clamp_limit（当前模型均为空，属防御缺口）

- 文件:行号：对照原路径 `fused_moe_utils.py:401-403`、`:440-441`、`:472-473`（`w1_bias/w2_bias/clamp_limit`）；快路径 `qwen4_moe_decode.py:132-140` 未读取。
- 现象：原路径三个分支都传 `self.w1_bias/self.w2_bias` 与 `self.activation_config.clamp_limit`；快路径完全忽略。已核实**当前模型不触发**：权重索引中专家 bias key 数量为 0（`model.safetensors.index.json` 仅 `experts.gate_up_proj/down_proj.weight`），`config.json` 无 clamp 字段。
- 修复建议：入口判断 `self.w1_bias is not None or self.w2_bias is not None or clamp_limit is not None` 时回退。

### 2.19 [P2] 按 rank 的观测不可靠：无 r1 独立产物，多进程可能共用 r0 文件互相覆盖

- 文件:行号：`qwen4_moe_decode.py:30-32`、`:65-67`。
- 现象：`_RANK` 取 `LOCAL_RANK` 否则 `RANK` 否则 `"0"`；stats 以 `"w"` 模式截断写盘。`logs/` 下只有 `_r0` 文件、无任何 `_r1` 文件；r0 err 日志中 `#1/#2/#3` 两组重复，提示两个进程可能解析到同一 rank 标签、写同一文件并互相覆盖计数。当前无法从产物确认 rank1 的命中/回退状态。
- 修复建议：日志文件名同时带 `pid` 或确认 worker 内 `LOCAL_RANK` 已注入；stats 累加改追加或按 rank/pid 分文件。

## 四、最小可重建清单

### 4.1 已具备的重建资产

- 工具链安装脚本：`tools/install_stack.sh`（版本钉死、离线 wheel 校验和安装，`:28-54`）。
- 全量冻结：`requirements-frozen.txt`（3345 字节，含 torch/triton/vllm/vllm-plugin-fl/flag_gems/flagtree/flash_attn/numpy/transformers 版本）。
- wheel 校验和：`WHEEL_SHA256SUMS.txt`（7 个 vendor wheel）；本地 wheel 在 `wheels/vendor/*.whl`。
- 前三套补丁已入 git：`patches/apply_fp16_patch.py`、`patches/apply_hygon_platform.py`、`patches/apply_stack_compat.py`，`vendor_patches/` 下为对应源码快照；venv 内留有 `.orig_fp16/`、`.orig_hygon/`、`.orig_compat/`、`.orig_fast/` 备份目录。
- 注入目标与备份的 md5 已在本报告 1.2 节登记；`diff -u` 可复现 hook 内容。

### 4.2 缺失 / 需补充的项

1. **新源码与脚本全部未纳入版本管理**：`git status --short` 显示 `qwen4_moe_decode.py`、`qwen4_moe_triton.py`、`patches/apply_decode_fast.py`、`serve_vllm.sh`、`restart18.sh`、`restart19.sh`、`run20.sh`、`run21.sh` 及 `bench2.py`、`test_fast.py`、`test_triton_moe.py`、`moe_bench*.py`、`cmp_*.json` 等均为 untracked；`git log` 对上述文件无提交记录。venv310 整目录被 `.gitignore` 忽略，注入后的 site-packages 文件不进 git，只能靠备份目录 + 补丁脚本重建。
2. **缺少“补丁应用顺序”的可执行记录**：`install_stack.sh` 只装 wheel，不调用任何 patch；四套补丁（fp16 → hygon → compat → decode_fast）的执行顺序、每步前后 md5 只存在于操作记忆，没有脚本或文档固化。`install-stack.log` 内容为解压文件清单噪音，不含 `pip install` 命令行与补丁时间线。
3. **checkpoint 外部依赖未登记**：`model_qwen4_exp/model-0000{1..33}.safetensors` 全部是指向 `/public/home/acsi8ole6t/SothisAI/model/Aihub/Qwen4-35B-A3B/main/Qwen4-35B-A3B/` 的软链；该共享路径、checkpoint 版本/commit、`config.json` 改写说明未进仓库（`model_qwen4_exp/` 被 `.gitignore` 忽略）。
4. **运行态 env 与启动命令无单一留档**：当前在跑的 serve22 没有对应 `run22.sh`；`QWEN4_MOE_FAST / QWEN4_MOE_TRITON / QWEN4_MOE_PROF / QWEN4_MOE_VERIFY / QWEN4_MOE_FAST_MAX_TOKENS` 的组合散落在各 restart/run 脚本里，无一份权威启动清单。
5. **存在旧环境目录**：`venv/` 与 `venv310/` 并存，旧 venv 未标注废弃；重建时需确认只用 `venv310`。

### 4.3 建议补齐动作

1. 将 4.2-1 所列源码/脚本 `git add` 提交；把 `.orig_fast` 等备份与目标文件 md5 登记进仓库清单。
2. 新增 `tools/apply_all_patches.sh`：按固定顺序调用四套补丁，每步打印目标文件前后 md5 与幂等校验结果。
3. 在仓库文档中记录 checkpoint 源绝对路径、模型 commit/版本、config 改写点；软链改为可重建的相对/环境变量路径。
4. 固化一份权威 `serve` 脚本（含全部 `QWEN4_MOE_*` 默认值与 `--enforce-eager` 约束），其余 restart/run 脚本从它派生。
5. 补充一份“wheel 版本 + 补丁顺序 + 源码 commit”的 `BUILD.md`，与本报告 1.2/1.4 节快照对账。

## 五、已确认无问题（核对过但未发现缺陷的清单项）

1. **top-k 权重只应用一次（两条路径分别核对）**
   - 兜底分支：`qwen4_moe_decode.py:208-209`，`w = topk_weights.to(torch.float32).unsqueeze(-1)`，`out = (y.float() * w).sum(dim=1)`，仅在降维前乘一次。
   - triton 分支：`qwen4_moe_triton.py:69`，`acc += tl.sum(w * inter, axis=1) * wk`，门控/上投影 kernel（`:37-40`）不碰权重；权重只在 down kernel 乘一次。
2. **输出为 TP 局部部分和，kernel 内不做 allreduce**：两条路径都只对 top-k 维归约（`:209`；`qwen4_moe_triton.py:60-71`），源码内无集合通信算子；跨卡归约由外层 finalize 负责，符合模块契约。
3. **`apply_router_weight_on_input=True` 正确回退**：`qwen4_moe_decode.py:129-131` 命中即计 `fallback_cond` 并返回 False，不进 kernel。
4. **LoRA 上下文检查与原路径一致**：`qwen4_moe_decode.py:138-140` 查 `layer._lora_context`；对照 `fused_moe_utils.py:384、412、447` 原路径同样以 `self._lora_context is None` 为快路径前提。
5. **空 token / 超批量 / 非 FP16 回退**：`qwen4_moe_decode.py:120-128`，`dim≠2`、`nt==0`、`nt>_MAX_TOKENS`、`hidden_states/w1` 非 fp16 均回退。
6. **topk_ids int32/int64 兼容**：triton 分支 `qwen4_moe_triton.py:88-90` 统一转 int32；兜底 `index_select`（`qwen4_moe_decode.py:184、202`）接受两类整型。
7. **expert_map=None 路径直通**：`qwen4_moe_decode.py:152-154`，无映射时直接使用原始 id，不做额外同步。
8. **注入补丁幂等且 hook 位置符合设计**：`patches/apply_decode_fast.py:21-25`，已含 MARK 则退出，备份仅在不存在时复制；hook 插在 `apply()` body 第一行（`fused_moe_utils.py:371-381`），位于 npu/kunlunxin/cuda 三分支之前，命中即 `return`，未命中则穿透到原路径。
9. **注入 diff 与预期 hook 一致**：`diff -u .orig_fast/fused_moe_utils.py fused_moe_utils.py` 仅 11 行新增，无附带修改；`py_compile` 三个文件全部通过（COMPILE_OK）。
10. **当前运行态无计算异常**：`fast_moe_stats_r0.txt` `error=0`，triton 命中 7565 次、兜底命中 0 次；r0 verify 6 条 `max_abs ≤ 1.22e-04`、`rel ≤ 8.84e-04`（真实 decode 输入、真实权重，expert_map=None 前提下）。
11. **共享专家不走 routed experts kernel（清单 7 明确结论）**：
    - 权重命名独立：`mlp.shared_expert.gate_proj/up_proj/down_proj.weight` 与 `mlp.shared_expert_gate.weight` 单独成组，routed 专家仅 `mlp.experts.gate_up_proj/down_proj`（`model.safetensors.index.json`）。
    - 架构上共享专家由 `SharedExperts` 包装、在 routed experts 之外单独调用：`modular_kernel.py:1157-1167` `_maybe_apply_shared_experts`；runner 构造见 `runner/moe_runner.py:283-287`。
    - 结论：`TritonExpertsFL.apply` 只处理 routed experts；`w1.shape[0]` = 路由专家数 **256**，`global_num_experts=256`，**不包含共享专家**；kernel 的 E 索引上界按 255 处理即可，共享专家的门控/MLP 不经过本快路径。`config.json: num_experts=256, num_experts_per_tok=8, shared_expert_intermediate_size=512` 与之一致。
12. **权重布局契合**：兜底分支前 I 行 gate、后 I 行 up（`qwen4_moe_decode.py:192-193`），与上游确认的 `w13_weight=[E,2I,H]` 布局一致；gate/up 拆分方向未反。
13. **输入连续化处理**：`qwen4_moe_decode.py:158` `x = hidden_states.contiguous()`；原路径 `fused_moe_utils.py:488` 也断言 hidden_states 连续，前提一致。
14. **env 关闭时可完全回到原路径**：`_ENABLED=False` 时 `:118-119` 返回 False，hook 落空后执行 npu/kunlunxin/cuda/通用 triton 原分支，快路径不写任何张量（仅注意：开关需在 import 前设置，见 2.13）。
15. **bench2.py 为纯客户端吞吐测量**：`bench2.py:13-34` 只调 OpenAI-compatible `/v1/completions` 流式接口，不在服务内做算子级假设，不构成快路径集成风险。

## 六、附注

- 本报告所有“运行结果”类结论均来自远端代码、脚本、启动参数或现存日志/统计文件；未执行服务或 GPU 算子，未对未观测到的 rank1 内部状态做推断。
- `qwen4_moe_triton.py` 内部 kernel 数学不在本次审查范围；报告中对该文件的引用仅限接口契约（权重应用次数、输出寻址、激活写死、id dtype、中间缓冲分配）。
