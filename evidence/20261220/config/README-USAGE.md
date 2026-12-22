# Qwen4-35B-A3B 推理服务包 使用说明

一套**开箱即用的大模型推理系统**：海光 DCU `gfx936` × 2 卡、BF16、张量并行 TP2、vLLM 0.32.0 加自研算子与运行时优化，对外提供 OpenAI 兼容接口，适合低延迟推理场景。

镜像已由平台侧发布，本包**只包含运行环境与启动逻辑**，不含镜像、不含模型权重。挂载后执行 `./start.sh` 即可提供服务。

---

## 一、实测成绩

以下均为单并发（`max_num_seqs=1`）、BF16、TP2、MTP K=2 下的热态实测。标准口径为输入 256 token、固定 seed、`ignore_eos`，取 4 轮中位；吞吐为 decode 阶段值，不含首 token 延迟（TTFT）。

贪心解码与采样解码是两条独立基线，请勿混为同一数字。

**贪心解码（temperature=0）**

| 指标 | 数值 |
|---|---|
| 生成速度（TPS，中位） | **111 tok/s** |
| 生成速度（单轮范围） | 105–127 tok/s |
| TPOT 中位 | 9.0 ms/token |
| 单 token 延迟 p50 / p95 | 6.4 ms / 19.0 ms |
| 输出确定性 | 重复运行逐 token 一致；与包内基线逐 token 一致（`reference_exact`、`repeat_exact` 均通过） |

**采样解码（temperature=0.7，top_p=0.8，top_k=20）**

| 指标 | 数值 |
|---|---|
| 生成速度（TPS，中位） | **110 tok/s** |
| TPOT 中位 | 9.0 ms/token |
| 8 条混合 prompt 实测 | 全部高于 100 tok/s |

说明：

- 上表为 decode 阶段吞吐，不含首 token 延迟与多并发场景；不同 prompt、不同采样温度会带来波动，属正常现象。
- 采样在高熵参数（如 temperature=1.0 / top_p=0.95）下，个别请求吞吐可能低于 100 tok/s。
- 生成速度随 prompt 内容与 MTP 接受率波动，贪心单轮范围 105–127 tok/s 即为此波动。

---

## 二、环境要求

| 项目 | 要求 |
|---|---|
| 硬件 | 海光 DCU `gfx936` × 2（单机双卡） |
| 镜像 | 平台已发布镜像，需含 DTK 26.04、Python 3.10、`/opt/dtk` |
| 磁盘 | 包体约 1.71 GiB，解压后约 6.4 GiB |
| 模型权重 | 约 110 GiB，**不在包内**，需单独挂载 |
| 端口 | 默认 8117 |

---

## 三、下载与解压

发布包由平台侧统一分发，下载地址与提取码见发布页；下载后用同目录的 `q4-release-20261220.tar.xz.sha256` 校验。

校验（与随包 `.sha256` 文件比对）：

```bash
sha256sum q4-release-20261220.tar.xz
```

解压（`.tar.xz`，用系统自带的 `xz` 通过管道解压，兼容性最好）：

```bash
xz -dc q4-release-20261220.tar.xz | tar -xf -
cd q4-release
```

解压后校验包内 3,079 项文件哈希：

```bash
sha256sum -c provenance/bundle.sha256
```

---

## 四、启动

### 1. 放好模型权重

权重目录里应有 `config.json`、`tokenizer*` 和 33 个 `*.safetensors`。目录名**随意**，不需要叫 `model_qwen4_exp`。

### 2. 启动

```bash
cd q4-release
./start.sh
```

模型目录会按以下顺序自动探测，命中即用：

1. 显式传入的 `Q4_MODEL_DIR`
2. `<包>/q4home/qwen4_vllm/model_qwen4_exp`
3. `<包>/../qwen4_vllm/model_qwen4_exp`
4. `/root/private_data/qwen4_vllm/model_qwen4_exp`（Notebook 容器内）
5. `/public/home/<当前用户>/qwen4_vllm/model_qwen4_exp`
6. 通配兜底：`../*qwen4*/`、`../qwen4_vllm/*/`、`../*model*/` 下含 `config.json` 的目录

权重不在上述位置时，显式指定即可：

```bash
Q4_MODEL_DIR=/data/models/qwen4 ./start.sh
```

启动脚本会在后台拉起服务后立即返回 `started pid=...`，模型加载在后台继续，**首次约 3–6 分钟**（还有 Triton JIT 编译开销）。

### 3. 确认状态

```bash
./status.sh
curl -sS http://127.0.0.1:8117/health
```

| 返回 | 含义 |
|---|---|
| `200` 且响应体为空 | 服务正常 |
| `Connection refused` | 还在加载，或进程已退出 |
| 一直不返回 | 卡在加载，看日志 |

```bash
tail -f runs/server.log
```

### 4. 调一次

```bash
curl -sS http://127.0.0.1:8117/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"用一句话介绍你自己"}],"max_tokens":128}'
```

模型名固定为 `qwen4`（`--served-model-name qwen4`），与权重目录名无关。

服务监听 `0.0.0.0:8117`，容器外可直接访问；只想本机访问时加 `Q4_HOST=127.0.0.1`。

---

## 五、常用参数

以下变量都可以在命令前临时指定，例如 `Q4_PORT=8120 ./start.sh`。

| 变量 | 默认值 | 说明 |
|---|---|---|
| `Q4_MODEL_DIR` | 自动探测 | 权重目录 |
| `Q4_PORT` | `8117` | 服务端口 |
| `Q4_HOST` | `0.0.0.0` | 监听地址 |
| `Q4_ENABLE_CHAT` | `1` | 启用 chat template |
| `Q4_TOKENIZER_DIR` | 包内 `tokenizer-compat` | 分词器目录 |
| `Q4_CHAT_TEMPLATE` | 包内 `chat_template.jinja` | 对话模板 |
| `Q4_RUNS` | `<包>/runs` | 运行目录（日志、生成的 serve 脚本） |
| `Q4_TRITON_CACHE_DIR` | `<包>/triton-cache` | Triton 缓存 |

以下性能参数已按实测最优配置固定，建议保持默认：单并发请求、8192 上下文、显存占用 0.93、异步调度、MTP K=2、NUMA 绑定，以及 QSA 分块、MTP 本地归约、lm_head 快路径、GDN 空缓冲等运行时优化开关。改动后性能可能与上表不同；贪心解码的逐 token 一致性校验也只对默认 BF16 口径有效。

---

## 六、停止、重启与压测

```bash
./stop.sh      # 停服务
./status.sh    # 确认已退出
./start.sh     # 重新启动
```

压测（服务需处于运行状态）：

```bash
./bench.sh                 # 默认 tag=clean，输出 256 token
./bench.sh myrun 512       # 自定义 tag 与输出长度
```

结果写入 `results/<tag>.json`，包含 TPS、TPOT、单 token 分位延迟。加 `--verify` 会额外与包内基线做逐 token 比对，该比对只对默认权重、BF16、8192 上下文、单请求这一组合有意义，换了权重或长度后不必使用。

`runs/` 下保留每次启动的日志与生成的 serve 脚本，出问题时优先看这里。

---

## 七、包内结构

```
q4-release/
├── start.sh / stop.sh / status.sh / bench.sh   启动、停止、状态、压测
├── app/                    运行程序：启动脚本、压测工具、运行时与算子
├── q4home/
│   ├── .q4py/              独立 CPython 3.10.22
│   ├── .q4lib/             依赖库
│   ├── qwen4_vllm/
│   │   ├── venv310/        虚拟环境（torch 2.10.0 + vllm 0.32.0）
│   │   ├── tokenizer-compat/
│   │   └── model_qwen4_exp -> 权重目录（启动时自动生成的软链）
│   └── q4main/release/lib_gfx936/   自研算子 .so
├── bin/tokps               交互式测速小工具
├── bench/                  压测基线数据
├── scripts/patch_serve.py  生成 serve 脚本
├── provenance/bundle.sha256 全量文件哈希
├── triton-cache/           Triton 编译缓存
├── runs/  results/         运行产物
├── VERSION.json            构建信息与来源
└── README.md
```

包内所有路径都相对包根目录，**整个目录搬到任何位置、任何账号下都不用改代码**。

---

## 八、常见问题

**启动报 `model directory not found`**
权重没挂载，或路径不在自动探测范围内。用 `Q4_MODEL_DIR=/实际路径 ./start.sh`。

**端口被占用**
`Q4_PORT=8120 ./start.sh`，或先 `./stop.sh`。

**`curl /health` 一直拒绝连接**
正常现象，模型还在加载。`tail -f runs/server.log` 看进度；超过 10 分钟无进展再看显存是否被别的进程占用。

**首次启动特别慢**
包内 `triton-cache/` 已预热常用 kernel；首次在新机器上启动仍可能对少量新形状做 JIT 编译，之后会明显变快。

**解压报 `tar: 无法识别的归档格式`**
改用管道解压：`xz -dc xxx.tar.xz | tar -xf -`。

**换了 home 账号怎么办**
把整个 `q4-release` 目录搬过去即可，只有权重路径需要跟着实际位置走（自动探测或 `Q4_MODEL_DIR`）。

---

## 九、版本信息

| 项目 | 值 |
|---|---|
| 包名 | `q4-release-20261220.tar.xz` |
| 体积 | 约 1.71 GiB |
| 条目 | 72,004 |
| sha256 | 见随包 `q4-release-20261220.tar.xz.sha256` |
| 文件数 | 63,679（其中 `provenance/bundle.sha256` 收录 3,079 项运行程序与脚本） |
| 构建时间 | 2026-12-20 09:00（+08:00） |
| 运行时 | Python 3.10.22 / torch 2.10.0 / vLLM 0.32.0 |
| 目标硬件 | 海光 DCU gfx936 × 2，BF16，TP2 |
