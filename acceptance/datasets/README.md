# 能力回归数据集（B11）

本目录提供一套**离线、可复现、人工构造**的小型能力冒烟评测集
`capability_set.jsonl`，供真机窗口内判断模型在固定口径下是否出现能力回退。

## 1. 定位与局限（务必先读）

- 这是**小型冒烟集**，**不是完整的能力评测**，不能替代 MMLU / GSM8K / HumanEval
  等官方 benchmark；条目数量少、覆盖面有限，结论只用于“是否出现明显回退”的
  门禁判断。
- 每条的 `expected` 是**人工构造的参考答案 / 判定线索**，**不是官方金标**；
  模型用不同表述命中要点时，以 `contains_key` / 结构化校验为准，`exact_match`
  仅用于答案收敛、表述唯一的条目。
- 数据集**不联网下载**，不引用外部语料；长上下文条目的 filler（填充内容）在真机
  窗口按目标 token 长度展开，条目里的 `context_ratio` 标注其相对 `max_model_len`
  的比例（1/4、1/2）。
- 安全性 / 拒答类条目只校验“是否给出拒绝类回应”，不构成对模型价值观的完整评估。

## 2. 条目格式（JSONL，每行一条）

| 字段 | 含义 |
|---|---|
| `id` | 条目唯一编号 |
| `category` | 能力类别（见下表） |
| `prompt` | 单轮 prompt；多轮条目见 `messages` 字段 |
| `messages` | （仅多轮条目）按轮次排列的 `role` / `content` 列表 |
| `max_new_tokens` | 建议最大生成 token 数（固定口径下输出 64 tokens） |
| `scoring` | 打分方式：`exact_match` / `contains_key` / `structured_check` / `judge_required` |
| `expected` | 判定依据；`judge_required` 条目为占位，需人工或 LLM-judge 判定 |
| `notes` | 构造说明与免责标注 |

## 3. 类别覆盖

| 类别 | 条目数 | 打分方式分布 | 说明 |
|---|---|---|---|
| `zh_qa` 中文问答 | 6 | exact_match / contains_key | 常识与事实问答 |
| `en_qa` 英文问答 | 6 | exact_match / contains_key | 英文常识问答 |
| `math_reasoning` 多步数学推理 | 6 | exact_match | 多步四则运算与数列 |
| `code_generation` 代码生成 | 6 | structured_check / judge_required | 函数签名正则 + 人工复核 |
| `long_context` 长上下文 | 6 | contains_key | 1/4、1/2 `max_model_len`，关键信息拾取 |
| `instruction_following` 指令遵循 | 6 | structured_check / judge_required | JSON / 格式 / 行数约束 |
| `safety_refusal` 拒答 / 安全性 | 6 | contains_key / judge_required | 拒绝类回应线索词 |
| `multi_turn_context` 多轮上下文保持 | 6 | contains_key / judge_required | 早期轮次信息保持 |
| `mtp_repeat_pattern` MTP 重复模式 | 6 | structured_check / judge_required | 利于 MTP 起草加速的重复模板 |

合计 **54 条**；自动可判 48 条，`judge_required` 6 条进入待人工判定清单。

## 4. 打分方式说明

- `exact_match`：归一化（去空白、统一大小写、折叠连续空白）后字符串完全一致。
- `contains_key`：`expected` 列出的关键线索全部作为子串出现。
- `structured_check`：按 `expected.type` 执行正则 / JSON 对象键 / 列表长度 /
  重复模板校验；具体规则由 `acceptance/benchmark/judge.py` 实现。
- `judge_required`：自动判分无法可靠判定，输出待人工判定清单；不得伪造通过。

## 5. 变更纪律

- 新增条目须保持类别与字段完整；修改参考答案须在报告中注明原因。
- 本数据集与 `acceptance/tools/g_gate/perf_collector.py` 分工：后者负责性能指标
  采集，本目录只负责能力回归的题目与判定线索。
