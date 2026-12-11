# GQ 完整系统执行链（GQ_EXECUTION_CHAIN，20环节）

| # | 环节 | CPU验证 | 状态 |
|---|---|---|---|
| 01 | Slurm 资源分配 | --gres=none 作业台账 | PASS |
| 02 | Apptainer 容器 | ABI冻结+指纹 | PASS（冻结）|
| 03 | HIP Runtime | DTK/hipcc 存在 | CPU部分 |
| 04 | PyTorch 算子加载 | torch.ops.q4 注册验证 | PASS |
| 05 | vLLM/FlagOS 初始化 | 真机4阶段实证（历史） | PASS（历史）|
| 06 | Model Registry | Qwen4Exp 配置核对 | PASS |
| 07 | Worker/ZMQ | 双Rank模拟 | 模拟PASS |
| 08 | TP2/RCCL | 双Rank指纹一致 | 模拟PASS（真机BLOCKED）|
| 09 | 权重加载 | mini safetensors+全词表memmap | PASS |
| 10 | 显存预算/KV | R08 58.57＜58.865 | PASS |
| 11 | 预热/Graph | v3生命周期6/6 | PASS（模拟）|
| 12 | OpenAI API | DeviceBackend trace | 模拟PASS |
| 13 | Tokenizer/Scheduler | 真实tokenizer+调度模拟 | PASS |
| 14 | ModelRunner/Prefill | mini_e2e prefill真实数学 | PASS |
| 15 | Dispatcher/Kernel | 9点调用链+守卫 | PASS |
| 16 | Decode/MTP | 8步decode+状态递推 | PASS |
| 17 | Logits/Sampling | 全词表softmax+greedy/seeded | PASS |
| 18 | SSE 流式 | — | BLOCKED-HW |
| 19 | 请求结束/资源回收 | cancel释放归零 | PASS |
| 20 | 服务退出/重启 | lifecycle销毁/重启 | CPU部分 |

**20环节：17 PASS + 2 CPU部分 + 1 BLOCKED-HW（SSE真机）。**
