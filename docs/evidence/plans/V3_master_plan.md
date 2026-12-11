Qwen4-35B-A3B 海光 BW1000 高性能适配研发总纲 V3

一、研发目标

基于现有 Qwen4-35B-A3B、vLLM、FlagOS、DTK 26.04 技术栈，完成海光 BW1000 gfx936 的高性能文本推理适配。

坚持 FP16 非量化主线，保持完整模型计算语义，优先提高单用户 Decode 速度，同时兼顾并发吞吐、显存利用率及输出正确性。

本轮进入无卡开发阶段，不再将 GPU 实例作为日常研发环境。

二、研发环境与纪律

- 使用平台无卡开机模式开展 Linux 软件开发。
- 保留现有模型、虚拟环境、DTK、源码及安装态补丁。
- 冻结已有可运行版本及自研 MoE Experts Kernel。
- 所有新增开发使用独立 Git 分支。
- 优先复用官方开源实现，不重复建设成熟组件。
- 不再扩大测试台架基础设施。
- 未获授权不得开启 GPU。
- 不得将静态检查或 CPU 测试通过报告为 GPU 适配成功。

首先确认无卡环境的数据、依赖及安装态补丁完整性。

三、P0：历史性能数据与工程基线修复

使用现有日志、Trace 和独立审查报告完成以下工作：

1. 离线分析已有 PyTorch Trace，区分 CPU 调度、Kernel Launch、设备实际忙碌区间、通信和等待时间。
2. 修复 Benchmark 的 Decode TPS 计算错误。
3. 修正台架 TP2 形状，确保 E=256、H=2048、I_full=512、I_rank=256、K=8。
4. 消除计时重复统计及过期硬编码数据。
5. 修复插桩零产出问题，通过 CPU Mock 验证安装、计数、落盘及异常处理。
6. 整理安装态与 Git 源码差异，确保所有有效补丁可复现、可回滚。
7. 撤回未经同口径验证的 6.4ms、2.5ms 性能差额归因。

不再围绕历史错误数据反复推测性能瓶颈。

四、P1：官方高性能算子全面复用

建立 Qwen4 官方实现、FlagOS 实现与当前 gfx936 安装态之间的映射。

重点覆盖：

- MoE Router / TopK / Shared Expert
- GDN Recurrent / Chunk / Conv1D
- QSA Indexer / Sparse Attention
- Gated Residual
- Fused RMSNorm
- LM Head / Sampling
- PLE / N-gram Embedding

检查实际调用路径及 reference.torch 回退原因。

对于官方已有高性能实现，优先完成接口、数据类型、布局及硬件兼容适配。

只有官方实现缺失或确实无法满足性能要求时，才开发 gfx936 专用 Triton/HIP Kernel。

本阶段完成源码适配、CPU 参考实现、接口测试及待 GPU 验收清单。

五、P2：原生执行链优化

不依赖 CUDA Graph，独立开展 Decode 执行链优化。

重点研究：

1. Torch Compile / Inductor 分段编译。
2. Python Custom Op Dispatch 下沉至 C++ 原生执行层。
3. 合并重复的 Router、TopK、Prepare、Finalize 调用。
4. 减少临时 Tensor、重复布局转换及内存分配。
5. 消除不必要的 Host/Device 同步及 D2H。
6. 研究 Persistent Kernel / Monokernel 的 gfx936 可移植性。
7. 研究 TP2 与 PP2 的执行路径差异。

优先进行局部改造，不重写整个 vLLM Runtime。

保持自研 Experts Kernel 不变，除非发现明确的正确性缺陷或新的实测性能瓶颈。

六、P3：MTP 原生投机解码适配

研究并复用 Qwen4 官方 MTP 实现及 vLLM 对应调度机制。

完成以下研发：

1. 核对官方 MTP 权重版本及当前模型权重完整性。
2. 建立 Draft → Verify → Accept/Reject 执行链。
3. 核对 GDN 状态更新、QSA Indexer、KV Cache 和拒绝回滚逻辑。
4. 核对 TP2 通信及 MTP 权重分片。
5. 检查自研 MoE Kernel 对多 Token 验证形状的支持及正确回退。
6. 实现 MTP-1、MTP-2、MTP-3 可配置机制。
7. 编写 CPU Mock 测试，覆盖接受、拒绝、部分接受、EOS、状态回滚及异常处理。

禁止为了支持 MTP 而删除必要模型计算。

本阶段只完成源码研发与 CPU 验证，实际接受率及性能收益留待 GPU 验收。

七、P4：PLE 与显存管理优化

研究约20B参数的 N-gram Embedding 表主机内存卸载方案。

针对当前 UVA 兼容性问题，研究：

- CPU Gather
- Pinned Memory
- 异步 H2D
- 独立 Stream
- 提前预取
- 双缓冲
- 计算与数据传输重叠

以官方实现及当前模型语义为依据，保留 GPU 驻留作为稳定回退方案。

目标是在不降低权重精度的情况下释放显存，为 MTP、长上下文及并发推理提供空间。

八、P5：CUDA Graph 可选研发

CUDA Graph 不再作为项目主线阻塞项。

保留专项研究，但必须：

1. 优先研究官方 Hygon 原生扩展。
2. 核对 PyTorch ABI 与 DTK 兼容性。
3. 恢复并验证正确的 weak_ref_tensor 生命周期语义。
4. 禁止使用未经验证的原始指针包装方案进入生产路径。
5. 优先验证单层子图及局部 Graph Capture。
6. 评估 Graph 对 KV Cache、显存及并发能力的影响。

已有原生崩溃的实验补丁必须隔离，不得默认启用。

即使 CUDA Graph 暂时无法实现，P1–P4 仍然独立推进。

九、P6：官方模型输出协议与正确性

恢复并核对：

- 官方 Tokenizer。
- 官方控制 Token。
- 对话模板及默认 System Prompt。
- Thinking / Non-thinking 模式。
- EOS 和生成终止逻辑。
- 输出解析机制。

建立同一 Token ID、相同权重精度及相同采样策略的 Transformers/vLLM 数值对照测试。

不得仅依据 API 返回 200 或能够生成 Token 判断模型适配正确。

十、无卡开发验收门禁

每项研发必须提供：

- 实际源码及 Git Commit。
- 官方实现来源。
- CPU 单元测试结果。
- 接口、形状及边界验证。
- 待 GPU 验证事项。
- 可复现测试命令。
- 回滚方案。

禁止仅提交研究报告而没有实际代码成果。

禁止在没有硬件实测的情况下宣称性能提升。

十一、GPU 集中验收计划

所有无卡开发成果通过独立代码审查后，再申请 GPU 验收窗口。

第一阶段：单卡验证。

验证原生算子、Triton Kernel、FlagGems 分发、MTP 所需基础算子及局部 Graph。

第二阶段：双卡验证。

验证 TP2、RCCL、真实 MoERunner、GDN/QSA 模块及归约后的数值正确性。

第三阶段：完整模型验收。

按照相同测试条件，逐项对比：

- 原始 Transformers 基线
- vLLM Eager
- vLLM Compile
- 原生执行链优化
- MTP-1/2/3
- 可选 CUDA Graph

禁止同时开启全部优化后无法区分收益来源。

测试完成后立即切回无卡模式。

十二、性能里程碑

- L1：超过原 Transformers 5.19 tok/s 基线。
- L2：挑战 10 tok/s。
- L3：挑战 20 tok/s。
- L4：结合 MTP 挑战 30–50 tok/s。

上述为研发挑战目标，不是硬件性能承诺。

最终以真实单请求稳态 Decode、TTFT、TPOT、并发吞吐、显存、正确性及稳定性共同验收。

十三、立即执行

现在进入无卡开发模式。

优先完成 P0，并行开展 P1、P2、P3 和 P6。

P4、P5 可进行独立技术研究，但不得阻塞其他研发任务。

主 Agent 负责技术路线、代码集成和任务调度，子 Agent 分别负责独立模块，审查 Agent 负责证据与正确性验收。

不重复制定规划，不反复要求用户确认普通开发事项，直接开展源码研发。

只有需要开启 GPU、产生额外费用或实施重大破坏性修改时，才申请用户授权。