# GQ 差距分析（GQ_GAP_ANALYSIS）

## 已识别并补齐（本轮）
| 缺口 | 补齐 | 证据 |
|---|---|---|
| A04 ABI 未单独体现 | gq_a04_abi（4 .so 符号+ctypes签名） | A04_OK |
| B02 Weight 未体现 | gq_b02_weight（mini safetensors manifest） | B02_OK |
| B05 Precision 未体现 | gq_b05_precision（RNE/NaN/Inf） | B05_OK |
| C03 Stream 未体现 | gq_c03_stream（Stream/Event） | C03_OK |
| C06 Scheduler 未体现 | gq_c06_scheduler（调度/取消） | C06_OK |
| C08 Lifecycle 未体现 | gq_c08_lifecycle（销毁/重启） | C08_OK |

## 仍存在的差距（真机专项，BLOCKED-HW）
| 差距 | 原因 | 真机验证项 |
|---|---|---|
| RCCL 真实通信 | CPU 无设备 | TP2 AllReduce 实测 |
| Graph capture 实测 | GLIBCXX 阻断 | VLLM_FL_HYGON_GRAPH=1 capture |
| 真实显存峰值 | 无设备 | 0.92 门实测 |
| 带宽/吞吐 | 无设备 | S1-S5 Benchmark |
| SSE 流式 | 无服务 | OpenAI API 实测 |
| Worker 真机生命周期 | 真机关机 | 重启/退出实测 |

## 历史问题对照（用户提示的三类）
1. **算子编译成功但未覆盖全部执行变体** → 已补：prefill/decode/Spec/accept/reject/rollback 变体（mini_e2e+长序列）
2. **代码已实现但未真正接入生产路径** → 已核：full_model_callchain 9点（生产接线证据）；参考实现标 TEST_ONLY
3. **验收脚本误判** → 已防：gq_gate_selftest（假通过拦截）+ 聚合器 raw_decode（防截断误判）
