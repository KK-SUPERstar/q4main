"""BW1000 / gfx936 (HYGON) 硬件描述，运行时注册进 InferSim ``gpu_map``。

口径纪律
--------
本模块**不 fork、不修改上游 InferSim 文件**；只在运行时把硬件描述注册进
``hardware.gpu.gpu_map``。所有字段上方注释写明来源与四档标注
（实测引用 / 实测反推 / 解析推算 / 无依据 N/A）。

来源缩写
~~~~~~~~
- YAML : ``/home/user/hcu-train-simulator/src/hcu_train_simulator/profiles/builtin/bw1000_torch271_dtk2604.yaml``
- ROOF: ``acceptance/reports/roofline_model.md``（C06，本仓历史轮次）
- G4   : ``acceptance/evidence/20261211-003644-G4/perf.json``（prior G4 离线探针，非本专项真机）
- G5   : ``acceptance/evidence/20261211-003656-G5/rccl.json``（RCCL 2.22.3 双卡探针）
- B07  : ``acceptance/reports/b07_model_results.json`` / ``model_structure_audit.md``
"""

import sys

# 上游 InferSim 源码位置（只读导入，禁止写回）。
INFERSIM_PATH = "/home/user/InferSim"
if INFERSIM_PATH not in sys.path:
    sys.path.insert(0, INFERSIM_PATH)

from hardware.gpu import GPU, gpu_map  # noqa: E402


# ---------------------------------------------------------------------------
# 硬件字段（逐条带来源注释）
# ---------------------------------------------------------------------------

# fp16_tflops —— 单卡 BF16/FP16 算力峰值，单位 TFLOPS。
# [实测引用] YAML `operators.gemm` 实测最高 314.56 TFLOPS
#   （键 `part=lm_head,m=37984,n=4096,k=5120`，字段 `tflops`）；
#   次高 298.29 / 296.72 / 290.94 / 279.68。
# [用户指令保守基线] 单卡按 122.5 TFLOPS、双卡 245 TFLOPS 校准。
#   245 / 314.56 ≈ 77.9%，即保守基线相当于 profile 实测峰值的 78%。
#   两套口径并列保留，不静默二选一：预测与预算表同时给出 245 基线与
#   314.56 实测上界。
BW1000_FP16_TFLOPS_SINGLE = 122.5
BW1000_FP16_TFLOPS_DUAL = 245.0
BW1000_PROFILE_PEAK_TFLOPS_MEASURED = 314.56  # [实测引用] YAML operators.gemm 最高值

# fp8_tflops —— [无依据 N/A] YAML 无 FP8 GEMM 条目；本专项负载为 BF16。
# 未在任何公开规格 / 历史实测中钉死 FP8 峰值，留 None，禁止填估算值。
BW1000_FP8_TFLOPS = None

# mem —— 板载 HBM 容量，GiB。
# [实测引用] 本仓 B07 实测 total 63.98 GiB（ROOF §0 / model_structure_audit.md:152）。
# [实测引用] YAML `environment.hardware.hbm_gib = 64`（标称值）。二者并列。
BW1000_MEM_GIB = 63.98
BW1000_MEM_NOMINAL_YAML_GIB = 64

# mem_bw —— HBM 带宽，GB/s。
# [实测引用] BoltOPs 官方 gfx936 实测（BW151 数据，2026-09-20，
#   docs/ops/fused_moe/performance_report*）：HBM copy ceiling = 1.35 TB/s；
#   `hc_combine_norm` 实测 1.22 TB/s = ceiling 的 90%。
# 口径注意：1.35 TB/s 是 **copy ceiling（实测拷贝上限）**，不是 HBM spec 标称
#   带宽；YAML 内仍无 bandwidth 字段，spec 标称值 N/A。
# 交叉锚点：G4 perf.json 大矩阵 GEMV 代理 990.53 / 1191.94 GB/s（非峰值）。
BW1000_MEM_BW_CEILING_GBPS = 1350.0      # copy ceiling，实测引用
BW1000_MEM_BW_MEASURED_GBPS = 1220.0     # hc_combine_norm 实测，ceiling 90%
BW1000_MEM_BW_GBPS = BW1000_MEM_BW_MEASURED_GBPS  # 默认取 90% 实测达成锚点

# nvlink_bw —— 双卡互联（片间）单向有效带宽，GB/s。
# [实测引用] G5 RCCL 2.22.3 双卡 all_reduce 探针（rccl.json）：
#   256MB: 2.4992 ms / 107.41 GB/s；64MB: 0.7211 ms / 93.06 GB/s；
#   1MB: 0.1277 ms / 8.21 GB/s。
# 注：该值为 all_reduce 有效带宽（含规约），且大消息锚点；decode 小消息
# （4 KiB 级）处于延迟受限区，小消息带宽未实测 → N/A，见预算表通信行。
BW1000_NVLINK_BW_GBPS = 107.41  # 256MB 大消息锚点；小消息 N/A
BW1000_NVLINK_BW_SMALL_MSG_GBPS = None  # [无依据 N/A] 4 KiB 级消息未实测

# rdma_bw —— 跨节点 RDMA 单向带宽。[无依据 N/A] 本专项双卡节点内，未实测。
BW1000_RDMA_BW_GBPS = None

# mfu 三档分开（不用单一常数）。档位取值为 [解析推算]，锚点：
#   - 保守 0.20：decode M=1 小矩阵，grouped GEMM 低占用；
#   - 典型 0.35：参照上游既有 gpu_map 小 batch 默认区间；
#   - 理想 0.50：HIP Graph + persistent kernel + 良好 wave 占用。
# 真实 MFU 待真机 rocProfiler 实测；预算表逐档引用。
BW1000_MFU_TIERS = {
    "conservative": 0.20,
    "typical": 0.35,
    "ideal": 0.50,
}
BW1000_MFU_DEFAULT = BW1000_MFU_TIERS["typical"]

# 静态结构（ROOF §1.1，gfx936 档案 + BoltOPs 报告互证）：
#   80 CU，4 SIMD/CU，wavefront 64 lanes，LDS 64 KiB/CU，VGPR 192 KB/SIMD。
BW1000_CU_COUNT = 80
BW1000_SM_VERSION = "gfx936"


def build_bw1000() -> GPU:
    """构造 BW1000 的 GPU 描述；带宽缺失字段以 None 入模。"""
    return GPU(
        fp16_tflops=BW1000_FP16_TFLOPS_SINGLE,
        fp8_tflops=BW1000_FP8_TFLOPS if BW1000_FP8_TFLOPS is not None else 0.0,
        mfu=BW1000_MFU_DEFAULT,
        mem=BW1000_MEM_GIB,
        mem_bw=BW1000_MEM_BW_GBPS,
        nvlink_bw=BW1000_NVLINK_BW_GBPS,
        rdma_bw=BW1000_RDMA_BW_GBPS if BW1000_RDMA_BW_GBPS is not None else 0.0,
        frequency=None,
        num_sm=BW1000_CU_COUNT,
        sm_version=936,
    )


def register():
    """运行时注册 gpu_map['bw1000']；幂等。"""
    gpu_map["bw1000"] = build_bw1000()
    return gpu_map["bw1000"]


# 模块导入即注册，保证 ``gpu_map['bw1000']`` 可直接取用。
register()


if __name__ == "__main__":
    gpu = gpu_map["bw1000"]
    print(f"bw1000 registered: fp16={gpu.fp16_tflops} TFLOPS, mem={gpu.mem} GiB")
    print(f"mem_bw={gpu.mem_bw} GB/s (ceiling {BW1000_MEM_BW_CEILING_GBPS}; BoltOPs 官方实测 90%)")
    print(f"nvlink_bw={gpu.nvlink_bw} GB/s (G5 256MB anchor; small-msg N/A)")
    print(f"MFU tiers={BW1000_MFU_TIERS}")
