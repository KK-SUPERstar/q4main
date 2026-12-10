"""Qwen4-35B-A3B 解码端到端延迟仿真图（BW1000/gfx936, TP2, BF16, 单用户 decode）。

复用上游 InferSim 的模块接口与公式，运行时注册 BW1000；额外实现 InferSim
未覆盖的四块：N-gram host 表侧流、MTP 1 层 3 草稿、gated residual 4-stream、
sampling。

口径：四档标注贯穿全部输出 —— 实测引用 / 实测反推 / 解析推算 / N/A。
每个数字在 ``source`` 字段写明出处（YAML 键 / 仓库文件:章节 / 历史 evidence）。

运行：
    python3 qwen4_graph.py            # 打印三档预算摘要
    python3 qwen4_graph.py --json     # 机器可读 JSON 到 stdout
"""

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from typing import Optional

# --- 上游 InferSim 只读导入 -------------------------------------------------
INFERSIM_PATH = "/home/user/InferSim"
if INFERSIM_PATH not in sys.path:
    sys.path.insert(0, INFERSIM_PATH)

from config.model_config import ModelConfig  # noqa: E402
from flops.flops import gemm_flops  # noqa: E402
import bw1000  # noqa: E402  (运行时注册 gpu_map['bw1000'])

CONFIG_PATH = __file__.rsplit("/", 1)[0] + "/qwen4_config.json"

# ---------------------------------------------------------------------------
# 常量与历史锚点（来源见注释）
# ---------------------------------------------------------------------------

BYTES_BF16 = 2
MIB = 1 << 20
GIB = 1 << 30

# [实测引用] ROOF §3.1/§3.2/§3.3/§3.5，acceptance/reports/roofline_model.md
# 每卡 TP2、单 token、BF16 权重流字节（MiB）。
MOBE_MIB_PER_LAYER_CARD = 28.0   # routed 24.0 + shared 3.0 + router 0.75
QSA_W_MIB_PER_LAYER_CARD = 18.0  # 解析推算：Wq8.0+Wk1.0+Wv1.0+Wo8.0（ROOF §3.2 行内 8.0 仅 Q 投影口径）
GDN_W_MIB_PER_LAYER_CARD = 24.0  # ROOF §3.5 包络估计（解析 envelope 64 MiB，见 README 缺口说明）
LMHEAD_MIB = 485.0               # ROOF §3.3（解析 508.56 MiB，差异见缺口清单）

# [实测引用] BoltOPs 官方 gfx936 Fused MoE 全 M 实测表（E256/N512/K2048/topk8/BF16，
# CUDA Graph 计时，单位 µs；docs/ops/fused_moe/performance_report*，BW151 2026-09-20）。
# decode 禁止再用 245 TFLOPS 解析值；按 M 从此表插值。
MOE_US_TABLE = {
    1: 47.5, 2: 69.0, 4: 106.0, 8: 178.0, 16: 285.0, 32: 466.0,
    64: 575.0, 128: 665.0, 1024: 932.0, 4096: 1612.0, 16384: 4260.0,
}
# MTP 平均接受 token/步（参考值，本模型实测 N/A；vLLM B300 口径 2.25）。
MTP_ACCEPT_TOKENS = 2.25

# [实测引用] 小 M 实测算力（BoltOPs 表反推）：M=1 ~1.4 TFLOPS；M=4 ~2.5 TFLOPS。
MOE_TFLOPS_M1 = 1.4
MOE_TFLOPS_M4 = 2.5

# [实测引用] HBM：copy ceiling 1.35 TB/s；hc_combine_norm 实测 1.22 TB/s（90%）。
MEM_BW_CEILING_GBPS = 1350.0
MEM_BW_MEASURED_GBPS = 1220.0

# [实测引用] G4 perf.json：大矩阵 GEMV 有效带宽代理（非峰值）
G4_PROXY_GBPS = (990.53, 1191.94)

# [实测引用] G5 rccl.json：双卡 RCCL 2.22.3 all_reduce
RCCL_ANCHOR = {
    "1MB_ms": 0.1277, "1MB_gbps": 8.21,
    "64MB_ms": 0.7211, "64MB_gbps": 93.06,
    "256MB_ms": 2.4992, "256MB_gbps": 107.41,
}

# [解析推算] 三档有效 HBM 带宽（GB/s）。锚实测 1220 GB/s（ceiling 1350）折算；
# 小 M 下 kernel 受带宽/launch 限制，达成率低于大 GEMV 代理。
BW_TIERS_GBPS = {"conservative": 450.0, "typical": 750.0, "ideal": 1050.0}
# [解析推算] 三档 GEMM MFU（见 bw1000.BW1000_MFU_TIERS）
MFU_TIERS = bw1000.BW1000_MFU_TIERS
# [解析推算] 三档单次 kernel launch 开销（µs）。硬结论见 predictions.md。
LAUNCH_US_TIERS = {"conservative": 8.0, "typical": 5.0, "ideal": 3.0}
# [实测引用-静态推算] fusion_opportunities.md §1.7：10×31 + 30×30 + 8 = 1218
LAUNCHES_PER_STEP = 1218

# 双卡保守算力基线 TFLOPS（用户指令）；YAML 实测上界 314.56 并列。
PEAK_FP16_DUAL_TFLOPS = 245.0
PROFILE_PEAK_TFLOPS_MEASURED = 314.56

# [实测引用] G4 moe_M1 有效带宽仅 1.60 GB/s（当前内核 launch/延迟受限，非带宽受限）
MOE_M1_EFFECTIVE_GBPS = 1.60


@dataclass
class BudgetRow:
    module: str
    ms: float
    basis: str            # 实测引用 / 实测反推 / 解析推算 / N/A
    source: str
    bottleneck: bool = False
    detail: dict = field(default_factory=dict)


def load_config(config_path: str = CONFIG_PATH) -> ModelConfig:
    return ModelConfig(config_path)


def _gib(mib: float) -> float:
    return mib * MIB / GIB


class Qwen4Graph:
    """逐模块取时间 / 带宽 / 显存的解码仿真图。"""

    def __init__(self, config: ModelConfig, context_len: int = 2048):
        self.cfg = config
        self.L = context_len
        self.H = config.hidden_size
        self.Lqsa = config.num_full_attn_layers
        self.Lgdn = config.num_linear_attn_layers
        self.Lall = config.num_hidden_layers
        self.Ip = config.intermediate_size // 2          # TP2
        self.Isp = config.shared_expert_intermediate_size // 2
        self.topk = config.num_experts_per_tok
        self.E = config.num_routed_experts

    # ----- 形状侧的字节 / FLOPs（解析推算） -------------------------------

    def moe_weight_bytes(self) -> int:
        """40 层 MoE 激活专家权重流，单卡字节（decode M=1）。"""
        per_layer = MOBE_MIB_PER_LAYER_CARD * MIB
        return int(per_layer * self.Lall)

    def qsa_weight_bytes(self) -> int:
        return int(QSA_W_MIB_PER_LAYER_CARD * MIB * self.Lqsa)

    def gdn_weight_bytes(self) -> int:
        return int(GDN_W_MIB_PER_LAYER_CARD * MIB * self.Lgdn)

    def lmhead_bytes(self) -> int:
        return int(LMHEAD_MIB * MIB)

    def qsa_kv_bytes(self) -> int:
        """QSA KV 读取，单卡，上下文 L。TP2 切 KV 头：2/2=1 头/卡。"""
        kv_heads_per_card = self.cfg.num_key_value_heads // 2
        return int(2 * kv_heads_per_card * self.cfg.head_dim * BYTES_BF16 * 2 * self.L)

    def gdn_state_bytes(self) -> int:
        """GDN 递归态单序列字节（FP32 状态 + conv 态），ROOF §3.5。"""
        # conv 24 KiB + ssm 1.0 MiB / 层（ROOF §3.5）；×30 层。
        per_layer = (24 * 1024) + (1.0 * MIB)
        return int(per_layer * self.Lgdn)

    def moe_flops(self) -> float:
        """MoE 算力，单卡 FLOPs，单 token。"""
        per_expert_up_gate = gemm_flops(1, self.H, self.Ip)
        per_expert_down = gemm_flops(1, self.Ip, self.H)
        routed = self.topk * (per_expert_up_gate + per_expert_down)
        shared = (per_expert_up_gate + per_expert_down)
        return routed + shared

    def qsa_flops(self) -> float:
        q = gemm_flops(1, self.H, self.cfg.num_attention_heads // 2 * self.cfg.head_dim)
        o = gemm_flops(1, self.cfg.num_attention_heads // 2 * self.cfg.head_dim, self.H)
        core = 2 * (gemm_flops(1, self.cfg.num_attention_heads // 2 * self.cfg.head_dim, self.L))
        return q + o + core

    def gdn_flops(self) -> float:
        return 2 * gemm_flops(1, self.H, self.cfg.linear_num_value_heads * self.cfg.linear_value_head_dim)

    def lmhead_flops(self) -> float:
        return gemm_flops(1, self.H, 248320 // 2)

    # ----- 分模块预算 -----------------------------------------------------

    def decode_budget(self, tier: str) -> list[BudgetRow]:
        # 带宽口径：GB/s 按十进制 1e9 B/s（与 InferSim gpu.mem_bw 同口径）。
        bw_bps = BW_TIERS_GBPS[tier] * 1e9
        mfu = MFU_TIERS[tier]
        peak = PEAK_FP16_DUAL_TFLOPS * 1e12 * mfu  # 双卡聚合有效算力
        rows: list[BudgetRow] = []

        # 1. MoE grouped GEMM（T3 BoltOPs 实测 M-µs 表插值；禁止用 245 TFLOPS 解析值）
        moe_bytes = self.moe_weight_bytes()
        # 口径修正：MTP drafter 是 1 层 MTP head，草稿只计 1 层，不乘 40；验证步按 40 层。
        t_draft = 1 * MOE_US_TABLE[1] / 1000.0           # 草稿：1 层 MTP head, M=1
        t_verify = self.Lall * MOE_US_TABLE[4] / 1000.0  # 验证：40 层, M=4
        t_moe_blend = (t_draft + t_verify) / MTP_ACCEPT_TOKENS
        rows.append(BudgetRow(
            "MoE grouped GEMM（verify 40 层 M=4 + draft 1 层 M=1，按接受 2.25 折算）",
            round(t_moe_blend, 4),
            "实测引用",
            "BoltOPs 官方表 E256/N512/K2048/topk8/BF16：M=1 47.5µs、M=4 106µs；"
            f"验证步 {t_verify:.3f} ms（40 层）+ 草稿 {t_draft:.4f} ms（1 层 MTP head），"
            f"÷ 接受 {MTP_ACCEPT_TOKENS}；CUDA Graph 计时，不含 JIT/routing/shuffle",
            detail={"draft_ms": round(t_draft, 4), "verify_ms": round(t_verify, 4),
                    "accept": MTP_ACCEPT_TOKENS, "bytes": moe_bytes},
        ))

        # 2. MoE 算力定性：小 M 矩阵核利用率极低，带宽/launch 主导
        rows.append(BudgetRow(
            "MoE 算力定性（小 M 利用率）",
            0.0,
            "实测反推",
            f"表反推：M=1 ~{MOE_TFLOPS_M1} TFLOPS、M=4 ~{MOE_TFLOPS_M4} TFLOPS，远低于 245 TFLOPS 峰值；"
            "decode 带宽/launch 主导；M=4096 反推 ~13 TFLOPS 仍受带宽限制",
            detail={"tflops_m1": MOE_TFLOPS_M1, "tflops_m4": MOE_TFLOPS_M4},
        ))

        # 3. QSA 权重 + KV 读取
        qsa_w = self.qsa_weight_bytes()
        t_qsa_w = qsa_w / bw_bps * 1000.0
        kv = self.qsa_kv_bytes()
        t_kv = kv / bw_bps * 1000.0
        rows.append(BudgetRow(
            "QSA 投影权重流（10 层）",
            round(t_qsa_w, 4),
            "解析推算",
            "形状解析：Wq/Wk/Wv/Wo，单卡 TP2；带宽档位同 MoE",
            detail={"bytes": qsa_w},
        ))
        rows.append(BudgetRow(
            "QSA KV 读取（含 top-512 block 稀疏选块）",
            round(t_kv, 4),
            "解析推算",
            f"KV={kv} B/单 token@L={self.L}；选块收益（只扫 top-512 blocks）与选块本身路由开销未实测 → N/A",
            detail={"kv_bytes": kv, "sparse_select_overhead": "N/A"},
        ))

        # 4. GDN 权重流 + 固定状态读写（无 KV）
        gdn_w = self.gdn_weight_bytes()
        t_gdn_w = gdn_w / bw_bps * 1000.0
        state = self.gdn_state_bytes()
        t_state = 2 * state / bw_bps * 1000.0  # 读+写
        rows.append(BudgetRow(
            "GDN 权重流（30 层）",
            round(t_gdn_w, 4),
            "解析推算",
            "ROOF §3.5 24.0 MiB/层/卡包络；解析 envelope 64 MiB 待真机核对",
            detail={"bytes": gdn_w},
        ))
        rows.append(BudgetRow(
            "GDN 递归态读写（固定状态，无 KV cache）",
            round(t_state, 4),
            "解析推算",
            "ROOF §3.5：conv 24 KiB + ssm 1.0 MiB FP32/层；状态 dtype FP32（config mamba_ssm_dtype）",
            detail={"state_bytes": state},
        ))

        # 5. lm_head 权重流（单 token 最大一次性权重流）
        lmh = self.lmhead_bytes()
        t_lmh = lmh / bw_bps * 1000.0
        rows.append(BudgetRow(
            "lm_head 权重流（H→V_p 词表分片）",
            round(t_lmh, 4),
            "解析推算",
            "ROOF §3.3 485.0 MiB；G4 gemv 代理 990.53/1191.94 GB/s",
            detail={"bytes": lmh},
        ))

        # 6. N-gram host 表侧流传输（InferSim 未覆盖，本图新增）
        # 每 token 候选查表结果的 host→device 传输；消息大小 N/A。
        # 锚点：PCIe 串行往返 20–50 µs/次（任务口径，未在本仓实测）。
        ngram_roundtrip_us = {"conservative": 50.0, "typical": 30.0, "ideal": 20.0}[tier]
        t_ngram = ngram_roundtrip_us / 1000.0
        rows.append(BudgetRow(
            "N-gram host 表侧流（host→device，预取流水）",
            round(t_ngram, 4),
            "N/A",
            "表 20B 参数 / BF16 41GB 驻 host（任务 E）；单次 PCIe 往返 20–50µs 为任务口径锚点，传输字节数与 PCIe 代际 N/A；必须流水/预取，串行化见 predictions 边界",
            detail={"roundtrip_us": ngram_roundtrip_us, "bytes_per_token": "N/A"},
        ))

        # 7. Kernel launch（静态推算 1218 次/step）
        launch_us = LAUNCH_US_TIERS[tier]
        t_launch = LAUNCHES_PER_STEP * launch_us / 1000.0
        rows.append(BudgetRow(
            f"Kernel launch（{LAUNCHES_PER_STEP} 次/step）",
            round(t_launch, 4),
            "实测反推",
            "次数：fusion_opportunities.md §1.7 静态推算 10×31+30×30+8=1218；单次 µs 档位为解析推算；无 rocProfiler 实测",
            detail={"launches": LAUNCHES_PER_STEP, "launch_us": launch_us},
        ))

        # 8. 逐元素 / norm / SiLU。
        # 口径说明：YAML non_gemm 原始锚点（elements / mean_ms）单位标注存在内部
        # 矛盾（见 README 缺口清单 #E1），本仓无 decode 侧逐元素吞吐实测；故本行
        # 标 N/A，时间取解析占位 0.3 ms/step，不用锚点反推效率冒充实测。
        elems_per_token = 40 * (2 * 3 * self.H + (self.topk + 1) * self.Ip)
        t_elem = {"conservative": 0.5, "typical": 0.3, "ideal": 0.2}[tier]
        rows.append(BudgetRow(
            "逐元素算子（RMSNorm / SiLU / residual add）",
            t_elem,
            "N/A",
            "YAML non_gemm 原始锚点：swiglu 5.0e7 elem/3.482ms、residual_dropout_add 1.7e7/0.477ms、rope 2.1e7/0.838ms、gdn_qk_l2norm 4.2e6/1.047ms；0.245–0.295 ms/算子固定下界来自训练 harness 含每算子同步，不能直接当 decode launch 成本；decode 侧吞吐 N/A",
            detail={"elems_est": elems_per_token, "fixed_overhead_lower_bound_ms": 0.25},
        ))

        # 9. TP2 AllReduce（每层 attn 后 + MoE 后各一次）
        ar_bytes = self.H * BYTES_BF16  # 4096 B/token
        ar_count = 2 * self.Lall
        # 小消息带宽 N/A；G5 最近锚点 1MB 8.21 GB/s。延迟档位为解析推算。
        ar_us = {"conservative": 20.0, "typical": 10.0, "ideal": 5.0}[tier]
        t_ar = ar_count * ar_us / 1000.0
        rows.append(BudgetRow(
            f"TP2 AllReduce（{ar_count} 次/step）",
            round(t_ar, 4),
            "N/A",
            f"消息 {ar_bytes} B/token；G5 rccl.json：1MB 0.1277ms/8.21 GB/s、64MB 93.06、256MB 107.41；4 KiB 级小消息延迟未实测，档位为解析推算",
            detail={"ar_count": ar_count, "ar_bytes": ar_bytes, "ar_us": ar_us},
        ))

        # 10. Gated residual 4-stream（InferSim 未覆盖，本图新增）
        rows.append(BudgetRow(
            "Gated residual 4-stream（rank-256 门控）",
            0.1,
            "N/A",
            "4 streams × rank-256 门控（任务 E）；无实测开销，0.1 ms 为解析占位，待真机",
            detail={"streams": 4, "lowrank": 256},
        ))

        # 11. Sampling（top-p / argmax over vocab）
        rows.append(BudgetRow(
            "Sampling（top-p / argmax 248320 词表）",
            0.1,
            "N/A",
            "采样内核无实测；0.1 ms 解析占位；lm_head 算力已单列",
            detail={},
        ))

        # 12. MTP 1 层 3 草稿（不计入生成速度，单列）
        rows.append(BudgetRow(
            "MTP 草稿验证（1 层 3 位置，不计入生成速度）",
            4.0,
            "N/A",
            "vLLM B300 FP8 参考：每步验证 4 positions ≈4ms（不可直接搬）；本仓 MTP 实测 N/A；接受率单列",
            detail={"draft_tokens": 3, "excluded_from_speed": True},
        ))

        return rows

    def summary(self, tier: str) -> dict:
        rows = self.decode_budget(tier)
        main_rows = [r for r in rows if not r.detail.get("excluded_from_speed")]
        total_ms = sum(r.ms for r in main_rows)
        tok_s = 1000.0 / total_ms if total_ms > 0 else float("inf")
        ranked = sorted(main_rows, key=lambda r: -r.ms)
        return {
            "tier": tier,
            "context_len": self.L,
            "total_ms_per_token": round(total_ms, 4),
            "single_user_tok_s": round(tok_s, 2),
            "aggregate_tok_s_tp2": round(tok_s * 2, 2),
            "mfu": MFU_TIERS[tier],
            "effective_hbm_gbps": BW_TIERS_GBPS[tier],
            "launch_us": LAUNCH_US_TIERS[tier],
            "rows": [asdict(r) for r in rows],
            "top5": [
                {"module": r.module, "ms": r.ms, "share": round(r.ms / total_ms, 4)}
                for r in ranked[:5]
            ],
        }


def build_budget(config_path: str = CONFIG_PATH, context_len: int = 2048) -> dict:
    cfg = load_config(config_path)
    graph = Qwen4Graph(cfg, context_len=context_len)
    return {tier: graph.summary(tier) for tier in ("conservative", "typical", "ideal")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--context", type=int, default=2048)
    ap.add_argument("--dump", type=str, default=None, help="write budget JSON to path")
    args = ap.parse_args()

    out = build_budget(context_len=args.context)
    if args.dump:
        with open(args.dump, "w") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        for tier, s in out.items():
            print(f"[{tier}] {s['total_ms_per_token']} ms/token | "
                  f"single {s['single_user_tok_s']} tok/s | TP2 agg {s['aggregate_tok_s_tp2']} tok/s")
            for r in s["top5"]:
                print(f"  {r['ms']:7.3f} ms ({r['share']*100:5.1f}%) {r['module']}")


if __name__ == "__main__":
    main()
