#!/usr/bin/env python3
"""C06 Roofline analytical model (offline, no device, no weights).

Reproduces the per-card TP2 arithmetic-strength figures behind
``acceptance/reports/roofline_model.md``.

Status discipline:
  * This is an **analytical upper-bound / static estimate**, NOT a measured
    throughput number. No GPU/DCU is opened, no checkpoint is loaded.
  * Peak compute and HBM bandwidth for this gfx936/BW1000 SKU are marked
    ``N/A（无公开规格）`` where no public spec pins them; nothing here is an
    invented benchmark.

Shapes come from the formal model config (see
``acceptance/model/formal_config.py`` and ``acceptance/memory/budget.py``):
  H=2048, V=248320, L=40, E=256, top-k=8, I=512, Is=512,
  attn heads=16, head_dim=256, KV heads=2,
  linear Ki=16*128=2048, Vi=32*128=4096, TP=2, BF16 (2 B/elem).

Usage:
  python3 roofline_model.py [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import os

# ---------------------------------------------------------------------------
# Baseline config (text_config snapshot; mirrors formal_config.py)
# ---------------------------------------------------------------------------

H = 2048
V = 248320
L = 40
E = 256
TOPK = 8
I = 512
IS = 512
NH = 16
HEAD_DIM = 256
NKV = 2
KI = 16 * 128
VI = 32 * 128
TP = 2
BF16 = 2

Q = NH * HEAD_DIM
KV = NKV * HEAD_DIM
IP = I // TP
ISP = IS // TP
QP = Q // TP
KVP = KV // TP
VP = V // TP
MIB = 1 << 20


def _row(op: str, flops: int | float, bytes_: int | float, note: str = "") -> dict:
    ai = round(flops / bytes_, 3) if bytes_ else None
    return {
        "op": op,
        "flops": flops,
        "bytes": bytes_,
        "ai_flops_per_byte": ai,
        "flops_mf": round(flops / 1e6, 3),
        "bytes_mib": round(bytes_ / MIB, 3),
        "note": note,
    }


def compute() -> dict:
    rows: list[dict] = []

    # 1. MoE grouped GEMM: routed (top-k experts) + shared + router, one token,
    #    one layer, per card (intermediate partitioned by TP).
    routed_fl = TOPK * 6 * H * IP
    routed_by = TOPK * 3 * H * IP * BF16
    shared_fl = 6 * H * ISP
    shared_by = 3 * H * ISP * BF16
    router_fl = 2 * H * E
    router_by = H * E * BF16
    rows.append(_row(
        "MoE grouped GEMM (routed+shared+router, per token, per card)",
        routed_fl + shared_fl + router_fl,
        routed_by + shared_by + router_by,
        f"routed {TOPK} experts: {routed_fl/1e6:.2f} MF / {routed_by/MIB:.2f} MiB; "
        f"shared {shared_fl/1e6:.2f} MF / {shared_by/MIB:.2f} MiB; router {router_fl/1e6:.2f} MF",
    ))

    # 2. Dense GEMM: QKV column / O row projection, one token, per card.
    q_fl = 2 * H * QP
    q_by = H * QP * BF16
    rows.append(_row(
        "Dense GEMM (QKV/O projection, per token, per card)", q_fl, q_by,
        f"Q proj H->{QP}; O proj {QP}->H; symmetric"))

    # 3. GEMV decode: lm_head H->V, one token, per card (vocab split).
    g_fl = 2 * H * VP
    g_by = H * VP * BF16
    rows.append(_row(
        "GEMV decode (lm_head H->V, per token, per card)", g_fl, g_by,
        "vocab-dim split; largest single weight stream per token"))

    # 4. QSA full attention, one decoded token, context L, per card (GQA).
    for ctx in (128, 1024, 4096):
        fl = 4 * QP * ctx
        by = 2 * KVP * ctx * BF16
        rows.append(_row(
            f"QSA full attention (context L={ctx}, per token, per card)", fl, by,
            "GQA 2 KV heads; KV read dominates decode"))

    # 5. GDN linear-attention recurrent step, one token, per card.
    params = 2 * H * (KI + VI) / TP
    gdn_fl = 2 * params
    gdn_by = params * BF16
    state_conv = 24576      # conv state bytes/seq (bf16), from budget.py
    state_rec = 1048576     # recurrent state bytes/seq (fp32), from budget.py
    rows.append(_row(
        "GDN linear-attention recurrent step (per token, per card)", gdn_fl, gdn_by,
        f"weight envelope {gdn_by/MIB:.2f} MiB; recurrent state rw "
        f"{state_conv + state_rec} B/seq (conv {state_conv} + rec {state_rec}, fp32)"))

    # 6. RMSNorm over H.
    rows.append(_row("RMSNorm (per token, H=2048)", 5 * H, 3 * H * BF16, "elementwise"))

    # 7. RoPE on Q+K heads.
    el = QP + KVP
    rows.append(_row("RoPE (per token, Q+K heads)", 4 * el, 2 * el * BF16,
                     "elementwise rotary"))

    # 8. Softmax over one attention row of length L.
    for ctx in (128, 1024):
        rows.append(_row(f"Softmax (attention row L={ctx})", 4 * ctx, 2 * ctx * BF16,
                         "elementwise over row"))

    # 9. Engram / PLE n-gram lookup: arithmetic negligible; on-demand gather.
    rows.append(_row(
        "Engram / PLE n-gram lookup (per token)", 0, 0,
        "0.90 GiB table device-resident; on-demand gather; arithmetic negligible vs lookup"))

    # 10. MTP drafter layer: one-layer MoE + Q proj + verify.
    mtp_fl = (routed_fl + shared_fl + router_fl) + 2 * H * QP
    mtp_by = (routed_by + shared_by + router_by) + H * QP * BF16
    rows.append(_row(
        "MTP drafter layer (one extra layer, per token, per card)", mtp_fl, mtp_by,
        "one-layer MoE + Q proj + verify over draft tokens"))

    return {
        "model": "analytical roofline upper-bound; NOT measured throughput",
        "config": {
            "H": H, "V": V, "L": L, "E": E, "topk": TOPK, "I": I, "Is": IS,
            "Q": Q, "KV": KV, "Ki": KI, "Vi": VI, "tp": TP,
            "dtype": "bf16", "bytes_per_elem": BF16,
        },
        "peak_limits": {
            "compute_peak": "N/A（无公开规格）",
            "hbm_bandwidth_peak": "N/A（无公开规格）",
            "note": "gfx936/BW1000 64 GiB SKU 的公开资料未钉死 BF16/FP16 峰值算力与 HBM 带宽；"
                    "结构参数（80 CU、4 SIMD/CU、wavefront 64、≤10 驻留 wave/SIMD、192 KB VGPR/SIMD、"
                    "64 KiB LDS/CU）见 FlagGems gfx936 档案，占用率判断须真机复核。",
        },
        "per_card_tp2": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="C06 offline roofline model")
    ap.add_argument("--json", help="write metrics JSON to this path")
    args = ap.parse_args()
    data = compute()
    text = json.dumps(data, indent=1, ensure_ascii=False)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
