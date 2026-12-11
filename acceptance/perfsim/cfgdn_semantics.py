#!/usr/bin/env python3
"""cfgdn_semantics.py — GDN C 级持久化的适用域审计与收益归属（2026-12-11 整改）。

问题（用户 2026-12-11 指出）：q4_gdn_decode_c 一次 launch 跑 T 步，每步读
q[t]/k[t]/v[t]/beta[t]/g[t]。普通自回归 decode 中，第 t+1 个 token 的 q/k/v 必须等
第 t 步走完 40 层 + LM head + sampling 才存在，故 T 只能为 1，**跨步 launch 摊销为 0**。
把 T 步循环的收益计入单 token decode 预算，是口径错误。

三方向严格区分（收益不可混用）：
  C1 单 token、单层内多阶段融合   —— conv1d 与 scan 合为 1 次发射，T=1，真实单 token 收益
  C2 已知多 token 循环状态计算     —— MTP verify(T=k+1) / prefill chunk，T>1 合法
  C3 完整模型跨 token 设备端执行   —— 需设备端 sampling + 全模型持久化，可行性研究

本脚本给出：各方向的 launch 数、可摊销步数、单 token 折算收益，以及
「C 是否可计入单 token decode」的判定。全部为解析核算，不含 GPU 实测。
"""
import json
import os

LAUNCH_US = 4.0          # UNMEASURED 解析假设
LAYERS_GDN = 30
PER_LAYER_S0 = 26        # 现状：层内 conv 与 scan 分开
PER_LAYER_C1 = 25        # conv+scan 融合后
PER_LAYER_B = 12         # B 级（状态更新+输出融合）后
TOK_S_BASE = {"weight_ms": 3.1376, "elem_ms": 0.300, "other_ms": 0.330}
QSA_N = 250              # 10 层 × 25
HEAD_N = 8


def fixed_ms():
    return TOK_S_BASE["weight_ms"] + TOK_S_BASE["elem_ms"] + TOK_S_BASE["other_ms"]


def launches(gdn_per_layer):
    return gdn_per_layer * LAYERS_GDN + QSA_N + HEAD_N


def tok_s(n, per_us=None):
    per = LAUNCH_US if per_us is None else per_us
    total = n * per / 1000.0 + fixed_ms()
    return round(1000.0 / total, 2), round(total, 3)


def main():
    out = {"launch_us": LAUNCH_US, "launch_us_status": "UNMEASURED",
           "fixed_ms": round(fixed_ms(), 4), "directions": {}, "verdict": {}}

    # ---- C1：单 token，层内 conv+scan 融合（T=1）
    n_s0 = launches(PER_LAYER_S0)
    n_c1 = launches(PER_LAYER_C1)
    t_s0, ms_s0 = tok_s(n_s0)
    t_c1, ms_c1 = tok_s(n_c1)
    out["directions"]["C1_single_token_intra_layer"] = {
        "T": 1,
        "launch_before": n_s0, "launch_after": n_c1,
        "delta_launch": n_s0 - n_c1,
        "delta_ms": round((n_s0 - n_c1) * LAUNCH_US / 1000.0, 3),
        "tok_s_before": t_s0, "tok_s_after": t_c1,
        "valid_for_single_token": True,
        "note": "conv1d+scan 合并为一次发射，与 q4_gdn_conv_scan 实现一致；这是 C1 的全部收益",
    }

    # ---- C2：已知多 token（MTP verify，T = k+1）----
    # 2026-12-11 二次修正（用户复算指正）：verify 是批量前向，GEMM/逐元素类
    # 算子一次 launch 吃整批，只有因果 conv 与递推 scan 逐 token 串行。
    #   GDN verify 无 C = 300(批量) + 30(conv) + 30T(scan)
    #   GDN verify 有 C = 300 + 30 + 30（C 内核一次 launch 跑 T 步）
    # C 真实收益 = 30(T−1) 次发射。旧口径"T×12×30 → 12×30，省 4.32 ms"高估
    # 9~15 倍；旧"折每 token"一律除以 1.7 也是错的（应除以几何和 E[N]=Σa^i）。
    c2 = {}
    for k in (1, 2, 3, 4):
        T = k + 1
        before = 330 + 30 * T          # 无 C：批量 300 + conv 30 + scan 30T
        after = 360                     # 有 C：批量 300 + conv 30 + C 30
        saved = before - after          # = 30(T-1)
        e07 = sum(0.7 ** i for i in range(k + 1))
        c2[f"k={k}"] = {
            "T": T,
            "gdn_verify_launch_before": before, "gdn_verify_launch_after": after,
            "saved_launch_per_step": saved,
            "saved_ms_per_step_4us": round(saved * LAUNCH_US / 1000.0, 3),
            "saved_ms_per_step_2p4us": round(saved * 2.4 / 1000.0, 3),
            "E_N_at_a07": round(e07, 4),
            "saved_ms_per_token_at_a07": round(saved * 2.4 / 1000.0 / e07, 4),
            "old_claimed_ms_per_step_4p32_for_k3": "作废（旧口径 4.32 ms 系 T×12×30 错误对比）",
            "requires_state_snapshot_rollback": True,
        }
    out["directions"]["C2_known_multi_token_verify"] = c2

    # ---- C3：完整模型跨 token 设备端执行
    out["directions"]["C3_cross_token_device_loop"] = {
        "T": ">1 需设备端 sampling",
        "blocker": "下一 token 的输入依赖 LM head + sampling 结果；sampling 在主机侧完成则 T 必为 1",
        "status": "可行性研究，不计收益",
        "requires": ["设备端 argmax/sampling", "全模型持久化或 device-side graph 再入", "KV/GDN/PLE 状态一致性"],
    }

    # ---- 判定：C 不能计入单 token
    per_layer_c_claimed = 1     # v1 仿真里 C 把 gdn 压到 1 次/层
    n_c_claimed = launches(per_layer_c_claimed)
    t_claim, ms_claim = tok_s(n_c_claimed, per_us=LAUNCH_US * 0.6)
    out["verdict"] = {
        "c_countable_in_single_token_decode": False,
        "reason": "T=1 时 C 级与单步内核等价，跨步摊销恒为 0；v1 joint_sim 的 C/C+Graph 两行作废",
        "v1_claimed_tok_s_C_graph": 206.48,
        "v1_claim_invalid": True,
        "single_token_ceiling_without_C": {
            "B_plus_convscan_ms": tok_s(launches(PER_LAYER_B - 1))[1],
            "B_plus_convscan_tok_s": tok_s(launches(PER_LAYER_B - 1))[0],
            "note": "单 token 无 MTP 的实际上界（解析，UNMEASURED launch）",
        },
    }

    print("=== C1 单 token 层内融合 ===")
    d = out["directions"]["C1_single_token_intra_layer"]
    print(f"  {d['launch_before']} -> {d['launch_after']} 次, 省 {d['delta_ms']} ms/step, "
          f"{d['tok_s_before']} -> {d['tok_s_after']} tok/s")
    print("=== C2 已知多 token（MTP verify，二次修正口径）===")
    for kk, v in c2.items():
        print(f"  {kk}: T={v['T']} GDN verify {v['gdn_verify_launch_before']} -> {v['gdn_verify_launch_after']}, "
              f"省 {v['saved_launch_per_step']} 次 = {v['saved_ms_per_step_4us']} ms/step(4us) | "
              f"{v['saved_ms_per_step_2p4us']} ms/step(2.4us), "
              f"折 {v['saved_ms_per_token_at_a07']} ms/token @E[N]={v['E_N_at_a07']}")
    print("=== 判定 ===")
    print("  C 可计入单 token decode:", out["verdict"]["c_countable_in_single_token_decode"])
    print("  单 token 上界(B+convscan):", out["verdict"]["single_token_ceiling_without_C"])

    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cfgdn_semantics.json")
    json.dump(out, open(p, "w"), indent=1, ensure_ascii=False)
    print("written", p)


if __name__ == "__main__":
    main()
