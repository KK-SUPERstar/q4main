#!/usr/bin/env python3
# patch_hyperconnection.py — 把 hc_decode_fused 接进生产 hyperconnection.py（R07）
# 幂等：已打过的文件直接跳过。备份 .q4bak 存同目录；受控副本镜像到
# q4main/production_overlay/vllm/models/qwen4_exp/amd/。
import shutil
import sys

VENV = ("/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/"
        "site-packages/vllm/models/qwen4_exp/amd")
TARGET = VENV + "/hyperconnection.py"
OVERLAY = ("/public/home/ac9nhstknb/q4main/production_overlay/"
           "vllm/models/qwen4_exp/amd")
MARK = "hc_decode_fused"

IMPORT_OLD = """from .ops.hc import (
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
)"""
IMPORT_NEW = """from .ops.hc import (
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
)
try:
    from .ops.hc_fused import hc_decode_fused
except Exception:  # .so 缺失/加载失败时融合路径静默禁用，回退原 Triton 路径
    hc_decode_fused = None"""

MIX_OLD = """        if self.use_combine:
            # produce injection logits for combine
            split_sizes = [self.lora_rank, self.hc_count, self.pad_size]
            down_and_injection = self.input_mix_weight_down_block_inject(xn)
            lora, injection, _ = down_and_injection.split(split_sizes, dim=-1)
        else:
            lora = self.input_mix_weight_down(xn)
            injection = None

        lora = hc_silu(lora, self.hc_count)
        gate = self.input_mix_weight_up(lora)  # [M, D]
        block_input = hc_gate_mix(xn, gate, self.hc_count)

        return hidden_states, block_input, injection
"""

MIX_NEW = MIX_OLD.replace(
    """        if self.use_combine:
            # produce injection logits for combine
""",
    """        if hc_decode_fused is not None:
            fused = hc_decode_fused(
                xn,
                (self.input_mix_weight_down_block_inject.weight
                 if self.use_combine else self.input_mix_weight_down.weight),
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.lora_rank,
                self.use_combine,
            )
            if fused is not None:
                block_input, injection = fused
                return hidden_states, block_input, injection

        if self.use_combine:
            # produce injection logits for combine
""")

COMB_OLD = """        if self.use_combine:
            # produce injection logits for combine
            split_sizes = [self.lora_rank, self.hc_count, self.pad_size]
            down_and_injection = self.input_mix_weight_down_block_inject(xn)
            lora, injection, _ = down_and_injection.split(split_sizes, dim=-1)
        else:
            lora = self.input_mix_weight_down(xn)
            injection = None

        lora = hc_silu(lora, self.hc_count)
        gate = self.input_mix_weight_up(lora)  # [M, D]
        block_input = hc_gate_mix(xn, gate, self.hc_count)

        return hidden_states, block_input, injection
"""

COMB_NEW = COMB_OLD.replace(
    """        if self.use_combine:
            # produce injection logits for combine
""",
    """        if hc_decode_fused is not None:
            fused = hc_decode_fused(
                xn,
                (self.input_mix_weight_down_block_inject.weight
                 if self.use_combine else self.input_mix_weight_down.weight),
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.lora_rank,
                self.use_combine,
            )
            if fused is not None:
                block_input, injection = fused
                return hidden_states, block_input, injection

        if self.use_combine:
            # produce injection logits for combine
""")


def main():
    src = open(TARGET, encoding="utf-8").read()
    if MARK in src:
        print("already patched, skip")
        return 0
    assert IMPORT_OLD in src, "import anchor missing"
    n_mix = src.count(MIX_OLD)
    n_comb = src.count(COMB_OLD)
    assert n_mix == 2 and n_comb == 2, f"anchors: mix={n_mix} comb={n_comb}"
    out = src.replace(IMPORT_OLD, IMPORT_NEW)
    out = out.replace(MIX_OLD, MIX_NEW)  # mix 与 combine_and_mix 两处同文，全部替换
    # MIX_NEW 尾部完整保留原块（回退路径），故 COMB_OLD 仍出现 2 次属预期。
    assert out.count("hc_decode_fused(") == 2, "fused dispatch count mismatch"
    assert "return hidden_states, block_input, injection" in out
    shutil.copy2(TARGET, TARGET + ".q4bak")
    open(TARGET, "w", encoding="utf-8").write(out)
    # 受控副本进 q4main 镜像（含 hc_fused.py）
    import os
    os.makedirs(OVERLAY, exist_ok=True)
    open(OVERLAY + "/hyperconnection.py", "w", encoding="utf-8").write(out)
    src_fused = VENV + "/ops/hc_fused.py"
    os.makedirs(OVERLAY + "/ops", exist_ok=True)
    shutil.copy2(src_fused, OVERLAY + "/ops/hc_fused.py")
    print("patched ok")


if __name__ == "__main__":
    sys.exit(main())
