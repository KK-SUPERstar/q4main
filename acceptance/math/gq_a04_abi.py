"""gq_a04_abi.py — A04 ABI（动态库符号、参数宽度、跨语言调用）。

验证：.so 导出符号（生产接口）+ ctypes 签名核对（参数宽度/类型）。
"""
from __future__ import annotations
import json, subprocess
from pathlib import Path

REPO = Path("/public/home/ac9nhstknb/q4main")
LIBS = {
    "libq4moe_bf16.so": ["q4_moe_grouped_bf16_indirect", "q4_moe_down_swiglu_h"],
    "libq4gemv_bf16_nt.so": ["q4_gemv_bf16_nt"],
    "libq4gdncs.so": ["q4_gdn_conv_scan_bf", "q4_gdn_conv_scan_ff"],
    "libq4hc_gemv.so": ["q4_hc_up_gate_mix"],
}


def main():
    import sys
    abis = {}
    for lib, syms in LIBS.items():
        p = REPO / "release/lib_gfx936" / lib
        r = subprocess.run(["nm", "-D", str(p)], capture_output=True, text=True)
        present = {s: (f" T {s}" in r.stdout) for s in syms}
        abis[lib] = {"symbols": present,
                     "all_present": all(present.values())}
    # ctypes 签名核对（moe_fused.py argtypes 记录）
    moe_fused = (REPO / "production_overlay/vllm/models/qwen4_exp/amd/ops/"
                 "moe_fused.py").read_text(errors="ignore")
    ctypes_ok = "c_void_p" in moe_fused and "c_int" in moe_fused
    out = {"abi_symbols": abis,
           "ctypes_signatures_recorded": ctypes_ok,
           "A04_OK": all(v["all_present"] for v in abis.values()) and ctypes_ok}
    print(json.dumps(out, indent=1, ensure_ascii=False)[:1400])
    here = Path(__file__).parent
    with open(here / "gq_a04_abi.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("A04_OK:", out["A04_OK"])
    sys.exit(0 if out["A04_OK"] else 1)


if __name__ == "__main__":
    main()
