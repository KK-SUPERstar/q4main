"""Same-device check for the fused HC Down GEMV epilogue.

Compares q4_hc_down (split-K fused CG plus /hc SiLU on the LoRA columns) with
the unactivated q4_gemv_bf16_nt_splitk_fused_cg output of the installed
library. Requires one free GPU and the isolated import environment:

    source tools/activate_q4env.sh
    Q4_SINGLE100_SO=<libq4single100.so> python3 tools/q4acc/test_hc_down.py

Exits non-zero on any element mismatch so it can gate a launch.
"""
import ctypes
import os
import sys

import torch

P = ctypes.c_void_p
SP = os.environ["Q4SP"]
PROD = os.environ.get("Q4_GEMV_SO", SP + "/vllm/models/qwen4_exp/amd/lib/"
                      "libq4gemv_nt_splitk_fused.so")
K = 8192
CASES = ((256, 1), (256, 2), (256, 3), (272, 1), (272, 2), (272, 3))


def main():
    prod = ctypes.CDLL(PROD)
    single = ctypes.CDLL(os.environ["Q4_SINGLE100_SO"])
    prod.q4_gemv_splitk_plan.argtypes = [ctypes.c_int, ctypes.c_int,
                                         ctypes.POINTER(ctypes.c_int),
                                         ctypes.POINTER(ctypes.c_int)]
    prod.q4_gemv_splitk_plan.restype = ctypes.c_int
    prod.q4_gemv_bf16_nt_splitk_fused_cg.argtypes = [
        P, P, P, P, P, ctypes.c_int, ctypes.c_int, ctypes.c_int, P]
    prod.q4_gemv_bf16_nt_splitk_fused_cg.restype = ctypes.c_int
    single.q4_hc_down.argtypes = [P, P, P, P, P, ctypes.c_int, ctypes.c_int, P]
    single.q4_hc_down.restype = ctypes.c_int
    stream = torch.cuda.current_stream().cuda_stream
    torch.manual_seed(0)
    failures = 0
    for cols, rows in CASES:
        split, kper = ctypes.c_int(), ctypes.c_int()
        rc = prod.q4_gemv_splitk_plan(K, cols, ctypes.byref(split),
                                      ctypes.byref(kper))
        if rc:
            raise RuntimeError(f"plan failed ({rc}) for cols={cols}")
        x = torch.randn(rows, K, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(cols, K, device="cuda", dtype=torch.bfloat16)
        scratch = torch.empty(split.value * rows * cols, device="cuda",
                              dtype=torch.float32)
        counters = torch.zeros((cols + 7) // 8, device="cuda", dtype=torch.int32)
        raw = torch.empty(rows, cols, device="cuda", dtype=torch.bfloat16)
        fused = torch.empty(rows, cols, device="cuda", dtype=torch.bfloat16)
        rc_raw = prod.q4_gemv_bf16_nt_splitk_fused_cg(
            x.data_ptr(), w.data_ptr(), raw.data_ptr(), scratch.data_ptr(),
            counters.data_ptr(), rows, K, cols, stream)
        rc_fused = single.q4_hc_down(
            x.data_ptr(), w.data_ptr(), fused.data_ptr(), scratch.data_ptr(),
            counters.data_ptr(), rows, cols, stream)
        torch.cuda.synchronize()
        if rc_raw or rc_fused:
            print(f"cols={cols} rows={rows} rc={rc_raw}/{rc_fused} LAUNCH FAIL")
            failures += 1
            continue
        scaled = raw[:, :256].float() * 0.25
        expect = (scaled * torch.sigmoid(scaled)).bfloat16()
        bad = int((fused[:, :256] != expect).sum())
        tail_ok = torch.equal(fused[:, 256:], raw[:, 256:])
        worst = float((fused[:, :256].float() - expect.float()).abs().max())
        print(f"cols={cols} rows={rows} split={split.value} kper={kper.value} "
              f"lora_mismatch={bad}/256*{rows} injection_identical={tail_ok} "
              f"maxabs={worst:.3e}")
        if bad or not tail_ok:
            failures += 1
    print("RESULT", "PASS" if not failures else f"FAIL {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
