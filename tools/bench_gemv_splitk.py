"""bench_gemv_splitk.py — M=1 GEMV 带宽对照（真机 GPU 上跑）

对照三路：
  torch      : F.linear(bf16) 走 aten（生产若切 hipBLASLt 即此路径上界）
  nt_old     : release/lib_gfx936/libq4gemv_bf16_nt.so（现仓库内旧核）
  nt_splitk  : 本轮新增 libq4gemv_nt_splitk.so

输出每形状的 有效带宽 GB/s、相对 fp32 参考的最大误差、以及 splitk 的 5 次逐位一致性。

用法（GPU 节点）：
  python bench_gemv_splitk.py --lib_old <path/libq4gemv_bf16_nt.so> \
                              --lib_new <path/libq4gemv_nt_splitk.so>
"""
import argparse
import ctypes
import os
import statistics

import torch
import torch.nn.functional as F

# (N, K) —— 取自模型实际层形状（TP2 后单卡）
SHAPES = [
    (2048, 2048),   # qkv / o_proj 类
    (4096, 2048),   # q_proj 全量
    (512, 2048),    # shared expert / mlp
    (256, 2048),    # kv / 小投影
    (2048, 512),    # moe intermediate
    (124160, 2048)  # lm_head TP2 分片
]


def load_new(path):
    lib = ctypes.CDLL(path)
    lib.q4_gemv_bf16_nt_splitk.restype = ctypes.c_int
    lib.q4_gemv_bf16_nt_splitk.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.q4_gemv_splitk_plan.restype = ctypes.c_int
    lib.q4_gemv_splitk_plan.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int)]
    return lib


def load_old(path):
    lib = ctypes.CDLL(path)
    lib.q4_gemv_bf16_nt.restype = ctypes.c_int
    lib.q4_gemv_bf16_nt.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    return lib


def timeit(fn, warmup=20, iters=200):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib_old", default="")
    ap.add_argument("--lib_new", required=True)
    args = ap.parse_args()

    torch.manual_seed(0)
    dev = "cuda"
    new = load_new(args.lib_new)
    old = load_old(args.lib_old) if args.lib_old else None

    print(f"card={torch.cuda.get_device_name(0)}")
    print(f"{'N':>7} {'K':>6} {'S':>2} | {'torch us':>9} {'GB/s':>7} | "
          f"{'old us':>8} {'GB/s':>7} | {'new us':>8} {'GB/s':>7} | "
          f"{'maxerr':>9} {'bit':>4}")
    print("-" * 108)

    for N, K in SHAPES:
        A = torch.randn(1, K, device=dev, dtype=torch.bfloat16)
        W = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.02
        nbytes = (N * K + K + N) * 2

        s = ctypes.c_int(0)
        kper = ctypes.c_int(0)
        rc = new.q4_gemv_splitk_plan(K, N, ctypes.byref(s), ctypes.byref(kper))
        assert rc == 0, rc
        split, kperv = s.value, kper.value

        scratch = torch.empty(split * N, device=dev, dtype=torch.float32)
        out_new = torch.empty(1, N, device=dev, dtype=torch.bfloat16)
        out_old = torch.empty(1, N, device=dev, dtype=torch.bfloat16)
        out_torch = torch.empty(1, N, device=dev, dtype=torch.bfloat16)

        def run_new():
            rc = new.q4_gemv_bf16_nt_splitk(
                A.data_ptr(), W.data_ptr(), out_new.data_ptr(),
                scratch.data_ptr(), 1, K, N, None)
            assert rc == 0, rc

        def run_old():
            if old is None:
                return
            rc = old.q4_gemv_bf16_nt(A.data_ptr(), W.data_ptr(),
                                     out_old.data_ptr(), 1, K, N, None)
            assert rc == 0, rc

        def run_torch():
            out_torch.copy_(F.linear(A, W))

        ref = (A.float() @ W.float().t())[0]

        run_new()
        run_old()
        run_torch()
        torch.cuda.synchronize()

        # 逐位一致性：5 次重跑
        base = out_new.clone()
        bit_ok = True
        for _ in range(5):
            run_new()
            torch.cuda.synchronize()
            if not torch.equal(base, out_new):
                bit_ok = False

        maxerr = (out_new.float()[0] - ref).abs().max().item()
        rel = maxerr / max(ref.abs().max().item(), 1e-6)

        t_torch = timeit(run_torch)
        t_old = timeit(run_old) if old else float("nan")
        t_new = timeit(run_new)

        def gb(ms):
            return nbytes / (ms * 1e-3) / 1e9

        print(f"{N:>7} {K:>6} {split:>2} | {t_torch*1e3:>9.1f} {gb(t_torch):>7.0f} | "
              f"{t_old*1e3:>8.1f} {gb(t_old):>7.0f} | {t_new*1e3:>8.1f} {gb(t_new):>7.0f} | "
              f"{rel:>9.2e} {str(bit_ok):>4}")


if __name__ == "__main__":
    main()
