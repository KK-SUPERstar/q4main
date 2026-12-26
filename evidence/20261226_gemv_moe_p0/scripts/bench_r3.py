#!/usr/bin/env python3
"""Round-3 GEMV microbenchmark + fixed MoE phase profile. Runs on GPU 0 only (prod stopped)."""
import ctypes, json, os, statistics, sys, time
from pathlib import Path
import torch

E4 = Path("/root/q4-release/evidence/20261226_moe_gemv_p0")
sys.path.insert(0, str(E4 / "scripts"))
import bench_moe_gemv as bm

OUT_JSON = E4 / "results/microbench_r3.json"
OPT_R3 = os.environ.get("OPT_R3_SO", str(E4 / "build/libgemv_opt_r3.so"))
PROF_MOE = os.environ.get("MOE_PROF_SO", str(E4 / "build/libmoe_prof.so"))

P = ctypes.c_void_p
I = ctypes.c_int

def save(res):
    tmp = OUT_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=2))
    tmp.replace(OUT_JSON)

def main():
    torch.cuda.set_device(int(os.environ.get("BENCH_DEV", "0")))
    torch.cuda.init()
    dev = "cuda"
    x = torch.ones(1024, device=dev); torch.cuda.synchronize(); del x
    res = {"meta": {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "done": False}}

    base_lib = ctypes.CDLL(bm.PROD_GEMV)
    opt_lib = ctypes.CDLL(OPT_R3)
    bm.bind_gemv(base_lib, False)
    bm.bind_gemv(opt_lib, True)
    st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    shapes = [
        ("attn_hc_down",   8192,  272, 40),
        ("attn_hc_up",      256, 8192, 40),
        ("gdn_qkvz",       2048, 6144, 30),
        ("gdn_ba",         2048,   64, 30),
        ("attn_out_proj",  2048, 2048, 40),
        ("qsa_qkv",        2048, 4608, 10),
        ("qsa_index_qk",   2048,  640, 10),
    ]
    test_modes = [1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13]

    # 0) Edge-shape exactness: odd K tails, partial chunk cnt, odd rs fallback, M=1..4
    edge_shapes = [(300, 96), (4104, 128), (2050, 272), (1024, 200), (768, 192), (1536, 320), (256, 64), (1024, 100), (2000, 68)]
    edge_ok = True
    edge_details = []
    for K, N in edge_shapes:
        s = ctypes.c_int(); kp = ctypes.c_int()
        base_lib.q4_gemv_splitk_plan(K, N, ctypes.byref(s), ctypes.byref(kp))
        scratch = torch.zeros(16 * 16 * N, dtype=torch.float32, device=dev)
        counters = torch.zeros((N + 7) // 8, dtype=torch.int32, device=dev)
        W = (torch.randn(N, K, device=dev) * 0.03).to(torch.bfloat16).contiguous()
        Cb = torch.zeros(4, N, dtype=torch.bfloat16, device=dev)
        Co = torch.zeros(4, N, dtype=torch.bfloat16, device=dev)
        for mode in test_modes:
            mism = 0
            for M in (1, 2, 3, 4):
                for seed in range(2):
                    torch.manual_seed(5000 + seed + M * 7 + K)
                    A = (torch.randn(M, K, device=dev) * (0.5 if seed == 0 else 6.0)).to(torch.bfloat16).contiguous()
                    rc0 = base_lib.q4_gemv_bf16_nt_splitk_fused_cg(A.data_ptr(), W.data_ptr(), Cb.data_ptr(), scratch.data_ptr(), counters.data_ptr(), M, K, N, st)
                    rc1 = opt_lib.q4_opt_gemv_cg_mode(A.data_ptr(), W.data_ptr(), Co.data_ptr(), scratch.data_ptr(), counters.data_ptr(), M, K, N, mode, st)
                    torch.cuda.synchronize()
                    if rc0 != 0 or rc1 != 0:
                        mism += N * M
                    else:
                        mism += int((Cb[:M].view(torch.int16) != Co[:M].view(torch.int16)).sum().item())
            assert int(counters.abs().sum().item()) == 0, f"edge counters leak K={K} N={N} mode={mode}"
            if mism != 0:
                edge_ok = False
                edge_details.append({"K": K, "N": N, "mode": mode, "mism": mism})
    res["gemv_edge_exact"] = {"ok": edge_ok, "failures": edge_details}
    print("GEMV edge exact ok:", edge_ok, "failures:", edge_details[:5], flush=True)
    save(res)

    # 1) Main shapes: bit exactness + Graph timing (40 distinct weights)
    out_res = {}
    for name, K, N, _ in shapes:
        torch.manual_seed(1234 + K + N)
        s = ctypes.c_int(); kp = ctypes.c_int()
        base_lib.q4_gemv_splitk_plan(K, N, ctypes.byref(s), ctypes.byref(kp))
        split = s.value
        nbuf = 40 if N * K * 2 * 40 <= 2 * 1024**3 else max(8, (2 * 1024**3) // (N * K * 2))
        Ws = [(torch.randn(N, K, device=dev) * 0.02).to(torch.bfloat16).contiguous() for _ in range(nbuf)]
        scratch = torch.zeros(split * 16 * N, dtype=torch.float32, device=dev)
        counters = torch.zeros((N + 7) // 8, dtype=torch.int32, device=dev)
        C_base = torch.zeros(4, N, dtype=torch.bfloat16, device=dev)
        C_opt = torch.zeros(4, N, dtype=torch.bfloat16, device=dev)

        be = {}
        for mode in test_modes:
            mism = 0; total = 0
            for M in (1, 2, 3, 4):
                for seed in range(4):
                    torch.manual_seed(9000 + seed * 17 + M)
                    A = (torch.randn(M, K, device=dev) * (1.0 if seed < 3 else 8.0)).to(torch.bfloat16).contiguous()
                    base_lib.q4_gemv_bf16_nt_splitk_fused_cg(A.data_ptr(), Ws[seed % nbuf].data_ptr(), C_base.data_ptr(), scratch.data_ptr(), counters.data_ptr(), M, K, N, st)
                    opt_lib.q4_opt_gemv_cg_mode(A.data_ptr(), Ws[seed % nbuf].data_ptr(), C_opt.data_ptr(), scratch.data_ptr(), counters.data_ptr(), M, K, N, mode, st)
                    torch.cuda.synchronize()
                    mism += int((C_base[:M].view(torch.int16) != C_opt[:M].view(torch.int16)).sum().item())
                    total += M * N
            assert int(counters.abs().sum().item()) == 0, "counters not self-reset!"
            be[f"mode{mode}"] = {"mismatches": mism, "checked": total, "exact": mism == 0}

        def time_mode(mode):
            M = 3
            A = (torch.randn(M, K, device=dev) * 0.5).to(torch.bfloat16).contiguous()
            scr_l = [torch.zeros(16 * 16 * N, dtype=torch.float32, device=dev) for _ in range(nbuf)]
            cnt_l = [torch.zeros((N + 7) // 8, dtype=torch.int32, device=dev) for _ in range(nbuf)]
            outs = [torch.zeros(M, N, dtype=torch.bfloat16, device=dev) for _ in range(nbuf)]
            def run_one(i):
                if mode == 0:
                    base_lib.q4_gemv_bf16_nt_splitk_fused_cg(A.data_ptr(), Ws[i].data_ptr(), outs[i].data_ptr(), scr_l[i].data_ptr(), cnt_l[i].data_ptr(), M, K, N, st)
                else:
                    opt_lib.q4_opt_gemv_cg_mode(A.data_ptr(), Ws[i].data_ptr(), outs[i].data_ptr(), scr_l[i].data_ptr(), cnt_l[i].data_ptr(), M, K, N, mode, st)
            for _ in range(10):
                for i in range(nbuf): run_one(i)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                st_in = torch.cuda.current_stream().cuda_stream
                for i in range(nbuf):
                    if mode == 0:
                        base_lib.q4_gemv_bf16_nt_splitk_fused_cg(A.data_ptr(), Ws[i].data_ptr(), outs[i].data_ptr(), scr_l[i].data_ptr(), cnt_l[i].data_ptr(), M, K, N, ctypes.c_void_p(st_in))
                    else:
                        opt_lib.q4_opt_gemv_cg_mode(A.data_ptr(), Ws[i].data_ptr(), outs[i].data_ptr(), scr_l[i].data_ptr(), cnt_l[i].data_ptr(), M, K, N, mode, ctypes.c_void_p(st_in))
            for _ in range(10): g.replay()
            torch.cuda.synchronize()
            ts = []
            for _ in range(40):
                e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                e0.record(); g.replay(); e1.record()
                torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1) * 1000.0 / nbuf)
            # verify last graph replay output bitwise against base on buffer 0
            out_base = torch.zeros(M, N, dtype=torch.bfloat16, device=dev)
            scr0 = torch.zeros(split * 16 * N, dtype=torch.float32, device=dev)
            cnt0 = torch.zeros((N + 7) // 8, dtype=torch.int32, device=dev)
            base_lib.q4_gemv_bf16_nt_splitk_fused_cg(A.data_ptr(), Ws[0].data_ptr(), out_base.data_ptr(), scr0.data_ptr(), cnt0.data_ptr(), M, K, N, st)
            torch.cuda.synchronize()
            gout_exact = bool(torch.equal(out_base.view(torch.int16), outs[0].view(torch.int16)))
            assert gout_exact, f"graph replay output mismatch mode={mode} K={K} N={N}"
            return round(statistics.median(ts), 4)

        timings = {"mode0": time_mode(0)}
        for m in test_modes:
            timings[f"mode{m}"] = time_mode(m)
        out_res[name] = {"K": K, "N": N, "rs": round(s.value if False else 0, 0), "split_plan": split,
                         "kper": kp.value, "nbuf": nbuf, "w_MB": N * K * 2 / 1e6,
                         "trace_calls": _, "bit_exact": be, "us": timings}
        # real rs for table key = real_split = kper-based ceil
        # compute real rs from kper: ceil(K/kper)
        rs_real = (K + kp.value - 1) // kp.value
        out_res[name]["rs"] = rs_real
        exact_modes = [m for m in test_modes if be[f"mode{m}"]["exact"]]
        best_m = min(exact_modes, key=lambda m: timings[f"mode{m}"]) if exact_modes else 4
        out_res[name]["best_exact_mode"] = best_m
        out_res[name]["best_exact_us"] = timings[f"mode{best_m}"]
        line = f"{name:14s} base={timings['mode0']:.2f} m4={timings['mode4']:.2f} best=m{best_m}:{timings[f'mode{best_m}']:.2f}us | " + \
               " ".join(f"m{m}={timings[f'mode{m}']:.2f}{'' if be[f'mode{m}']['exact'] else '!'}" for m in test_modes)
        print(line, flush=True)
        del Ws, C_base, C_opt
        torch.cuda.empty_cache()
        save(res)

    base_ms = sum(out_res[k]["us"]["mode0"] * out_res[k]["trace_calls"] for k, _, _, _ in [(k,0,0,0) for k in []]) if False else sum(out_res[k]["us"]["mode0"] * out_res[k]["trace_calls"] for k in out_res) / 1000.0
    proj = {}
    for m in [0] + test_modes:
        proj[f"mode{m}"] = round(sum(out_res[k]["us"][f"mode{m}"] * out_res[k]["trace_calls"] for k in out_res) / 1000.0, 4)
    best_ms = round(sum(out_res[k]["best_exact_us"] * out_res[k]["trace_calls"] for k in out_res) / 1000.0, 4)
    table_parts = [f"{out_res[k]['K']},{out_res[k]['N']},{out_res[k]['rs']}:{out_res[k]['best_exact_mode']}" for k in out_res]
    res["gemv"] = out_res
    res["gemv_summary"] = {
        "baseline_ms": round(base_ms, 4), "proj_ms": proj,
        "delta_ms": {m: round(base_ms - v, 4) for m, v in proj.items()},
        "best_per_shape_ms": best_ms, "best_per_shape_delta_ms": round(base_ms - best_ms, 4),
        "table_mode14": ";".join(table_parts),
    }
    print("GEMV r3 summary:", json.dumps(res["gemv_summary"]), flush=True)

    # Smoke test mode 14 with table env: must match per-shape best bitwise and run cleanly
    os.environ["Q4_GEMV_OPT_TABLE"] = res["gemv_summary"]["table_mode14"]
    os.environ["Q4_GEMV_OPT_MODE"] = "14"
    m14_exact = True
    for k in out_res:
        K = out_res[k]["K"]; N = out_res[k]["N"]
        scratch = torch.zeros(16 * N, dtype=torch.float32, device=dev)
        counters = torch.zeros((N + 7) // 8, dtype=torch.int32, device=dev)
        W = torch.randn(N, K, device=dev).to(torch.bfloat16).contiguous()
        A = torch.randn(3, K, device=dev).to(torch.bfloat16).contiguous()
        Cb = torch.zeros(3, N, dtype=torch.bfloat16, device=dev)
        C14 = torch.zeros(3, N, dtype=torch.bfloat16, device=dev)
        base_lib.q4_gemv_bf16_nt_splitk_fused_cg(A.data_ptr(), W.data_ptr(), Cb.data_ptr(), scratch.data_ptr(), counters.data_ptr(), 3, K, N, st)
        opt_lib.q4_gemv_bf16_nt_splitk_fused_cg(A.data_ptr(), W.data_ptr(), C14.data_ptr(), scratch.data_ptr(), counters.data_ptr(), 3, K, N, st)
        torch.cuda.synchronize()
        if int((Cb.view(torch.int16) != C14.view(torch.int16)).sum().item()) != 0:
            m14_exact = False
    res["mode14_dropin_exact"] = m14_exact
    os.environ.pop("Q4_GEMV_OPT_MODE", None)
    print("mode14 drop-in exact:", m14_exact, flush=True)
    save(res)

    # 2) Fixed MoE phase profile with explicit ctypes pointer types
    try:
        prof_lib = ctypes.CDLL(PROF_MOE)
        fp = bm.bind_moe(prof_lib)
        prof_lib.q4_prof_copy.argtypes = [P, P]
        prof_lib.q4_prof_copy.restype = I
        hcw = bm.HCW(dev, 12000)
        mw = bm.MW(dev, 13000)
        hws = bm.HWS(dev, 3); mws = bm.MWS(dev, 3)
        g = torch.Generator(device=dev).manual_seed(777)
        inp = ((torch.randn(3, 8192, generator=g, device=dev) * 0.1).to(torch.bfloat16),
               (torch.randn(3, 8192, generator=g, device=dev) * 0.1).to(torch.bfloat16),
               (torch.randn(3, 4, generator=g, device=dev) * 0.1).to(torch.bfloat16))
        lp = bm.make_lp(hcw, hws, mw, mws, inp, 3)
        for _ in range(10): fp(ctypes.byref(lp), st)
        torch.cuda.synchronize()
        ts_dev = torch.zeros(64, dtype=torch.int64, device=dev)
        rows_ts = []
        for _ in range(30):
            fp(ctypes.byref(lp), st)
            torch.cuda.synchronize()
            rc = prof_lib.q4_prof_copy(ts_dev.data_ptr(), st)
            assert rc == 0, f"q4_prof_copy rc={rc}"
            torch.cuda.synchronize()
            rows_ts.append(ts_dev[:9].tolist())
        e_ts = []
        for _ in range(20):
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            e0.record(); fp(ctypes.byref(lp), st); e1.record(); torch.cuda.synchronize()
            e_ts.append(e0.elapsed_time(e1) * 1000.0)
        labels = [("seg0_1",0,1),("seg1_2",1,2),("seg2_3",2,3),("seg3_4",3,4),
                  ("seg4_5",4,5),("seg5_6",5,6),("seg6_7",6,7),("seg7_8",7,8)]
        wall_us = statistics.median(e_ts)
        spans = [r[8] - r[0] for r in rows_ts]
        mono_ok = all(all(r[i+1] >= r[i] for i in range(8)) for r in rows_ts)
        med_span = statistics.median(spans)
        tpu = (med_span / wall_us) if med_span > 0 else 100.0
        phases = {name: round(statistics.median([(r[b]-r[a])/tpu for r in rows_ts]), 2) for name, a, b in labels}
        res["moe_phase_profile"] = {
            "ok": mono_ok and med_span > 0,
            "wall_kernel_us_median": round(wall_us, 2),
            "span_ticks_median": med_span,
            "ticks_per_us": tpu,
            "phases_us": phases,
            "raw_first_row": rows_ts[0],
        }
        print("MoE phase profile:", json.dumps(res["moe_phase_profile"]), flush=True)
    except Exception as e:
        import traceback; traceback.print_exc()
        res["moe_phase_profile"] = {"ok": False, "error": str(e)}
    res["meta"]["done"] = True
    save(res)
    print("R3 BENCH DONE", flush=True)

if __name__ == "__main__":
    main()
