#!/usr/bin/env python3
"""Standalone GPU microbenchmark for Q4 MoE + Dense GEMV bit-exact candidates.
Runs on isolated GPUs after production stop. Writes JSON results incrementally.
"""
import ctypes, json, os, time, statistics, sys
from pathlib import Path
import torch

E4 = Path(os.environ.get("E4_DIR", "/root/q4-release/evidence/20261226_moe_gemv_p0"))
OUT_JSON = E4 / "results" / "microbench_results.json"
PROD_GEMV = os.environ.get("PROD_GEMV_SO", "/root/q4-release/runs/single100.fzzm7P9a/imports/vllm/models/qwen4_exp/amd/lib/libq4gemv_nt_splitk_fused.so")
PROD_MOE = os.environ.get("PROD_MOE_SO", "/root/q4-release/app/libs/q4mono_l15/libq4layersplit_optl15_rebuild.so")
OPT_GEMV = str(E4 / "build" / "libgemv_opt.so")
OPT_MOE = str(E4 / "build" / "libmoe_opt.so")
PROF_MOE = str(E4 / "build" / "libmoe_prof.so")
PROBE_SO = str(E4 / "build" / "libprobe.so")

class HP(ctypes.Structure):
    _fields_=[("residual",ctypes.c_void_p),("prev_block",ctypes.c_void_p),("prev_inj",ctypes.c_void_p),
              ("norm_w",ctypes.c_void_p),("w_down",ctypes.c_void_p),("w_up",ctypes.c_void_p),
              ("residual_out",ctypes.c_void_p),("xn",ctypes.c_void_p),("lora",ctypes.c_void_p),
              ("injection",ctypes.c_void_p),("block_input",ctypes.c_void_p),
              ("sync_cnt",ctypes.c_void_p),("sync_rel",ctypes.c_void_p),
              ("M",ctypes.c_int),("has_prev",ctypes.c_int),("eps",ctypes.c_float),("lora_ld",ctypes.c_int)]
class GP(ctypes.Structure):
    _fields_=[("x",ctypes.c_void_p),("w_qkvz",ctypes.c_void_p),("w_ba",ctypes.c_void_p),
              ("w_conv",ctypes.c_void_p),("b_conv",ctypes.c_void_p),("A_log",ctypes.c_void_p),("dt_bias",ctypes.c_void_p),
              ("conv_state",ctypes.c_void_p),("ssm_state",ctypes.c_void_p),("conv_cand",ctypes.c_void_p),("ssm_cand",ctypes.c_void_p),
              ("norm_w",ctypes.c_void_p),("w_out",ctypes.c_void_p),
              ("qkvz",ctypes.c_void_p),("ba",ctypes.c_void_p),("conv_out",ctypes.c_void_p),
              ("core_out",ctypes.c_void_p),("norm_out",ctypes.c_void_p),("out_partial",ctypes.c_void_p),
              ("sync_cnt",ctypes.c_void_p),("sync_rel",ctypes.c_void_p),
              ("slot",ctypes.c_int),("ssm_stride",ctypes.c_int),("conv_stride",ctypes.c_int),
              ("eps",ctypes.c_float),("scale",ctypes.c_float),("epoch_base",ctypes.c_int),
              ("state_bf16",ctypes.c_int),("M",ctypes.c_int),("accepted",ctypes.c_int),("accepted_dev",ctypes.c_void_p)]
class MP(ctypes.Structure):
    _fields_=[("x",ctypes.c_void_p),("w_router",ctypes.c_void_p),("w13",ctypes.c_void_p),("w2",ctypes.c_void_p),
              ("logits",ctypes.c_void_p),("eid",ctypes.c_void_p),("wt",ctypes.c_void_p),("H",ctypes.c_void_p),("gu",ctypes.c_void_p),
              ("out_partial",ctypes.c_void_p),("sync_cnt",ctypes.c_void_p),("sync_rel",ctypes.c_void_p),("mb_tag",ctypes.c_void_p),
              ("M",ctypes.c_int),("epoch_base",ctypes.c_int),
              ("w13_s",ctypes.c_void_p),("w2_s",ctypes.c_void_p),("wgate_s",ctypes.c_void_p),
              ("Hs",ctypes.c_void_p),("gu_s",ctypes.c_void_p),("sg",ctypes.c_void_p),
              ("w_s_gate",ctypes.c_void_p),("w_s_up",ctypes.c_void_p),("w_s_down",ctypes.c_void_p)]
class LP(ctypes.Structure):
    _fields_=[("hc_attn",HP),("gdn",GP),("hc_mlp",HP),("moe",MP),("M",ctypes.c_int)]

P = ctypes.c_void_p
I = ctypes.c_int

def bind_gemv(lib, is_opt=False):
    lib.q4_gemv_splitk_plan.argtypes = [I, I, ctypes.POINTER(I), ctypes.POINTER(I)]
    lib.q4_gemv_splitk_plan.restype = I
    fn = lib.q4_gemv_bf16_nt_splitk_fused_cg
    fn.argtypes = [P, P, P, P, P, I, I, I, P]
    fn.restype = I
    if is_opt:
        lib.q4_opt_gemv_cg_mode.argtypes = [P, P, P, P, P, I, I, I, I, P]
        lib.q4_opt_gemv_cg_mode.restype = I
    return fn

def bind_moe(lib):
    f = lib.q4_split_moe_launch
    f.argtypes = [P, P]
    f.restype = I
    return f

def save(res):
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=2))
    tmp.replace(OUT_JSON)

def make_bw_probe(res):
    lib = ctypes.CDLL(PROBE_SO)
    lib.q4_bw_probe.argtypes = [P, ctypes.c_size_t, P, I, I, P]
    lib.q4_bar_probe.argtypes = [I, P, P, I, I, P]
    st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    nbytes = 2 * 1024**3
    buf = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    out = torch.zeros(16384, dtype=torch.int32, device="cuda")
    bw_res = {}
    for ncta, nthr in ((640, 512), (1280, 512), (4096, 256)):
        for _ in range(5):
            lib.q4_bw_probe(buf.data_ptr(), nbytes, out.data_ptr(), ncta, nthr, st)
        torch.cuda.synchronize()
        times = []
        for _ in range(20):
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            lib.q4_bw_probe(buf.data_ptr(), nbytes, out.data_ptr(), ncta, nthr, st)
            e1.record()
            torch.cuda.synchronize()
            times.append(e0.elapsed_time(e1))
        med_ms = statistics.median(times)
        bw_res[f"{ncta}x{nthr}"] = {"ms": med_ms, "GBps": nbytes / (med_ms * 1e-3) / 1e9}
    del buf, out
    torch.cuda.empty_cache()
    # barrier probe (64 barriers per launch, separate fresh cnt/rel zeroed)
    bar_res = {}
    for opt in (0, 1, 2):
        med_list = []
        for rep in range(15):
            cnt = torch.zeros(1, dtype=torch.int32, device="cuda")
            rel = torch.zeros(1, dtype=torch.int32, device="cuda")
            st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            lib.q4_bar_probe(opt, cnt.data_ptr(), rel.data_ptr(), 64, 240, st)
            e1.record()
            torch.cuda.synchronize()
            med_list.append(e0.elapsed_time(e1) * 1000.0 / 64.0)
        bar_res[f"bar_{ {0:'base',1:'sleep',2:'vol'}[opt] }_us_per_barrier"] = statistics.median(med_list)
    res["hw_roofline"] = {"hbm_read_bw": bw_res, "grid_barrier": bar_res}
    save(res)
    print("HW roofline:", json.dumps(res["hw_roofline"]), flush=True)

def make_gemv_bench(res):
    base_lib = ctypes.CDLL(PROD_GEMV)
    opt_lib = ctypes.CDLL(OPT_GEMV)
    bind_gemv(base_lib, False)
    bind_gemv(opt_lib, True)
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
    out_res = {}
    # Exact trace counts in target window (200 of 209 calls; remaining 9 ~ noise/ple)
    trace_counts = {"attn_hc_down": 40, "attn_hc_up": 40, "gdn_qkvz": 30, "gdn_ba": 30,
                    "attn_out_proj": 40, "qsa_qkv": 10, "qsa_index_qk": 10}
    for name, K, N, _n in shapes:
        torch.manual_seed(1234 + K + N)
        s = ctypes.c_int(); kp = ctypes.c_int()
        base_lib.q4_gemv_splitk_plan(K, N, ctypes.byref(s), ctypes.byref(kp))
        split = s.value
        nbuf = 40 if N * K * 2 * 40 <= 2 * 1024**3 else max(8, (2 * 1024**3) // (N * K * 2))
        # allocate distinct weights & per-call scratch/counters like production
        Ws = [(torch.randn(N, K, device="cuda") * 0.02).to(torch.bfloat16).contiguous() for _ in range(nbuf)]
        scratch = torch.zeros(split * 16 * N, dtype=torch.float32, device="cuda")
        counters = torch.zeros((N + 7) // 8, dtype=torch.int32, device="cuda")
        C_base = torch.zeros(4, N, dtype=torch.bfloat16, device="cuda")
        C_opt = torch.zeros(4, N, dtype=torch.bfloat16, device="cuda")

        # 1) Bit-exact verification vs PRODUCTION .so across M and seeds and modes
        be = {}
        for mode in (1, 2, 3, 4, 5):
            mism = 0; total = 0
            for M in (1, 2, 3, 4):
                for seed in range(4):
                    torch.manual_seed(9000 + seed * 17 + M)
                    A = (torch.randn(M, K, device="cuda") * (1.0 if seed < 3 else 8.0)).to(torch.bfloat16).contiguous()
                    rc0 = base_lib.q4_gemv_bf16_nt_splitk_fused_cg(A.data_ptr(), Ws[seed % nbuf].data_ptr(), C_base.data_ptr(), scratch.data_ptr(), counters.data_ptr(), M, K, N, st)
                    rc1 = opt_lib.q4_opt_gemv_cg_mode(A.data_ptr(), Ws[seed % nbuf].data_ptr(), C_opt.data_ptr(), scratch.data_ptr(), counters.data_ptr(), M, K, N, mode, st)
                    assert rc0 == 0 and rc1 == 0, (rc0, rc1)
                    torch.cuda.synchronize()
                    diff = int((C_base[:M].view(torch.int16) != C_opt[:M].view(torch.int16)).sum().item())
                    mism += diff; total += M * N
            assert int(counters.abs().sum().item()) == 0, "counters not self-reset!"
            be[f"mode{mode}"] = {"mismatches": mism, "checked": total, "exact": mism == 0}

        # 2) Graph timing with distinct weights per launch inside graph (L2-defeating)
        def time_mode(mode):
            # build separate inputs per buffer? single A per M is fine (A tiny, production A also fresh per layer but L1/L2 resident)
            M = 3
            A = (torch.randn(M, K, device="cuda") * 0.5).to(torch.bfloat16).contiguous()
            # use per-layer counters/scratch to mimic production isolation and avoid cross-node dependencies
            scr_l = [torch.zeros(split * 16 * N, dtype=torch.float32, device="cuda") for _ in range(nbuf)]
            cnt_l = [torch.zeros((N + 7) // 8, dtype=torch.int32, device="cuda") for _ in range(nbuf)]
            outs = [torch.zeros(M, N, dtype=torch.bfloat16, device="cuda") for _ in range(nbuf)]
            def run_one(i):
                if mode == 0:
                    base_lib.q4_gemv_bf16_nt_splitk_fused_cg(A.data_ptr(), Ws[i].data_ptr(), outs[i].data_ptr(), scr_l[i].data_ptr(), cnt_l[i].data_ptr(), M, K, N, st)
                else:
                    opt_lib.q4_opt_gemv_cg_mode(A.data_ptr(), Ws[i].data_ptr(), outs[i].data_ptr(), scr_l[i].data_ptr(), cnt_l[i].data_ptr(), M, K, N, mode, st)
            # warmup eager
            for _ in range(10):
                for i in range(nbuf): run_one(i)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                st_in = torch.cuda.current_stream().cuda_stream
                # capture on capture stream explicitly
                for i in range(nbuf):
                    if mode == 0:
                        base_lib.q4_gemv_bf16_nt_splitk_fused_cg(A.data_ptr(), Ws[i].data_ptr(), outs[i].data_ptr(), scr_l[i].data_ptr(), cnt_l[i].data_ptr(), M, K, N, ctypes.c_void_p(st_in))
                    else:
                        opt_lib.q4_opt_gemv_cg_mode(A.data_ptr(), Ws[i].data_ptr(), outs[i].data_ptr(), scr_l[i].data_ptr(), cnt_l[i].data_ptr(), M, K, N, mode, ctypes.c_void_p(st_in))
            for _ in range(10): g.replay()
            torch.cuda.synchronize()
            # time 40 individual graph replays (each replay = nbuf layers)
            ts = []
            for _ in range(40):
                e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                e0.record(); g.replay(); e1.record()
                torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1) * 1000.0 / nbuf)
            # also non-graph single-kernel launch timing for comparison (with L2 effects noted)
            torch.cuda.synchronize()
            return {"graph_us_per_call_median": statistics.median(ts), "graph_us_per_call_mean": sum(ts)/len(ts),
                    "graph_us_per_call_min": min(ts), "graph_us_per_call_p90": sorted(ts)[int(len(ts)*0.9)]}
        timings = {f"mode{m}": time_mode(m) for m in (0, 1, 2, 3, 4, 5)}
        out_res[name] = {"K": K, "N": N, "split": split, "kper": kp.value, "nbuf": nbuf,
                         "w_MB": N * K * 2 / 1e6, "trace_calls": trace_counts[name],
                         "bit_exact": be, "timing": timings}
        t0 = timings["mode0"]["graph_us_per_call_median"]
        line = f"{name:15s} K={K:5d} N={N:5d} s={split} exact={[be[f'mode{m}']['exact'] for m in (1,2,3,4,5)]} base={t0:6.2f}us"
        for m in (1, 2, 3, 4, 5):
            tm = timings[f"mode{m}"]["graph_us_per_call_median"]
            line += f" | m{m}={tm:6.2f}us ({(t0-tm):+5.2f})"
        print(line, flush=True)
        del Ws, scratch, counters, C_base, C_opt
        torch.cuda.empty_cache()
        save(res)
    # weighted per-step sum using trace counts (approx target Dense GEMV subtotal)
    base_ms = sum(out_res[k]["timing"]["mode0"]["graph_us_per_call_median"] * trace_counts[k] for k in out_res) / 1000.0
    proj_ms = {f"mode{m}": sum(out_res[k]["timing"][f"mode{m}"]["graph_us_per_call_median"] * trace_counts[k] for k in out_res) / 1000.0 for m in (1,2,3,4,5)}
    out_res["weighted_summary"] = {"baseline_200calls_ms": base_ms,
                                   "proj_ms": proj_ms,
                                   "delta_ms": {f"mode{m}": base_ms - proj_ms[f"mode{m}"] for m in (1,2,3,4,5)}}
    res["gemv"] = out_res
    save(res)
    print("GEMV weighted summary:", json.dumps(out_res["weighted_summary"]), flush=True)

# ---- MoE state builder ----
class HCW:
    def __init__(self, dev, seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        self.norm = (torch.randn((8192,), generator=g, device=dev) * 0.1).to(torch.bfloat16).contiguous()
        self.w_down = (torch.randn((272, 8192), generator=g, device=dev) * 0.02).to(torch.bfloat16).contiguous()
        self.w_up = (torch.randn((8192, 256), generator=g, device=dev) * 0.02).to(torch.bfloat16).contiguous()
class HWS:
    def __init__(self, dev, M):
        self.ro = torch.zeros(M, 8192, dtype=torch.bfloat16, device=dev)
        self.xn = torch.zeros(M, 8192, dtype=torch.bfloat16, device=dev)
        self.lora = torch.zeros(M, 256, dtype=torch.bfloat16, device=dev)
        self.inj = torch.zeros(M, 4, dtype=torch.bfloat16, device=dev)
        self.bi = torch.zeros(M, 2048, dtype=torch.bfloat16, device=dev)
        self.sc = torch.zeros(1, dtype=torch.int32, device=dev)
        self.sr = torch.zeros(1, dtype=torch.int32, device=dev)
class MWS:
    def __init__(self, dev, M):
        self.logits = torch.zeros(M, 256, dtype=torch.float32, device=dev)
        self.eid = torch.zeros(M*8, dtype=torch.int32, device=dev)
        self.wt = torch.zeros(M*8, dtype=torch.float32, device=dev)
        self.H = torch.zeros(M*8, 512, dtype=torch.bfloat16, device=dev)
        self.gu = torch.zeros(M*8, 256, dtype=torch.bfloat16, device=dev)
        self.out = torch.zeros(M, 2048, dtype=torch.bfloat16, device=dev)
        self.Hs = torch.zeros(M, 512, dtype=torch.bfloat16, device=dev)
        self.gus = torch.zeros(M, 256, dtype=torch.bfloat16, device=dev)
        self.sg = torch.zeros(M, dtype=torch.float32, device=dev)
        self.mb = torch.zeros(48, dtype=torch.int32, device=dev)
        self.sc = torch.zeros(1, dtype=torch.int32, device=dev)
        self.sr = torch.zeros(1, dtype=torch.int32, device=dev)
class MW:
    def __init__(self, dev, seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        self.w_router = (torch.randn(256, 2048, generator=g, device=dev) * 0.05).to(torch.bfloat16).contiguous()
        self.w13 = (torch.randn(256, 512, 2048, generator=g, device=dev) * 0.02).to(torch.bfloat16).contiguous()
        self.w2 = (torch.randn(256, 2048, 256, generator=g, device=dev) * 0.02).to(torch.bfloat16).contiguous()
        self.w_s_gate = (torch.randn(256, 2048, generator=g, device=dev) * 0.02).to(torch.bfloat16).contiguous()
        self.w_s_up = (torch.randn(256, 2048, generator=g, device=dev) * 0.02).to(torch.bfloat16).contiguous()
        self.w_s_down = (torch.randn(2048, 256, generator=g, device=dev) * 0.02).to(torch.bfloat16).contiguous()
        self.wgate_s = (torch.randn(1, 2048, generator=g, device=dev) * 0.05).to(torch.bfloat16).contiguous()

def fill_hp(p, res, prev_block, prev_inj, hcw, ws, M):
    p.residual = res.data_ptr(); p.prev_block = prev_block.data_ptr(); p.prev_inj = prev_inj.data_ptr()
    p.norm_w = hcw.norm.data_ptr(); p.w_down = hcw.w_down.data_ptr(); p.w_up = hcw.w_up.data_ptr()
    p.residual_out = ws.ro.data_ptr(); p.xn = ws.xn.data_ptr(); p.lora = ws.lora.data_ptr()
    p.injection = ws.inj.data_ptr(); p.block_input = ws.bi.data_ptr()
    p.sync_cnt = ws.sc.data_ptr(); p.sync_rel = ws.sr.data_ptr()
    p.M = M; p.has_prev = 1; p.eps = 1e-6; p.lora_ld = 256


def validate_lp(lp, M):
    assert lp.M == M
    for pfx, hp in (("hc_mlp", lp.hc_mlp),):
        for fname, ftype in hp._fields_:
            val = getattr(hp, fname)
            if fname in ("norm_w","w_down","w_up","residual_out","xn","lora","injection","block_input","sync_cnt","sync_rel","residual","prev_block","prev_inj"):
                assert val, f"NULL HP ptr {pfx}.{fname}"
    m = lp.moe
    for fname, ftype in m._fields_:
        val = getattr(m, fname)
        if fname in ("w13_s", "w2_s"):
            continue
        if isinstance(val, int) and ftype == ctypes.c_void_p:
            assert val != 0, f"NULL MP ptr {fname}"

def make_lp(hcw, hws, mw, mws, inp, M):
    lp = LP()
    fill_hp(lp.hc_mlp, inp[0], inp[1], inp[2], hcw, hws, M)
    m = lp.moe
    m.x = hws.bi.data_ptr()
    m.w_router = mw.w_router.data_ptr(); m.w13 = mw.w13.data_ptr(); m.w2 = mw.w2.data_ptr()
    m.logits = mws.logits.data_ptr(); m.eid = mws.eid.data_ptr(); m.wt = mws.wt.data_ptr()
    m.H = mws.H.data_ptr(); m.gu = mws.gu.data_ptr(); m.out_partial = mws.out.data_ptr()
    m.sync_cnt = mws.sc.data_ptr(); m.sync_rel = mws.sr.data_ptr(); m.mb_tag = mws.mb.data_ptr()
    m.M = M; m.epoch_base = 0; m.w13_s = 0; m.w2_s = 0; m.wgate_s = mw.wgate_s.data_ptr()
    m.Hs = mws.Hs.data_ptr(); m.gu_s = mws.gus.data_ptr(); m.sg = mws.sg.data_ptr()
    m.w_s_gate = mw.w_s_gate.data_ptr(); m.w_s_up = mw.w_s_up.data_ptr(); m.w_s_down = mw.w_s_down.data_ptr()
    lp.M = M
    validate_lp(lp, M)
    return lp

def snapshot_moe(hws, mws, M):
    return {
        "ro": hws.ro[:M].view(torch.int16).clone(),
        "bi": hws.bi[:M].view(torch.int16).clone(),
        "out": mws.out[:M].view(torch.int16).clone(),
        "inj": hws.inj[:M].view(torch.int16).clone(),
        "logits": mws.logits[:M].view(torch.int32).clone(),
        "eid": mws.eid[:M*8].clone(),
        "wt": mws.wt[:M*8].view(torch.int32).clone(),
        "gu": mws.gu[:M*8].view(torch.int16).clone(),
    }

def make_moe_bench(res, nlayers=16):
    base_lib = ctypes.CDLL(PROD_MOE)
    prof_lib = ctypes.CDLL(PROF_MOE)
    fb = bind_moe(base_lib)
    fp = bind_moe(prof_lib)
    prof_lib.q4_prof_copy.argtypes = [P, P]; prof_lib.q4_prof_copy.restype = I

    cand_names = ["ns_s1", "ns_pb", "ns_both", "ns_both_hc"]
    cand_paths = [(nm, str(E4 / "build" / f"libmoe_{nm}.so")) for nm in cand_names]

    dev = "cuda"
    inputs = {}
    for M in (1, 2, 3, 4):
        g = torch.Generator(device="cuda").manual_seed(777 + M)
        res_t = (torch.randn(M, 8192, generator=g, device=dev) * 0.5).to(torch.bfloat16).contiguous()
        pb = (torch.randn(M, 2048, generator=g, device=dev) * 0.5).to(torch.bfloat16).contiguous()
        pi = (torch.randn(M, 4, generator=g, device=dev) * 0.5).to(torch.bfloat16).contiguous()
        inputs[M] = (res_t, pb, pi)

    hcws = [HCW(dev, 8000 + i) for i in range(nlayers)]
    mws_w = [MW(dev, 9000 + i) for i in range(nlayers)]
    st0 = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    def run_single_exact(lib_fn):
        rows = []
        for l in range(2):
            hcw = HCW(dev, 5000 + l)
            mw = MW(dev, 6000 + l)
            hws_b, mws_b = HWS(dev, 4), MWS(dev, 4)
            hws_c, mws_c = HWS(dev, 4), MWS(dev, 4)
            lp_b = {m_: make_lp(hcw, hws_b, mw, mws_b, inputs[m_], m_) for m_ in (1,2,3,4)}
            lp_c = {m_: make_lp(hcw, hws_c, mw, mws_c, inputs[m_], m_) for m_ in (1,2,3,4)}
            for m_ in (3, 1, 2, 4, 3, 1, 2, 3):
                rc_b = fb(ctypes.byref(lp_b[m_]), st0)
                rc_c = lib_fn(ctypes.byref(lp_c[m_]), st0)
                torch.cuda.synchronize()
                assert rc_b == 0 and rc_c == 0, (rc_b, rc_c)
                sb = snapshot_moe(hws_b, mws_b, m_); so = snapshot_moe(hws_c, mws_c, m_)
                bad = {k: int((sb[k] != so[k]).sum().item()) for k in sb if not torch.equal(sb[k], so[k])}
                rows.append({"layer_seed_idx": l, "M": m_, "exact": len(bad) == 0, "mismatches": bad})
            del mw, hcw, hws_b, mws_b, hws_c, mws_c, lp_b, lp_c
            torch.cuda.empty_cache()
        return rows

    def run_graph_bench(lib_fn, M_val):
        hws_l = [HWS(dev, 4) for _ in range(nlayers)]
        mws_l = [MWS(dev, 4) for _ in range(nlayers)]
        inp_f = inputs[M_val]
        lps = [make_lp(hcws[i], hws_l[i], mws_w[i], mws_l[i], inp_f, M_val) for i in range(nlayers)]
        st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        for _ in range(8):
            for i in range(nlayers):
                rc = lib_fn(ctypes.byref(lps[i]), st)
                assert rc == 0
        torch.cuda.synchronize()
        gph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gph):
            st_cap = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
            for i in range(nlayers):
                rc = lib_fn(ctypes.byref(lps[i]), st_cap)
                assert rc == 0
        for _ in range(15): gph.replay()
        torch.cuda.synchronize()
        ts = []
        for _ in range(40):
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            e0.record(); gph.replay(); e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1) * 1000.0 / nlayers)
        for _ in range(20): gph.replay()
        torch.cuda.synchronize()
        snaps = [snapshot_moe(hws_l[i], mws_l[i], M_val) for i in range(nlayers)]
        stats = {"us_per_moe_median": statistics.median(ts), "us_per_moe_mean": sum(ts)/len(ts),
                 "us_per_moe_p10": sorted(ts)[4], "us_per_moe_p90": sorted(ts)[36],
                 "proj_39_ms": statistics.median(ts) * 39 / 1000.0}
        return stats, snaps, (gph, hws_l, mws_l, lps)

    base_graph = {}
    base_snaps = {}
    for mval in (1, 2, 3):
        s_, sn_, keep_ = run_graph_bench(fb, mval)
        base_graph[str(mval)] = s_; base_snaps[str(mval)] = sn_
        keep_ = None; torch.cuda.empty_cache()
        print(f"MoE base M={mval}: {s_['us_per_moe_median']:.2f}us/layer (39L={s_['proj_39_ms']:.3f}ms)", flush=True)

    moe_all = {"base_by_M": base_graph, "nlayers_weights": nlayers, "candidates": {}}
    res["moe_ablation_r2"] = moe_all
    save(res)

    for cname, cpath in cand_paths:
        try:
            clib = ctypes.CDLL(cpath)
            fc = bind_moe(clib)
            srows = run_single_exact(fc)
            s_ok = all(r["exact"] for r in srows)
            entry = {"lib": cpath, "single_layer_bit_exact": s_ok,
                     "single_bad_rows": [r for r in srows if not r["exact"]], "by_M": {}}
            for mval in (1, 2, 3):
                c_s, c_sn, keep_ = run_graph_bench(fc, mval)
                g_eq = all(torch.equal(base_snaps[str(mval)][i][k], c_sn[i][k]) for i in range(nlayers) for k in c_sn[i])
                keep_ = None; torch.cuda.empty_cache()
                entry["by_M"][str(mval)] = {"stats": c_s, "graph_outputs_exact_vs_base": bool(g_eq),
                    "delta_us_per_layer": base_graph[str(mval)]["us_per_moe_median"] - c_s["us_per_moe_median"],
                    "proj_39_ms_delta": base_graph[str(mval)]["proj_39_ms"] - c_s["proj_39_ms"]}
            moe_all["candidates"][cname] = entry
            bm = {k: round(v["delta_us_per_layer"], 2) for k, v in entry["by_M"].items()}
            gex = {k: v["graph_outputs_exact_vs_base"] for k, v in entry["by_M"].items()}
            print(f"MoE cand {cname}: single_exact={s_ok} graph_exact={gex} delta_us_per_layer(M1/M2/M3)={bm}", flush=True)
        except Exception as e:
            import traceback; traceback.print_exc()
            moe_all["candidates"][cname] = {"error": str(e)}
        save(res)

    # Phase timing profile via fixed moe_prof
    hcw = HCW(dev, 12000)
    mw = MW(dev, 13000)
    hws = HWS(dev, 4); mws = MWS(dev, 4)
    lp = make_lp(hcw, hws, mw, mws, inputs[3], 3)
    st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    for _ in range(10): fp(ctypes.byref(lp), st)
    torch.cuda.synchronize()
    ts_dev = torch.zeros(64, dtype=torch.int64, device="cuda")
    rows_ts = []
    for _ in range(30):
        fp(ctypes.byref(lp), st)
        torch.cuda.synchronize()
        rc = prof_lib.q4_prof_copy(ts_dev.data_ptr(), st)
        torch.cuda.synchronize()
        assert rc == 0
        rows_ts.append(ts_dev[:9].cpu().tolist())
    e_ts = []
    for _ in range(20):
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); fp(ctypes.byref(lp), st); e1.record(); torch.cuda.synchronize()
        e_ts.append(e0.elapsed_time(e1) * 1000.0)
    labels = [
        ("HC_S0_norm+bar", 0, 1),
        ("HC_S1_down_silu+bar", 1, 2),
        ("HC_S2_up_gate+bar", 2, 3),
        ("MoE_router+bar", 3, 4),
        ("MoE_topk+bar", 4, 5),
        ("MoE_S1_gateup+shared+bar", 5, 6),
        ("SwiGLU_mailbox+shared_down+bar", 6, 7),
        ("MoE_phaseB_down(+end bar)", 7, 8),
    ]
    wall_med_us = statistics.median(e_ts)
    span_ticks_med = statistics.median([r[8] - r[0] for r in rows_ts])
    # s_memrealtime on DTK is typically 10ns tick (100 ticks/us) or 1ns (1000 ticks/us); calibrate by wall
    ticks_per_us = span_ticks_med / wall_med_us if span_ticks_med > 0 else 100.0
    phases = {name: statistics.median([(r[b] - r[a]) / ticks_per_us for r in rows_ts]) for name, a, b in labels}
    res["moe_phase_profile"] = {"phases_us": phases, "markers_sum_us": sum(phases.values()),
                                "prof_kernel_event_wall_us": wall_med_us, "ticks_per_us": ticks_per_us,
                                "raw_first_row": rows_ts[0]}
    save(res)
    print("MoE phase profile:", json.dumps(res["moe_phase_profile"]), flush=True)

def main():
    res = {"meta": {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "prod_gemv": PROD_GEMV, "prod_moe": PROD_MOE}}
    torch.cuda.set_device(int(os.environ.get("BENCH_DEV", "0")))
    torch.cuda.init()
    # warmup torch cuda allocator
    x = torch.ones(1024, device="cuda"); torch.cuda.synchronize(); del x
    make_bw_probe(res)
    make_gemv_bench(res)
    make_moe_bench(res, nlayers=int(os.environ.get("MOE_NLAYERS", "16")))
    res["meta"]["done"] = True
    save(res)
    print("ALL DONE", flush=True)

if __name__ == "__main__":
    main()
