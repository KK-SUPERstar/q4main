"""G4 - operator throughput on the real device.

Timing uses device events, not wall clock around an async launch. A run whose
return code is non-zero is discarded rather than reported as a fast one, since
a failed launch returns almost instantly and would look like a record.
"""
from __future__ import annotations

import json
import time

import numpy as np

from ..base import Context, Stage, StageResult
from ..ops import native

WARMUP = 5
ITERS = 30
SEED = 20261211


def _stats(samples_ms):
    a = sorted(samples_ms)
    n = len(a)
    p = lambda q: a[min(n - 1, int(round(q * (n - 1))))]
    return {
        "median_ms": round(a[n // 2], 4),
        "p50_ms": round(p(0.50), 4),
        "p95_ms": round(p(0.95), 4),
        "min_ms": round(a[0], 4),
        "iters": n,
    }


class G4OpPerf(Stage):
    id = "G4"
    title = "operator throughput and effective bandwidth"
    requires_gpu = True
    timeout_s = 600.0

    def run(self, ctx: Context) -> StageResult:
        t0 = time.time()
        ev = ctx.evidence_dir(self.id)
        try:
            import torch
        except Exception as e:
            return self.error(t0, f"torch import failed: {e}", str(ev))
        if not torch.cuda.is_available():
            return self.skip(t0, "no accelerator visible")

        ops = native.NativeOps(ctx.ops_dir)
        rng = np.random.default_rng(SEED)
        dev = "cuda:0"
        res = {}
        problems = []

        def f16(a):
            return torch.from_numpy(a.astype(np.float16)).to(dev)

        def f32(a):
            return torch.from_numpy(a.astype(np.float32)).to(dev)

        def bench(launch, bytes_per_call, label):
            for _ in range(WARMUP):
                rc = launch()
                if rc != 0:
                    return None, rc
            native.sync()
            ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
            samples = []
            for _ in range(ITERS):
                ev0.record()
                rc = launch()
                ev1.record()
                torch.cuda.synchronize()
                if rc != 0:
                    return None, rc
                samples.append(ev0.elapsed_time(ev1))
            st = _stats(samples)
            st["effective_gbps"] = round(bytes_per_call / (st["median_ms"] * 1e6), 2)
            st["label"] = label
            return st, 0

        # gemv, two shapes: decode-like and prefill-like
        for N, K in ((4096, 4096), (11008, 4096)):
            Wn = (rng.standard_normal((N, K)) * 0.02).astype(np.float16)
            xn = (rng.standard_normal(K) * 0.5).astype(np.float16)
            Wt, xt = f16(Wn), f16(xn)
            yt = torch.zeros(N, dtype=torch.float32, device=dev)
            st, rc = bench(lambda: ops.gemv(Wt, xt, yt, N, K),
                           N * K * 2 + K * 2 + N * 4, f"gemv_{N}x{K}")
            if st is None:
                problems.append(f"gemv {N}x{K} rc={rc}")
            else:
                res[f"gemv_{N}x{K}"] = st

        # moe at M=1 and M=8
        for M in (1, 8):
            E, Nm, Km = 8, 2048, 4096
            Wm = (rng.standard_normal((E, Nm, Km)) * 0.02).astype(np.float16)
            Xm = (rng.standard_normal((E, M, Km)) * 0.5).astype(np.float16)
            Yt = torch.zeros(E, M, Nm, dtype=torch.float32, device=dev)
            rows = ops.moe_pick(M)
            st, rc = bench(lambda: ops.moe(f16(Wm), f16(Xm), Yt, E, Nm, Km, M, rows),
                           E * Nm * Km * 2 + E * M * Km * 2 + E * M * Nm * 4,
                           f"moe_M{M}_rows{rows}")
            if st is None:
                problems.append(f"moe M={M} rc={rc}")
            else:
                res[f"moe_M{M}"] = st

        # conv1d at a prefill-length sequence
        T, C, Kc = 512, 8192, 4
        xc = (rng.standard_normal((T, C)) * 0.5).astype(np.float16)
        wc = (rng.standard_normal((C, Kc)) * 0.3).astype(np.float16)
        bc = (rng.standard_normal(C) * 0.1).astype(np.float16)
        yc = torch.zeros(T, C, dtype=torch.float16, device=dev)
        st, rc = bench(lambda: ops.gdn_conv1d(f16(xc), f16(wc), f16(bc), yc, T, C, Kc),
                       T * C * 2 * 2 + C * Kc * 2, f"conv1d_T{T}_C{C}")
        if st is None:
            problems.append(f"conv1d rc={rc}")
        else:
            res["conv1d"] = st

        # gdn decode at production geometry
        Hv, Hk, D = 32, 16, 128
        Sn = (rng.standard_normal((Hv, D, D)) * 0.1).astype(np.float32)
        qn = (rng.standard_normal((Hk, D)) * 0.5).astype(np.float32)
        kn = (rng.standard_normal((Hk, D)) * 0.5).astype(np.float32)
        vn = (rng.standard_normal((Hv, D)) * 0.5).astype(np.float32)
        bn = rng.uniform(0.1, 1.0, Hv).astype(np.float32)
        gn = rng.uniform(-0.5, 0.5, Hv).astype(np.float32)
        St = f32(Sn)
        qt, kt, vt, bt, gt = f32(qn), f32(kn), f32(vn), f32(bn), f32(gn)
        ot = torch.zeros(Hv, D, dtype=torch.float32, device=dev)
        st, rc = bench(lambda: ops.gdn_decode(St, qt, kt, vt, bt, gt, ot,
                                              Hv, Hk, D, 128),
                       Hv * D * D * 4 * 2, f"gdn_decode_Hv{Hv}")
        if st is None:
            problems.append(f"gdn_decode rc={rc}")
        else:
            res["gdn_decode"] = st

        res["device"] = str(torch.cuda.get_device_name(0))

        # A relative check against this run's own gemv numbers, because an
        # absolute threshold would need a peak-bandwidth figure that varies by
        # card. A moe kernel two orders of magnitude below gemv on the same
        # card is a shape problem, not a memory limit, and the report should
        # say so instead of presenting it as normal.
        g = [v["effective_gbps"] for k, v in res.items()
             if k.startswith("gemv_") and isinstance(v, dict)]
        m = [v["effective_gbps"] for k, v in res.items()
             if k.startswith("moe_") and isinstance(v, dict)]
        if g and m and max(m) * 100 < max(g):
            for k, v in res.items():
                if k.startswith("moe_") and isinstance(v, dict):
                    v["anomalously_slow_vs_gemv"] = True
            res["moe_vs_gemv_note"] = (
                f"moe {max(m):.2f} GB/s vs gemv {max(g):.2f} GB/s; "
                f"gap over 100x, so this is a kernel shape problem rather "
                f"than a bandwidth ceiling")

        (ev / "perf.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))

        if problems:
            return self.fail(t0, "; ".join(problems), res, str(ev))
        lines = ", ".join(f"{k} {v['median_ms']}ms/{v['effective_gbps']}GBs"
                          for k, v in res.items() if isinstance(v, dict))
        return self.ok(t0, lines, res, str(ev))
