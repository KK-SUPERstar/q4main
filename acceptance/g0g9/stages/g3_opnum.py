"""G3 - numerical correctness of the four native operators.

Each operator is checked against the CPU reference transcribed from its own
kernel source. A kernel that loads and returns 0 is not correct until the
numbers match, so load success (G2) is deliberately not reused here.
"""
from __future__ import annotations

import json
import time

import numpy as np

from ..base import Context, Stage, StageResult
from ..ops import native, refs

TOL = {"gemv": 1e-2, "moe": 1e-2, "conv1d": 2e-2, "gdn_decode": 1e-2}
SEED = 20261210


class G3OpNumerics(Stage):
    id = "G3"
    title = "operator numerics vs CPU reference"
    requires_gpu = True
    timeout_s = 300.0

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
        out = {}
        problems = []

        def f16(a):
            return torch.from_numpy(a.astype(np.float16)).to(dev)

        def f32(a):
            return torch.from_numpy(a.astype(np.float32)).to(dev)

        # ---- gemv: y[N] = W[N,K] x[K] -----------------------------------
        N, K = 4096, 4096
        Wn = (rng.standard_normal((N, K)) * 0.02).astype(np.float16)
        xn = (rng.standard_normal(K) * 0.5).astype(np.float16)
        Wt, xt = f16(Wn), f16(xn)
        yt = torch.zeros(N, dtype=torch.float32, device=dev)
        rc = ops.gemv(Wt, xt, yt, N, K)
        native.sync()
        e = refs.rel_err(refs.ref_gemv(Wn, xn), yt.cpu().numpy())
        out["gemv"] = {"rc": rc, "rel_err": e, "tol": TOL["gemv"],
                       "N": N, "K": K, "impl_pick": ops.gemv_pick(N, K)}
        if rc != 0 or e > TOL["gemv"]:
            problems.append(f"gemv rc={rc} rel_err={e:.3e}")

        # ---- moe: Y[E,M,N] = W[E,N,K] @ X[E,M,K] ------------------------
        E, Nm, Km, M = 4, 512, 512, 2
        Wm = (rng.standard_normal((E, Nm, Km)) * 0.05).astype(np.float16)
        Xm = (rng.standard_normal((E, M, Km)) * 0.5).astype(np.float16)
        Yt = torch.zeros(E, M, Nm, dtype=torch.float32, device=dev)
        rows = ops.moe_pick(M)
        rc = ops.moe(f16(Wm), f16(Xm), Yt, E, Nm, Km, M, rows)
        native.sync()
        e = refs.rel_err(refs.ref_moe(Wm, Xm), Yt.cpu().numpy())
        out["moe"] = {"rc": rc, "rel_err": e, "tol": TOL["moe"],
                      "E": E, "N": Nm, "K": Km, "M": M, "rows": rows}
        if rc != 0 or e > TOL["moe"]:
            problems.append(f"moe rc={rc} rel_err={e:.3e}")

        # ---- conv1d: causal depthwise, zero padded left ------------------
        T, C, Kc = 16, 512, 4
        xc = (rng.standard_normal((T, C)) * 0.5).astype(np.float16)
        wc = (rng.standard_normal((C, Kc)) * 0.3).astype(np.float16)
        bc = (rng.standard_normal(C) * 0.1).astype(np.float16)
        yc = torch.zeros(T, C, dtype=torch.float16, device=dev)
        rc = ops.gdn_conv1d(f16(xc), f16(wc), f16(bc), yc, T, C, Kc)
        native.sync()
        e = refs.rel_err(refs.ref_conv1d(xc, wc, bc, Kc),
                         yc.cpu().numpy().astype(np.float32))
        out["conv1d"] = {"rc": rc, "rel_err": e, "tol": TOL["conv1d"],
                         "T": T, "C": C, "K": Kc}
        if rc != 0 or e > TOL["conv1d"]:
            problems.append(f"conv1d rc={rc} rel_err={e:.3e}")

        # ---- gdn decode: in-place state update --------------------------
        Hv, Hk, D = 8, 4, 128
        Sn = (rng.standard_normal((Hv, D, D)) * 0.1).astype(np.float32)
        qn = (rng.standard_normal((Hk, D)) * 0.5).astype(np.float32)
        kn = (rng.standard_normal((Hk, D)) * 0.5).astype(np.float32)
        vn = (rng.standard_normal((Hv, D)) * 0.5).astype(np.float32)
        bn = rng.uniform(0.1, 1.0, Hv).astype(np.float32)
        gn = rng.uniform(-0.5, 0.5, Hv).astype(np.float32)
        St = f32(Sn)
        ot = torch.zeros(Hv, D, dtype=torch.float32, device=dev)
        rc = ops.gdn_decode(St, f32(qn), f32(kn), f32(vn), f32(bn), f32(gn),
                            ot, Hv, Hk, D, 128)
        native.sync()
        Sref, oref = refs.ref_gdn_decode(Sn, qn, kn, vn, bn, gn, Hv, Hk, D)
        eo = refs.rel_err(oref, ot.cpu().numpy())
        es = refs.rel_err(Sref, St.cpu().numpy())
        out["gdn_decode"] = {"rc": rc, "rel_err_o": eo, "rel_err_s": es,
                             "tol": TOL["gdn_decode"], "Hv": Hv, "Hk": Hk, "D": D}
        if rc != 0 or eo > TOL["gdn_decode"] or es > TOL["gdn_decode"]:
            problems.append(f"gdn_decode rc={rc} o={eo:.3e} s={es:.3e}")

        out["seed"] = SEED
        out["probe"] = ops.probe()
        (ev / "numerics.json").write_text(
            json.dumps(out, indent=2, ensure_ascii=False))
        for name, v in out.items():
            if isinstance(v, dict):
                (ev / f"{name}.txt").write_text(json.dumps(v, indent=2))

        if problems:
            return self.fail(t0, "; ".join(problems), out, str(ev))
        worst = max(v["rel_err"] for k, v in out.items()
                    if isinstance(v, dict) and "rel_err" in v)
        return self.ok(t0, f"4 operators match reference, worst rel_err {worst:.2e}",
                       out, str(ev))
