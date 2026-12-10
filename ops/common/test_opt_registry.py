"""Regression tests for the optimisation registry.

Run on a CPU-only node: `python3 ops/common/test_opt_registry.py`.
These are the checks that stop "accepted but silently disabled" from shipping.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.opt_registry import (  # noqa: E402
    Capability, OptFeature, Registry, build_default_registry,
    HW_VERIFIED, BENCH_VERIFIED, REJECTED, POLICY_OFF, POLICY_AUTO,
)

FAIL = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name}  {detail}")
        FAIL.append(name)


def main():
    # ---- 1. gfx906: bench-verified AUTO features are on, REJECTED are off ----
    print("\n[1] gfx906 resolution")
    r = build_default_registry()
    cap906 = Capability(arch="gfx906", warp_size=64, cu=64, dtk="26.10")
    res = r.resolve(cap906)
    check("gemv enabled on gfx906", res["b01.gemv_dispatch"].enabled)
    check("mlp_full_fusion disabled (REJECTED)", not res["b04.mlp_full_fusion"].enabled)
    check("mlp_full_fusion says why",
          "no gain" in res["b04.mlp_full_fusion"].reason)
    check("graph_capture disabled (REJECTED)", not res["c03.graph_capture"].enabled)
    check("qsa_sparse disabled (policy OFF, not accepted)",
          not res["b06.qsa_sparse_v4"].enabled)

    # ---- 2. no warnings while nothing is accepted ----
    print("\n[2] no false warnings")
    check("zero warnings on gfx906", len(r.warnings) == 0, str(r.warnings))

    # ---- 3. effectiveness: flags alone do not count ----
    print("\n[3] effectiveness check")
    bad = r.assert_effective()
    n_enabled = sum(1 for v in r.resolve(r._cap).values() if v.enabled)
    check("all enabled features reported uncalled", len(bad) == n_enabled, f"{len(bad)} of {n_enabled}")
    for fid in ("b01.gemv_dispatch", "b05.gdn_decode_v2", "c04.mtp_fc_fused"):
        r.note_call(fid, 3)
    bad = r.assert_effective()
    check("calling clears them", len(bad) == n_enabled - 3, f"{len(bad)}: {bad}")
    check("still flags the untouched ones",
          any("b04.moe_grouped" in b for b in bad))

    # ---- 4. HW acceptance on an arch auto-promotes over a stale OFF default ----
    print("\n[4] auto-promotion after acceptance")
    r2 = build_default_registry()
    feat = r2.get("b06.qsa_sparse_v4")
    check("starts as policy OFF", feat.default_policy == POLICY_OFF)
    feat.acceptance["gfx906"] = {"correct": True, "stable": True, "perf_ok": True,
                                 "date": "2026-12-09"}
    res2 = r2.resolve(cap906)
    check("promoted to enabled", res2["b06.qsa_sparse_v4"].enabled)
    check("reason names the promotion",
          "auto-promoted" in res2["b06.qsa_sparse_v4"].reason,
          res2["b06.qsa_sparse_v4"].reason)
    check("no warning when promoted", len(r2.warnings) == 0, str(r2.warnings))

    # ---- 5. accepted on the wrong arch is not a promotion ----
    print("\n[5] acceptance is per-arch")
    r3 = build_default_registry()
    r3.get("c04.mtp_fc_fused").acceptance["gfx936"] = {
        "correct": True, "stable": True, "perf_ok": True}
    res3 = r3.resolve(cap906)
    check("gfx936 acceptance does not enable on gfx906",
          res3["c04.mtp_fc_fused"].accepted is False)

    # ---- 6. accepted yet blocked by a precondition raises a warning ----
    print("\n[6] accepted-but-blocked warns")
    r4 = Registry()
    r4.register(OptFeature(
        fid="x.test", board="B99", name="t", impl="t", hw=("gfx906",),
        status=HW_VERIFIED, correctness="exact", speedup="2x",
        preconditions=("tp==2",), default_policy=POLICY_AUTO,
        acceptance={"gfx906": {"correct": True, "stable": True, "perf_ok": True}}))
    res4 = r4.resolve(Capability(arch="gfx906", warp_size=64, cu=64, tp=1))
    check("disabled by tp==2 precondition", not res4["x.test"].enabled)
    check("warning emitted", len(r4.warnings) == 1, str(r4.warnings))
    check("warning names the feature", "x.test" in r4.warnings[0])

    # ---- 7. unknown precondition fails closed ----
    print("\n[7] unknown predicate fails closed")
    r5 = Registry()
    r5.register(OptFeature(
        fid="x.unknown", board="B99", name="u", impl="u", hw=("gfx906",),
        status=BENCH_VERIFIED, correctness="exact", speedup="1x",
        preconditions=("some_future_flag",), default_policy=POLICY_AUTO))
    res5 = r5.resolve(Capability(arch="gfx906", warp_size=64, cu=64))
    check("disabled", not res5["x.unknown"].enabled)
    check("reason is explicit", "precondition" in res5["x.unknown"].reason)

    # ---- 8. rejected never turns on, even with ON policy ----
    print("\n[8] REJECTED is terminal")
    r6 = Registry()
    r6.register(OptFeature(
        fid="x.rej", board="B99", name="r", impl="r", hw=("gfx906",),
        status=REJECTED, correctness="ok", speedup="slower",
        default_policy="ON"))
    res6 = r6.resolve(Capability(arch="gfx906", warp_size=64, cu=64))
    check("REJECTED stays off despite policy ON", not res6["x.rej"].enabled)

    # ---- 9. status_dict is JSON-serialisable and carries every required field ----
    print("\n[9] status payload")
    import json
    d = r2.status_dict()
    s = json.dumps(d)
    check("serialises", len(s) > 100)
    row = [f for f in d["features"] if f["fid"] == "c04.mtp_fc_fused"][0]
    for k in ("status", "enabled", "backend", "reason", "calls", "effective",
              "fallback", "correctness", "speedup", "accepted", "policy"):
        check(f"row has {k}", k in row)

    print("\n" + ("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED: {FAIL}"))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
