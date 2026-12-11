"""operator_shape_tests.py — 算子级形状契约测试（T=1/T=8）。

契约：X[T,H] @ W[O,I].T -> Y[T,O]；gate/up 拼接 [2I,H] 切分。
"""
import json
import numpy as np
from pathlib import Path

H, I, E, V = 2048, 512, 8, 4096


def check(op, x, w, y, x_last):
    T = x.shape[0]
    assert x.ndim == 2 and x.shape[1] == x_last, \
        f"[{op}] 输入 {x.shape} 预期 [T,{x_last}]"
    assert w.ndim == 2 and w.shape[1] == x_last, \
        f"[{op}] 权重 {w.shape} 预期 [O,{x_last}]"
    assert y.shape == (T, w.shape[0]), \
        f"[{op}] 输出 {y.shape} 预期 [T,{w.shape[0]}]"
    return True


def t_hc(T):
    rng = np.random.default_rng(1)
    x = rng.standard_normal((T, H))
    w = rng.standard_normal((H, H))
    y = x @ w.T
    check("hc_mix", x, w, y, H)
    return {"op": "hc_mix", "T": T, "ok": True, "y": list(y.shape)}


def t_router(T):
    rng = np.random.default_rng(2)
    x = rng.standard_normal((T, H))
    w = rng.standard_normal((E, H))
    y = x @ w.T
    check("router", x, w, y, H)
    return {"op": "router", "T": T, "ok": True, "top8": [int(i) for i in np.argsort(y[-1])[-E:]]}


def t_moe(T):
    rng = np.random.default_rng(3)
    x = rng.standard_normal((T, H))
    w13 = rng.standard_normal((2 * I, H))
    w2 = rng.standard_normal((H, I))
    G = x @ w13[:I].T
    U = x @ w13[I:].T
    check("moe_w13", x, w13[:I], G, H)
    Hs = G / (1 + np.exp(-G)) * U
    Y = Hs @ w2.T
    check("moe_w2", Hs, w2, Y, I)
    return {"op": "moe", "T": T, "ok": True, "G": list(G.shape), "Y": list(Y.shape)}


def t_lm(T):
    rng = np.random.default_rng(4)
    x = rng.standard_normal((T, H))
    w = rng.standard_normal((V, H))
    y = x @ w.T
    check("lm_head", x, w, y, H)
    return {"op": "lm_head", "T": T, "ok": True, "y": list(y.shape)}


def main():
    results = []
    for T in (1, 8):
        results.append(t_hc(T))
        results.append(t_router(T))
        results.append(t_moe(T))
        results.append(t_lm(T))
    out = {"results": results, "all_pass": all(r["ok"] for r in results),
           "contract": "X[T,H] @ W[O,I].T -> Y[T,O]"}
    print(json.dumps(out, indent=1)[:1600])
    here = Path(__file__).parent
    with open(here / "operator_shape_tests.json", "w") as f:
        json.dump(out, f, indent=1)
    print("OPERATOR_SHAPE_OK:", out["all_pass"])
    import sys
    sys.exit(0 if out["all_pass"] else 1)


if __name__ == "__main__":
    main()
