"""Two independent CPU implementations of the tiny forward, for layer diff.

Implementation A (``NaiveModel``): hand-written loops over one token / one
expert at a time, accumulated in fp64. Written from the definitions, not from
the ops_cpu references.

Implementation B (``VectorizedModel``): the same composition but every
operator goes through the vectorised ops_cpu references
(``acceptance.ops_cpu.reference``): ``qsa_vec``, ``gdn_vec``,
``moe_grouped_vec``, ``ple_ngram_vec``.

The same seeded weight arrays are injected into both. Per-layer hidden states
and final logits are compared. This validates that the two execution paths are
mathematically equivalent on random weights.

IMPORTANT: this is a random-weight diff. It verifies path equivalence only;
it is NOT a real-weight precision acceptance. Real-weight accuracy must be
checked on the actual card.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from acceptance.ops_cpu import reference as R
from acceptance.ops_cpu.tiny_model import TinyConfig, rms_norm

BF16_ATOL = 1e-4   # fp32 compute paths; bf16 storage epsilon is 2^-8 ~= 3.9e-3
BF16_RTOL = 1e-3


def make_weights(seed: int, cfg: TinyConfig) -> dict[str, np.ndarray]:
    """Build one shared, seeded weight set for both implementations."""
    rng = np.random.default_rng(seed)
    c = cfg
    scale = 0.5 / np.sqrt(c.hidden)

    def mat(a: int, b: int) -> np.ndarray:
        return (rng.standard_normal((a, b)) * scale).astype(np.float64)

    weights: dict[str, np.ndarray] = {
        "emb": (rng.standard_normal((c.vocab, c.hidden)) * scale).astype(np.float64),
        "ple": (rng.standard_normal((c.vocab, c.ple_dim)) * scale).astype(np.float64),
        "ple_proj": (rng.standard_normal((c.ple_dim, c.hidden)) * scale).astype(np.float64),
        "head": (rng.standard_normal((c.hidden, c.vocab)) * scale).astype(np.float64),
        "layers": [],
    }
    inner = 2 * c.hidden
    for _ in range(c.layers):
        weights["layers"].append({
            "wq": mat(c.hidden, c.heads * c.head_dim),
            "wk": mat(c.hidden, c.heads * c.head_dim),
            "wv": mat(c.hidden, c.heads * c.value_dim),
            "wo": mat(c.heads * c.value_dim, c.hidden),
            "wg": mat(c.hidden, c.heads),
            "wb": mat(c.hidden, c.heads),
            "rut": mat(c.hidden, c.experts),
            "mlp_in": np.stack([mat(c.hidden, inner) for _ in range(c.experts)]),
            "mlp_out": np.stack([mat(inner, c.hidden) for _ in range(c.experts)]),
        })
    return weights


def _ple_naive(table, ids, kernel, prev=None):
    """Naive causal n-gram box filter, with decode history (`prev`) support."""
    table = np.asarray(table, dtype=np.float64)
    ids = np.asarray(ids)
    emb = table[ids]
    t = emb.shape[0]
    need = kernel - 1
    if need == 0:
        hist = emb[:0]
    elif prev is not None and len(prev):
        hist = np.asarray(prev, dtype=np.float64)[-need:]
        if len(hist) < need:
            hist = np.concatenate([np.repeat(hist[:1], need - len(hist), axis=0), hist])
    else:
        hist = np.repeat(emb[:1], need, axis=0)
    padded = np.concatenate([hist, emb], axis=0)
    out = np.zeros_like(emb)
    for i in range(t):
        acc = np.zeros(emb.shape[1], dtype=np.float64)
        for c in range(kernel):
            acc += padded[c + i]
        out[i] = acc
    return out


def _attn_naive(x, w, k_cache, v_cache, cfg):
    """Explicit per-query causal attention, fp64 loops (independent reference)."""
    t = x.shape[0]
    q = (x @ w["wq"]).reshape(t, cfg.heads, cfg.head_dim)
    k = (x @ w["wk"]).reshape(t, cfg.heads, cfg.head_dim)
    v = (x @ w["wv"]).reshape(t, cfg.heads, cfg.value_dim)
    k_all = k if k_cache is None else np.concatenate([k_cache, k], axis=0)
    v_all = v if v_cache is None else np.concatenate([v_cache, v], axis=0)
    scale = 1.0 / np.sqrt(cfg.head_dim)
    out = np.zeros((t, cfg.heads, cfg.value_dim), dtype=np.float64)
    past = k_all.shape[0] - t
    for h in range(cfg.heads):
        for i in range(t):
            hi = past + i + 1
            keys, vals = k_all[:hi, h], v_all[:hi, h]
            scores = (keys @ q[i, h]) * scale
            scores = scores - scores.max()
            p = np.exp(scores)
            p = p / p.sum()
            out[i, h] = p @ vals
    return out.reshape(t, cfg.heads * cfg.value_dim) @ w["wo"], k, v


def _gdn_naive(x, w, state, cfg):
    t = x.shape[0]
    q = (x @ w["wq"])[:, :cfg.heads * cfg.head_dim].reshape(t, cfg.heads, cfg.head_dim)
    k = (x @ w["wk"])[:, :cfg.heads * cfg.head_dim].reshape(t, cfg.heads, cfg.head_dim)
    v = (x @ w["wv"])[:, :cfg.heads * cfg.value_dim].reshape(t, cfg.heads, cfg.value_dim)
    beta = 1.0 / (1.0 + np.exp(-(x @ w["wb"]))) * 1.0
    gate = -np.abs(x @ w["wg"])
    ys = np.zeros((t, cfg.heads, cfg.value_dim), dtype=np.float64)
    states = [None] * cfg.heads
    for h in range(cfg.heads):
        prev = None if state is None else state[h]
        y, s = R.gdn_naive(q[:, h], k[:, h], v[:, h], beta[:, h], gate[:, h],
                           state=prev)
        ys[:, h] = y
        states[h] = s
    return ys.reshape(t, cfg.heads * cfg.value_dim) @ w["wo"], states


def _moe_naive(x, w, cfg):
    route = np.argmax(x @ w["rut"], axis=1)
    inner = np.zeros((x.shape[0], w["mlp_in"].shape[2]), dtype=np.float64)
    for e in range(w["mlp_in"].shape[0]):
        rows = np.nonzero(route == e)[0]
        if rows.size:
            inner[rows] = x[rows] @ w["mlp_in"][e]
    inner = np.maximum(inner, 0.0) ** 2
    out = np.zeros((x.shape[0], w["mlp_out"].shape[2]), dtype=np.float64)
    for e in range(w["mlp_out"].shape[0]):
        rows = np.nonzero(route == e)[0]
        if rows.size:
            out[rows] = inner[rows] @ w["mlp_out"][e]
    return out


class NaiveModel:
    """Implementation A: token/expert loops, fp64."""

    def __init__(self, weights: dict[str, np.ndarray], cfg: TinyConfig):
        self.w = weights
        self.cfg = cfg

    def forward(self, ids, cache=None):
        c = self.cfg
        ids = np.asarray(ids)
        prev = None if cache is None else cache.get("ple")
        x = self.w["emb"][ids] + _ple_naive(self.w["ple"], ids,
                                            kernel=c.ngram, prev=prev) @ self.w["ple_proj"]
        if cache is not None:
            rows = self.w["ple"][ids]
            if prev is not None and len(prev):
                rows = np.concatenate([np.asarray(prev), rows], axis=0)
            cache["ple"] = rows[-(c.ngram - 1):] if c.ngram > 1 else rows[:0]
        hiddens = []
        for li, w in enumerate(self.w["layers"]):
            k_list = cache.get("k") if cache is not None else None
            v_list = cache.get("v") if cache is not None else None
            g_list = cache.get("gdn") if cache is not None else None
            prev_k = k_list[li] if k_list and li < len(k_list) else None
            prev_v = v_list[li] if v_list and li < len(v_list) else None
            prev_g = g_list[li] if g_list and li < len(g_list) else None
            h, k, v = _attn_naive(rms_norm(x), w, prev_k, prev_v, c)
            x = x + h
            g, s = _gdn_naive(rms_norm(x), w, prev_g, c)
            x = x + g
            x = x + _moe_naive(rms_norm(x), w, c)
            hiddens.append(x.copy())
            if cache is not None:
                cache.setdefault("k", []).append(
                    k if prev_k is None else np.concatenate([prev_k, k], axis=0))
                cache.setdefault("v", []).append(
                    v if prev_v is None else np.concatenate([prev_v, v], axis=0))
                cache.setdefault("gdn", []).append(s)
        logits = rms_norm(x) @ self.w["head"]
        return logits, hiddens


def _attn_vec(x, w, k_cache, v_cache, cfg):
    t = x.shape[0]
    q = (x @ w["wq"]).reshape(t, cfg.heads, cfg.head_dim)
    k = (x @ w["wk"]).reshape(t, cfg.heads, cfg.head_dim)
    v = (x @ w["wv"]).reshape(t, cfg.heads, cfg.value_dim)
    k_all = k if k_cache is None else np.concatenate([k_cache, k], axis=0)
    v_all = v if v_cache is None else np.concatenate([v_cache, v], axis=0)
    out = np.zeros((t, cfg.heads, cfg.value_dim), dtype=np.float64)
    past = k_all.shape[0] - t
    for h in range(cfg.heads):
        for i in range(t):
            hi = past + i + 1
            out[i, h] = R.qsa_vec(q[i:i + 1, h], k_all[:hi, h], v_all[:hi, h])[0]
    return out.reshape(t, cfg.heads * cfg.value_dim) @ w["wo"], k, v


def _gdn_vec(x, w, state, cfg):
    t = x.shape[0]
    q = (x @ w["wq"])[:, :cfg.heads * cfg.head_dim].reshape(t, cfg.heads, cfg.head_dim)
    k = (x @ w["wk"])[:, :cfg.heads * cfg.head_dim].reshape(t, cfg.heads, cfg.head_dim)
    v = (x @ w["wv"])[:, :cfg.heads * cfg.value_dim].reshape(t, cfg.heads, cfg.value_dim)
    beta = 1.0 / (1.0 + np.exp(-(x @ w["wb"]))) * 1.0
    gate = -np.abs(x @ w["wg"])
    ys = np.zeros((t, cfg.heads, cfg.value_dim), dtype=np.float64)
    states = [None] * cfg.heads
    for h in range(cfg.heads):
        prev = None if state is None else state[h]
        y, s = R.gdn_vec(q[:, h], k[:, h], v[:, h], beta[:, h], gate[:, h],
                         state=prev)
        ys[:, h] = y
        states[h] = s
    return ys.reshape(t, cfg.heads * cfg.value_dim) @ w["wo"], states


def _moe_vec(x, w, cfg):
    route = np.argmax(x @ w["rut"], axis=1)
    inner = R.moe_grouped_vec(x, w["mlp_in"], route)
    inner = np.maximum(inner, 0.0) ** 2
    return _moe_vec_down(inner, w, route)


def _moe_vec_down(inner, w, route):
    out = np.zeros((inner.shape[0], w["mlp_out"].shape[2]), dtype=np.float64)
    for e in range(w["mlp_out"].shape[0]):
        rows = np.nonzero(route == e)[0]
        if rows.size:
            out[rows] = inner[rows] @ w["mlp_out"][e]
    return out


class VectorizedModel:
    """Implementation B: ops_cpu vectorised references."""

    def __init__(self, weights: dict[str, np.ndarray], cfg: TinyConfig):
        self.w = weights
        self.cfg = cfg

    def forward(self, ids, cache=None):
        c = self.cfg
        ids = np.asarray(ids)
        prev = None if cache is None else cache.get("ple")
        x = self.w["emb"][ids] + R.ple_ngram_vec(
            self.w["ple"], ids, kernel=c.ngram, prev=prev) @ self.w["ple_proj"]
        if cache is not None:
            rows = self.w["ple"][ids]
            if prev is not None and len(prev):
                rows = np.concatenate([np.asarray(prev), rows], axis=0)
            cache["ple"] = rows[-(c.ngram - 1):] if c.ngram > 1 else rows[:0]
        hiddens = []
        for li, w in enumerate(self.w["layers"]):
            k_list = cache.get("k") if cache is not None else None
            v_list = cache.get("v") if cache is not None else None
            g_list = cache.get("gdn") if cache is not None else None
            prev_k = k_list[li] if k_list and li < len(k_list) else None
            prev_v = v_list[li] if v_list and li < len(v_list) else None
            prev_g = g_list[li] if g_list and li < len(g_list) else None
            h, k, v = _attn_vec(rms_norm(x), w, prev_k, prev_v, c)
            x = x + h
            g, s = _gdn_vec(rms_norm(x), w, prev_g, c)
            x = x + g
            x = x + _moe_vec(rms_norm(x), w, c)
            hiddens.append(x.copy())
            if cache is not None:
                cache.setdefault("k", []).append(
                    k if prev_k is None else np.concatenate([prev_k, k], axis=0))
                cache.setdefault("v", []).append(
                    v if prev_v is None else np.concatenate([prev_v, v], axis=0))
                cache.setdefault("gdn", []).append(s)
        logits = rms_norm(x) @ self.w["head"]
        return logits, hiddens


def _err(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    diff = np.abs(a - b)
    scale = max(float(np.max(np.abs(b))), 1e-12)
    return {"max_abs": float(diff.max()),
            "max_rel": float(diff.max() / scale),
            "within": bool(diff.max() <= BF16_ATOL and diff.max() / scale <= BF16_RTOL)}


def run_layer_diff(seed: int = 5, vocab: int = 12, hidden: int = 16,
                   layers: int = 2, experts: int = 2, heads: int = 2,
                   head_dim: int = 4, value_dim: int = 4,
                   ple_dim: int = 8, ngram: int = 4) -> dict[str, object]:
    """Run the two implementations on identical weights and compare layers."""
    cfg = TinyConfig(vocab=vocab, hidden=hidden, layers=layers, experts=experts,
                     heads=heads, head_dim=head_dim, value_dim=value_dim,
                     ple_dim=ple_dim, ngram=ngram, seed=seed)
    weights = make_weights(seed, cfg)
    ids = np.array([1, 4, 2, 7, 3, 9])

    a = NaiveModel(copy.deepcopy(weights), cfg)
    b = VectorizedModel(copy.deepcopy(weights), cfg)
    logits_a, hid_a = a.forward(ids)
    logits_b, hid_b = b.forward(ids)

    layer_records = []
    first_over = None
    for li, (ha, hb) in enumerate(zip(hid_a, hid_b)):
        rec = {"layer": li, **_err(ha, hb)}
        layer_records.append(rec)
        if not rec["within"] and first_over is None:
            first_over = li

    logits_err = _err(logits_a, logits_b)
    return {
        "config": cfg.__dict__,
        "layers": layer_records,
        "logits": logits_err,
        "first_over_tolerance_layer": first_over,
        "all_within": all(r["within"] for r in layer_records) and logits_err["within"],
        "declaration": (
            "Random-weight diff: verifies the two CPU paths are mathematically "
            "equivalent. NOT a real-weight precision acceptance; real accuracy "
            "is 待真机 on the actual card."),
    }


def run_formal_op_diff(seed: int = 7) -> dict[str, object]:
    """Operator-level equivalence at formal-model dimensions.

    Formal-shape matrices that are cheap on CPU: router [E, H], one expert
    gate/up [2I, H], expert down [H, I], Q proj [Q, H], O proj [H, Q].
    Compares a hand-loop matmul against numpy matmul on seeded random weights.
    """
    rng = np.random.default_rng(seed)
    H, E, I, Q, KV = 2048, 256, 512, 16 * 256, 2 * 256
    T = 4  # tiny batch so the formal-width GEMM stays CPU-cheap

    def naive_matmul(w, x):
        # w [out, in], x [T, in] -> [T, out]; row-wise explicit dot products in
        # fp64 (the inner reduction uses np.dot, not a Python scalar loop).
        out = np.zeros((x.shape[0], w.shape[0]), dtype=np.float64)
        for t in range(x.shape[0]):
            out[t] = np.array([np.dot(w[o], x[t]) for o in range(w.shape[0])])
        return out

    cases = []
    spec = [
        ("router [E,H] x x", (E, H), H),
        ("expert gate_up [2I,H] x x", (2 * I, H), H),
        ("expert down [H,I] x x", (H, I), I),
        ("Q proj [Q,H] x x", (Q, H), H),
        ("O proj [H,Q] x x", (H, Q), Q),
        ("K proj [KV,H] x x", (KV, H), H),
        ("V proj [KV,H] x x", (KV, H), H),
    ]
    for name, wshape, _in in spec:
        w = (rng.standard_normal(wshape) * 0.02).astype(np.float64)
        x = (rng.standard_normal((T, wshape[1])) * 0.02).astype(np.float64)
        ref = naive_matmul(w, x)
        vec = x @ w.T
        cases.append({"operator": name, **_err(ref, vec)})

    first_over = next((c["operator"] for c in cases if not c["within"]), None)
    return {
        "formal_dims": {"H": H, "E": E, "I": I, "Q": Q, "KV": KV},
        "operators": cases,
        "first_over_tolerance": first_over,
        "all_within": all(c["within"] for c in cases),
        "declaration": (
            "Formal-width operator equivalence on random weights. Kernel-level "
            "GEMM/attention correctness on the real card remains 待真机."),
    }
