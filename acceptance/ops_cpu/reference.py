"""CPU references for the operator families the gfx906 sources implement.

A reference is only worth something if it is independent of the thing it checks.
Each operator below therefore has two implementations: a literal transcription of
the documented recurrence (loops, one step at a time) and a vectorised one. They
are written from the maths, not from the HIP source, so a shared mistake in the
kernel and the reference is not the default outcome.

Precision is part of the contract, not an afterthought. The kernels take fp16 or
bf16 in and accumulate in fp32, so the references compute in fp64 and the tests
compare the low-precision path against that exact answer with a tolerance derived
from the storage format's epsilon - never against another low-precision run.
"""
from __future__ import annotations

import numpy as np

FP16_EPS = float(np.finfo(np.float16).eps)
BF16_EPS = 2.0 ** -8  # bfloat16 has 8 explicit mantissa bits


def _as(x, dtype):
    return np.asarray(x).astype(dtype)


# -- GEMV -------------------------------------------------------------------
def gemv_naive(w, x):
    """y[i] = sum_k w[i, k] * x[k], accumulated in fp32, one term at a time."""
    w = _as(w, np.float32)
    x = _as(x, np.float32)
    out = np.zeros(w.shape[0], dtype=np.float32)
    for i in range(w.shape[0]):
        acc = np.float32(0.0)
        for k in range(w.shape[1]):
            acc = np.float32(acc + w[i, k] * x[k])
        out[i] = acc
    return out


def gemv_vec(w, x):
    return (_as(w, np.float32) @ _as(x, np.float32)).astype(np.float32)


def gemv_kernel_semantics(w, x):
    """What the kernel promises: fp16 in, fp32 accumulate, fp16 out."""
    y = gemv_vec(_as(w, np.float16), _as(x, np.float16))
    return y.astype(np.float16)


# -- GEMM / grouped GEMM (MoE) ----------------------------------------------
def moe_grouped_naive(x, w, expert_of_token):
    """out[t] = W[e(t)] @ x[t] for every token, gathered per expert."""
    x = _as(x, np.float32)
    w = _as(w, np.float32)
    out = np.zeros((x.shape[0], w.shape[2]), dtype=np.float32)
    for t in range(x.shape[0]):
        e = int(expert_of_token[t])
        acc = np.zeros(w.shape[2], dtype=np.float32)
        for k in range(x.shape[1]):
            acc = acc + w[e, k, :] * x[t, k]
        out[t] = acc
    return out


def moe_grouped_vec(x, w, expert_of_token):
    x = _as(x, np.float32)
    w = _as(w, np.float32)
    out = np.zeros((x.shape[0], w.shape[2]), dtype=np.float32)
    for e in range(w.shape[0]):
        rows = np.nonzero(np.asarray(expert_of_token) == e)[0]
        if rows.size:
            out[rows] = x[rows] @ w[e]
    return out


# -- QSA (scaled dot-product attention) -------------------------------------
def qsa_naive(q, k, v, scale=None):
    """One query at a time, softmax in fp32, exactly as the definition reads."""
    q = _as(q, np.float32)
    k = _as(k, np.float32)
    v = _as(v, np.float32)
    t, d = q.shape
    scale = (1.0 / np.sqrt(d)) if scale is None else scale
    out = np.zeros((t, v.shape[1]), dtype=np.float32)
    for i in range(t):
        scores = np.array([float(np.dot(q[i], k[j])) * scale for j in range(t)],
                          dtype=np.float32)
        m = scores.max()
        e = np.exp(scores - m)
        p = e / e.sum()
        acc = np.zeros(v.shape[1], dtype=np.float32)
        for j in range(t):
            acc = acc + p[j] * v[j]
        out[i] = acc
    return out


def qsa_vec(q, k, v, scale=None):
    q = _as(q, np.float32)
    k = _as(k, np.float32)
    v = _as(v, np.float32)
    scale = (1.0 / np.sqrt(q.shape[1])) if scale is None else scale
    s = (q @ k.T) * scale
    s = s - s.max(axis=1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(axis=1, keepdims=True)
    return p @ v


# -- GDN (gated delta rule) -------------------------------------------------
def gdn_naive(q, k, v, beta, gate, state=None):
    """S_t = exp(g_t) * S_{t-1} + beta_t * (v_t - S_{t-1} k_t) k_t^T;  y_t = S_t q_t.

    Written as the recurrence, one timestep at a time. `state` lets a caller
    check decode-style continuation from a prefix.
    """
    q = _as(q, np.float32)
    k = _as(k, np.float32)
    v = _as(v, np.float32)
    beta = _as(beta, np.float32)
    gate = _as(gate, np.float32)
    dk, dv = k.shape[1], v.shape[1]
    s = np.zeros((dk, dv), dtype=np.float32) if state is None else _as(state, np.float32).copy()
    ys = np.zeros((q.shape[0], dv), dtype=np.float32)
    for t in range(q.shape[0]):
        s = np.exp(gate[t]) * s
        pred = s.T @ k[t]
        delta = v[t] - pred
        s = s + beta[t] * np.outer(k[t], delta)
        ys[t] = s.T @ q[t]
    return ys, s


def gdn_vec(q, k, v, beta, gate, state=None):
    """Same recurrence, expressed as a scan over the rank-1 updates."""
    q = _as(q, np.float32)
    k = _as(k, np.float32)
    v = _as(v, np.float32)
    beta = _as(beta, np.float32)
    gate = _as(gate, np.float32)
    dk, dv = k.shape[1], v.shape[1]
    s = np.zeros((dk, dv), dtype=np.float32) if state is None else _as(state, np.float32).copy()
    ys = np.zeros((q.shape[0], dv), dtype=np.float32)
    for t in range(q.shape[0]):
        s *= np.exp(gate[t])
        delta = v[t] - k[t] @ s
        s += beta[t] * np.outer(k[t], delta)
        ys[t] = q[t] @ s
    return ys, s


# -- PLE / n-gram embedding -------------------------------------------------
def ple_ngram(table, ids, kernel=4):
    """Embedding gather followed by a causal length-`kernel` box filter.

    The window looks backwards. A forward-looking window is not causal: position
    i would consume embeddings of tokens that have not been generated yet, and
    then a prefill could never be reproduced by decoding one token at a time.
    Positions before the start of the sequence repeat the first embedding.
    """
    table = _as(table, np.float32)
    ids = np.asarray(ids)
    emb = table[ids]
    t = emb.shape[0]
    out = np.zeros_like(emb)
    for i in range(t):
        acc = np.zeros(emb.shape[1], dtype=np.float32)
        for c in range(kernel):
            j = max(i - c, 0)
            acc = acc + emb[j]
        out[i] = acc
    return out


def ple_ngram_vec(table, ids, kernel=4, prev=None):
    """Vectorised causal box filter; `prev` is the retained tail of a decode."""
    table = _as(table, np.float32)
    emb = table[np.asarray(ids)]
    t = emb.shape[0]
    need = kernel - 1
    if need == 0:
        hist = emb[:0]
    elif prev is not None and len(prev):
        hist = _as(prev, np.float32)[-need:]
        if len(hist) < need:
            # Early in a decode there is less history than the window wants;
            # repeat the oldest row rather than silently shortening the window.
            hist = np.concatenate([np.repeat(hist[:1], need - len(hist), axis=0), hist])
    else:
        hist = np.repeat(emb[:1], need, axis=0)
    padded = np.concatenate([hist, emb], axis=0)
    # Window ending at position len(prev)+i is padded[i:i+kernel].
    windows = np.stack([padded[c:c + t] for c in range(kernel)], axis=0)
    return windows.sum(axis=0, dtype=np.float32)


# -- MTP (draft verification) ----------------------------------------------
def mtp_accept(draft, target):
    """Greedy speculative acceptance: longest matching prefix, plus one bonus.

    Returns (accepted_count, tokens_out). The bonus token comes from the target
    model at the first position the draft got wrong, which is why a rejected
    draft still emits one token.
    """
    draft = list(draft)
    target = list(target)
    n = 0
    for d, t in zip(draft, target):
        if d != t:
            break
        n += 1
    out = target[:n]
    if n < len(target):
        out = out + [target[n]]
    return n, out


# -- tensor parallelism -----------------------------------------------------
def tp_column_shard(w, parts):
    """Column-parallel: the output dimension is split, each rank holds a slice."""
    w = _as(w, np.float32)
    return np.array_split(w, parts, axis=0)


def tp_row_shard(w, parts):
    """Row-parallel: the reduction dimension is split; outputs are summed."""
    w = _as(w, np.float32)
    return np.array_split(w, parts, axis=1)


def tp_column_gather(shards):
    return np.concatenate(shards, axis=0)


def tp_row_reduce(shards, x):
    """Each rank multiplies its input slice, then the partial sums are added."""
    x = _as(x, np.float32)
    bounds = np.cumsum([0] + [s.shape[1] for s in shards])
    parts = [s @ x[bounds[i]:bounds[i + 1]] for i, s in enumerate(shards)]
    return np.sum(parts, axis=0, dtype=np.float32)


# -- Engram cpu_offload -----------------------------------------------------
def offload_roundtrip(array, path):
    """Save, drop, reload: what cpu_offload promises is bit equality, not closeness."""
    a = np.ascontiguousarray(array)
    np.save(path, a, allow_pickle=False)
    del a
    b = np.load(path, allow_pickle=False)
    return b


# -- precision helpers ------------------------------------------------------
def fp16_round(x):
    return _as(x, np.float16)


def bf16_round(x):
    """Round to bfloat16 by truncating the fp32 mantissa to 8 bits, with ties even."""
    x = _as(x, np.float32)
    u = x.view(np.uint32)
    rounded = u + 0x7FFF + ((u >> 16) & 1)
    return (rounded & 0xFFFF0000).view(np.float32)


def rel_err(got, want):
    """Elementwise relative error. Meaningless near zero - use max_rel there."""
    got = _as(got, np.float64)
    want = _as(want, np.float64)
    denom = np.maximum(np.abs(want), 1e-12)
    return float(np.max(np.abs(got - want) / denom))


def max_rel(got, want):
    """Largest absolute error normalised by the magnitude of the result.

    Elementwise division by a near-zero component reports enormous error for a
    perfectly good result - a softmax output has entries at 1e-9 next to entries
    at 1. Normalising by max|want| keeps the bound tied to the format's epsilon.
    """
    got = _as(got, np.float64)
    want = _as(want, np.float64)
    scale = max(float(np.max(np.abs(want))), 1e-12)
    return float(np.max(np.abs(got - want)) / scale)
