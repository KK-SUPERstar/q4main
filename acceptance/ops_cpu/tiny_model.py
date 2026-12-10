"""A tiny Qwen4-shaped model, built only from the CPU references.

There are no weights to load and no device to run on, so this is not a
performance artefact and does not pretend to be one. It exists to check the
things that are wrong at the level of composition rather than arithmetic:

* does one incremental decode step agree with a full forward over the same
  prefix? That is the entire claim a KV cache and a GDN state make.
* is the model invariant to the tensor-parallel sharding of its MLP?
* does each layer equal the manual application of the documented operators, so
  a layer printed from the model can be reproduced by hand?

Every matrix is random but seeded, so a mismatch is a real mismatch and not
noise. Failures here mean the execution path is wrong, not that the numbers are
small.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import reference as R


@dataclass
class TinyConfig:
    vocab: int = 24
    hidden: int = 32
    layers: int = 2
    experts: int = 3
    heads: int = 2
    head_dim: int = 8
    value_dim: int = 8
    ple_dim: int = 16
    ngram: int = 4
    tp_parts: int = 1
    seed: int = 5


def tp_row_matmul(w, x, parts):
    """Row-parallel: the reduction dimension is split, partial products summed.

    This is the real sharded computation, not a concatenation that trivially
    returns the input. Equality with the unsharded product is therefore a check
    of the sharding arithmetic.
    """
    if parts == 1:
        return x @ w
    xs = np.array_split(x, parts, axis=-1)
    ws = np.array_split(w, parts, axis=0)
    # x is [tokens, in] and w is [in, out]; the shard multiplies its own column
    # block of x by its own row block of w, and the partial sums are added.
    return np.sum([xi @ wi for wi, xi in zip(ws, xs)], axis=0)


def tp_column_matmul(w, x, parts):
    """Column-parallel: the output dimension is split and the slices concatenated."""
    if parts == 1:
        return x @ w
    ws = np.array_split(w, parts, axis=-1)
    return np.concatenate([x @ s for s in ws], axis=-1)


def _append(cache, new):
    """Append to a cache that may be absent, a list of steps, or one block."""
    if cache is None:
        return new
    if isinstance(cache, (list, tuple)):
        return np.concatenate(list(cache) + [new], axis=0) if len(cache) else new
    return np.concatenate([cache, new], axis=0)


def rms_norm(x, eps=1e-6):
    x = np.asarray(x, dtype=np.float32)
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)


@dataclass
class LayerWeights:
    wq: np.ndarray
    wk: np.ndarray
    wv: np.ndarray
    wo: np.ndarray
    wg: np.ndarray          # GDN gate projection (hidden -> heads)
    wb: np.ndarray          # GDN beta projection
    rut: np.ndarray         # router
    mlp_in: np.ndarray      # expert-major [experts, hidden, inter]
    mlp_out: np.ndarray     # [experts, inter, hidden]
    beta_scale: float = 0.5

@dataclass
class Cache:
    k: list = field(default_factory=list)
    v: list = field(default_factory=list)
    gdn: list = field(default_factory=list)
    ple: object = None      # tail of the n-gram window, carried between steps

    def ready(self, layers):
        return len(self.k) == layers


class TinyQwen4:
    def __init__(self, cfg: TinyConfig | None = None):
        self.cfg = cfg or TinyConfig()
        rng = np.random.default_rng(self.cfg.seed)
        c = self.cfg
        scale = 0.5 / np.sqrt(c.hidden)

        self.emb = (rng.standard_normal((c.vocab, c.hidden)) * scale).astype(np.float32)
        self.ple = (rng.standard_normal((c.vocab, c.ple_dim)) * scale).astype(np.float32)
        self.ple_proj = (rng.standard_normal((c.ple_dim, c.hidden)) * scale).astype(np.float32)
        self.head = (rng.standard_normal((c.hidden, c.vocab)) * scale).astype(np.float32)

        def mat(a, b):
            return (rng.standard_normal((a, b)) * scale).astype(np.float32)

        self.layers = []
        for _ in range(c.layers):
            inner = 2 * c.hidden
            self.layers.append(LayerWeights(
                wq=mat(c.hidden, c.heads * c.head_dim),
                wk=mat(c.hidden, c.heads * c.head_dim),
                wv=mat(c.hidden, c.heads * c.value_dim),
                wo=mat(c.heads * c.value_dim, c.hidden),
                wg=mat(c.hidden, c.heads),
                wb=mat(c.hidden, c.heads),
                rut=mat(c.hidden, c.experts),
                mlp_in=np.stack([mat(c.hidden, inner) for _ in range(c.experts)]),
                mlp_out=np.stack([mat(inner, c.hidden) for _ in range(c.experts)]),
            ))

    # -- pieces -----------------------------------------------------------
    def _ple_context(self, ids, prev=None):
        c = self.cfg
        return R.ple_ngram_vec(self.ple, ids, kernel=c.ngram, prev=prev) @ self.ple_proj

    def _ple_tail(self, ids, prev=None):
        c = self.cfg
        rows = self.ple[np.asarray(ids)]
        if prev is not None and len(prev):
            rows = np.concatenate([np.asarray(prev), rows], axis=0)
        return rows[-(c.ngram - 1):] if c.ngram > 1 else rows[:0]

    def _attn(self, x, w, k_cache, v_cache):
        c = self.cfg
        t = x.shape[0]
        q = x @ w.wq
        k = x @ w.wk
        v = x @ w.wv
        q = q.reshape(t, c.heads, c.head_dim)
        k = k.reshape(t, c.heads, c.head_dim)
        v = v.reshape(t, c.heads, c.value_dim)

        k_all = _append(k_cache, k)
        v_all = _append(v_cache, v)

        out = np.zeros((t, c.heads, c.value_dim), dtype=np.float32)
        for h in range(c.heads):
            # Causal: query i sees keys up to its own absolute position.
            past = k_all.shape[0] - t
            for i in range(t):
                hi = past + i + 1
                out[i, h] = R.qsa_vec(q[i:i + 1, h], k_all[:hi, h], v_all[:hi, h])[0]
        return out.reshape(t, c.heads * c.value_dim) @ w.wo, k, v

    def _gdn(self, x, w, state):
        c = self.cfg
        t = x.shape[0]
        q = (x @ w.wq)[:, :c.heads * c.head_dim].reshape(t, c.heads, c.head_dim)
        k = (x @ w.wk)[:, :c.heads * c.head_dim].reshape(t, c.heads, c.head_dim)
        v = (x @ w.wv)[:, :c.heads * c.value_dim].reshape(t, c.heads, c.value_dim)
        beta = 1.0 / (1.0 + np.exp(-(x @ w.wb))) * w.beta_scale * 2.0
        gate = -np.abs(x @ w.wg)

        ys = np.zeros((t, c.heads, c.value_dim), dtype=np.float32)
        # One slot per head, overwritten in place. Appending to a copy of the
        # incoming state doubled the list, and the next step then read the stale
        # half - which looked exactly like a drifting recurrence.
        states = [None] * c.heads
        for h in range(c.heads):
            prev = None if state is None else state[h]
            y, s = R.gdn_naive(q[:, h], k[:, h], v[:, h], beta[:, h], gate[:, h],
                               state=prev)
            ys[:, h] = y
            states[h] = s
        return ys.reshape(t, c.heads * c.value_dim) @ w.wo, states

    def _moe(self, x, w, parts=1):
        route = np.argmax(x @ w.rut, axis=1)
        inter = np.zeros((x.shape[0], w.mlp_in.shape[2]), dtype=np.float32)
        for e in range(w.mlp_in.shape[0]):
            rows = np.nonzero(route == e)[0]
            if rows.size:
                inter[rows] = tp_row_matmul(w.mlp_in[e], x[rows], parts)
        inter = np.maximum(inter, 0.0) ** 2  # squared relu, as in Qwen MoE
        out = np.zeros((x.shape[0], w.mlp_out.shape[2]), dtype=np.float32)
        for e in range(w.mlp_out.shape[0]):
            rows = np.nonzero(route == e)[0]
            if rows.size:
                out[rows] = tp_column_matmul(w.mlp_out[e], inter[rows], parts)
        return out

    # -- whole model ------------------------------------------------------
    def forward(self, ids, cache: Cache | None = None, tp_parts: int = 1):
        c = self.cfg
        ids = np.asarray(ids)
        # The n-gram window is causal and spans previous tokens, so its tail has
        # to travel with the cache exactly like k/v and the GDN state do.
        prev = None if cache is None else cache.ple
        x = self.emb[ids] + self._ple_context(ids, prev=prev)
        if cache is not None:
            cache.ple = self._ple_tail(ids, prev=prev)
        new_k, new_v, new_s = [], [], []
        for li, w in enumerate(self.layers):
            wl = w
            prev_k = cache.k[li] if cache is not None and cache.k else None
            prev_v = cache.v[li] if cache is not None and cache.v else None
            h, k, v = self._attn(rms_norm(x), wl, prev_k, prev_v)
            x = x + h
            g, s = self._gdn(rms_norm(x), wl,
                             cache.gdn[li] if cache and cache.gdn else None)
            x = x + g
            x = x + self._moe(rms_norm(x), wl, tp_parts)
            # The cache holds the whole prefix, not just this call's block.
            new_k.append(_append(prev_k, k))
            new_v.append(_append(prev_v, v))
            new_s.append(s)
        logits = rms_norm(x) @ self.head

        if cache is not None:
            # Replacing the cache on a fresh object keeps the caller honest about
            # which call produced the state.
            cache.k, cache.v, cache.gdn = new_k, new_v, new_s
        return logits

    def decode_steps(self, ids):
        """Feed the sequence one token at a time, as serving would."""
        cache = Cache()
        logits = []
        for i in range(len(ids)):
            out = self.forward(np.asarray([ids[i]]), cache=cache)
            logits.append(out[-1])
        return np.stack(logits)
