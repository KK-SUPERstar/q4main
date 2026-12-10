"""Tiny Qwen4: composition, caching and sharding, on a CPU with no weights.

These are the failures that unit tests on a single operator cannot see: a cache
that is off by one, a state that is not threaded through the second layer, a
sharded matmul whose partial sums are dropped. All of them produce plausible
numbers and wrong tokens.
"""
from __future__ import annotations

import numpy as np

from .tiny_model import Cache, TinyConfig, TinyQwen4, rms_norm


def small(**kw):
    base = dict(vocab=12, hidden=16, layers=2, experts=2, heads=2,
                head_dim=4, value_dim=4, ple_dim=8, ngram=4)
    base.update(kw)
    return TinyConfig(**base)


def test_incremental_decode_matches_one_full_forward():
    """The whole point of a KV cache: one token at a time is the same function."""
    m = TinyQwen4(small())
    ids = np.array([1, 4, 2, 7, 3])
    full = m.forward(ids)
    step = m.decode_steps(ids)
    assert full.shape == step.shape
    assert np.allclose(full, step, atol=2e-5), np.abs(full - step).max()


def test_cache_grows_by_exactly_one_per_step():
    m = TinyQwen4(small())
    cache = Cache()
    for i, tok in enumerate([5, 6, 7]):
        m.forward(np.array([tok]), cache=cache)
        assert len(cache.k) == m.cfg.layers
        for k in cache.k:
            assert k.shape[0] == i + 1
        assert all(s.shape[0] == m.cfg.head_dim for s in cache.gdn[0])


def test_a_prefix_then_the_rest_equals_the_whole_sequence():
    m = TinyQwen4(small())
    ids = np.array([3, 9, 1, 1, 8, 2])
    m.forward(ids)
    cache = Cache()
    m.forward(ids[:2], cache=cache)
    tail = m.forward(ids[2:], cache=cache)
    assert np.allclose(tail, m.forward(ids)[2:], atol=2e-5)


def test_tensor_parallel_sharding_does_not_change_the_logits():
    m = TinyQwen4(small())
    ids = np.array([1, 2, 3, 4])
    one = m.forward(ids, tp_parts=1)
    two = m.forward(ids, tp_parts=2)
    assert np.allclose(one, two, atol=2e-5), np.abs(one - two).max()


def test_each_layer_is_the_documented_composition():
    """One token, one layer: attention, then GDN, then MoE, each added to x."""
    cfg = small(layers=1)
    m = TinyQwen4(cfg)
    tok = np.array([2])
    x0 = m.emb[tok] + m._ple_context(tok)
    w = m.layers[0]

    h, k, v = m._attn(rms_norm(x0), w, [], [])
    x1 = x0 + h
    g, s = m._gdn(rms_norm(x1), w, None)
    x2 = x1 + g
    x3 = x2 + m._moe(rms_norm(x2), w)
    logits = rms_norm(x3) @ m.head

    assert np.allclose(logits, m.forward(tok), atol=1e-6)
    assert k.shape == (1, cfg.heads, cfg.head_dim)
    assert len(s) == cfg.heads


def test_forward_is_deterministic_and_seed_sensitive():
    ids = np.array([1, 2, 3])
    a = TinyQwen4(small()).forward(ids)
    b = TinyQwen4(small()).forward(ids)
    c = TinyQwen4(small(seed=99)).forward(ids)
    assert np.array_equal(a, b)
    assert not np.allclose(a, c)


def test_a_lone_token_cannot_equal_a_tail_that_had_history():
    """Documents the limit instead of asserting something false.

    The n-gram window spans previous tokens, so a bare token has no history and
    must differ from the same token at the end of a prefix. Only the cached path
    can reproduce the tail, which is why the cache carries `ple`.
    """
    m = TinyQwen4(small())
    ids = np.array([4, 4, 6])
    full = m.forward(ids)
    bare = m.forward(ids[-1:])
    assert not np.allclose(full[-1], bare[-1], atol=1e-6)

    cache = Cache()
    m.forward(ids[:-1], cache=cache)
    cached = m.forward(ids[-1:], cache=cache)
    assert np.allclose(full[-1], cached[-1], atol=2e-5)


def test_rms_norm_has_unit_power():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((4, 8)).astype(np.float32)
    y = rms_norm(x)
    assert np.allclose((y * y).mean(axis=-1), 1.0, atol=1e-5)
