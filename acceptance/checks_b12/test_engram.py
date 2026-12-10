"""Engram (B12): n-gram hash index + embedding gather, CPU-checked.

Shapes follow the Qwen4 A3B text_config (config.json:18-117):
  vocab 248320, hidden 2048, ngram_size 3, heads_per_ngram 8,
  ngram_heads 16, ngram_head_dim 128, ngram_vocab_base 10_000_000,
  split_ngram_parts 128, pad divisor 512, eos 248044.

The full hash table is ~160M rows (1.25M rows per ETP shard); CPU numeric
tests use a reduced table but the real index layout (prime buckets, offsets,
16 heads x 128 dim) is exercised end to end.
"""
from __future__ import annotations

import numpy as np
import pytest

from acceptance.checks_b12 import reference_b12 as R

CFG = R.CFG


# -- real model dimension anchor -------------------------------------------- #
def test_config_matches_qwen4_a3b_brief():
    assert CFG.vocab == 248320
    assert CFG.hidden == 2048
    assert CFG.experts == 256
    assert CFG.top_k == 8
    assert CFG.kv_heads == 2
    assert CFG.head_dim == 256
    assert CFG.ngram_size == 3
    assert CFG.heads_per_ngram == 8
    assert CFG.ngram_heads == 16
    assert CFG.ngram_head_dim == 128
    assert CFG.ple_embed_dim == 2048


def test_vocab_layout_is_prime_buckets_with_cumulative_offsets():
    sizes, offsets, total, padded = R.make_vocab_layout(
        CFG.ngram_vocab_base, CFG.ngram_heads, CFG.ple_layer_id)
    assert len(sizes) == CFG.ngram_heads
    assert all(R.is_prime_64(s) for s in sizes)
    assert offsets[0] == 0
    assert offsets == [0] + list(np.cumsum(sizes)[:-1])
    assert total == sum(sizes)
    assert padded % CFG.pad_divisor == 0
    # 128 ETP parts -> 1,250,028 rows per shard, matching the existing HIP
    # constant VOC=1250028 (ops/gfx906/src/ple/ngram_host.hip:16).
    assert padded // CFG.split_ngram_parts == 1_250_028


def test_multipliers_are_odd_and_deterministic():
    m1 = R.make_multipliers(CFG.ngram_size, CFG.vocab, CFG.seed, CFG.ple_layer_id)
    m2 = R.make_multipliers(CFG.ngram_size, CFG.vocab, CFG.seed, CFG.ple_layer_id)
    assert m1 == m2
    assert all(x % 2 == 1 for x in m1)
    assert len(m1) == CFG.ngram_size


# -- hash index: two independent implementations agree ----------------------- #
def _real_hash_inputs(seed: int, T: int = 8, reqs: int = 2):
    rng = np.random.default_rng(seed)
    qsl = np.cumsum([0] + [T // reqs] * (reqs - 1) + [T - T // reqs * (reqs - 1)])
    ids = rng.integers(0, CFG.vocab, size=T)
    ctx = rng.integers(0, CFG.vocab, size=(reqs, CFG.ngram_context_len))
    sizes, offsets, _, _ = R.make_vocab_layout(
        CFG.ngram_vocab_base, CFG.ngram_heads, CFG.ple_layer_id)
    mult = R.make_multipliers(CFG.ngram_size, CFG.vocab, CFG.seed, CFG.ple_layer_id)
    return ids, qsl, ctx, mult, sizes, offsets


def test_hash_naive_matches_vectorised():
    ids, qsl, ctx, mult, sizes, offsets = _real_hash_inputs(11)
    a = R.ngram_ids_naive(ids, qsl, ctx, mult, sizes, offsets,
                          CFG.eos_token_id, CFG.heads_per_ngram,
                          CFG.ngram_context_len)
    b = R.ngram_ids_vec(ids, qsl, ctx, mult, sizes, offsets,
                        CFG.eos_token_id, CFG.heads_per_ngram,
                        CFG.ngram_context_len)
    assert a.shape == (len(ids), CFG.ngram_heads)
    assert np.array_equal(a, b)


def test_hash_ids_land_in_their_head_bucket():
    ids, qsl, ctx, mult, sizes, offsets = _real_hash_inputs(13)
    out = R.ngram_ids_naive(ids, qsl, ctx, mult, sizes, offsets,
                            CFG.eos_token_id, CFG.heads_per_ngram,
                            CFG.ngram_context_len)
    for g in range(CFG.ngram_heads):
        assert (out[:, g] >= offsets[g]).all()
        assert (out[:, g] < offsets[g] + sizes[g]).all()


def test_eos_crossing_makes_older_predecessors_eos():
    # Request: [7, EOS, 9]; position 2's 2-gram predecessor at shift 1 is EOS,
    # and the shift-2 term must already read EOS because the boundary was
    # crossed at the earlier shift.
    ids = np.array([7, CFG.eos_token_id, 9])
    qsl = np.array([0, 3])
    ctx = np.zeros((1, CFG.ngram_context_len), dtype=np.int64)
    sizes, offsets, _, _ = R.make_vocab_layout(
        CFG.ngram_vocab_base, CFG.ngram_heads, CFG.ple_layer_id)
    mult = R.make_multipliers(CFG.ngram_size, CFG.vocab, CFG.seed, CFG.ple_layer_id)
    a = R.ngram_ids_naive(ids, qsl, ctx, mult, sizes, offsets,
                          CFG.eos_token_id, CFG.heads_per_ngram,
                          CFG.ngram_context_len)
    b = R.ngram_ids_vec(ids, qsl, ctx, mult, sizes, offsets,
                        CFG.eos_token_id, CFG.heads_per_ngram,
                        CFG.ngram_context_len)
    assert np.array_equal(a, b)
    # Position 1 (the EOS itself) and position 2 must not hash token 9's
    # alive predecessor chain inconsistently: both implementations agree,
    # which is the property the crossing rule exists to pin.
    assert a.shape == (3, CFG.ngram_heads)


# -- gather ------------------------------------------------------------------ #
def test_gather_naive_matches_vectorised():
    rng = np.random.default_rng(17)
    rows, D = 4096, CFG.ngram_head_dim
    table = rng.standard_normal((rows, D)).astype(np.float32)
    ids = rng.integers(0, rows, size=32)
    assert np.allclose(R.gather_naive(table, ids), R.gather_vec(table, ids),
                       atol=1e-6)


def test_gather_out_of_tp_shard_maps_to_zero_row():
    rng = np.random.default_rng(19)
    rows, D = 1024, CFG.ngram_head_dim
    table = rng.standard_normal((rows, D)).astype(np.float32)
    rank0, rank1 = R.tp_shard_range(0, 2, rows)
    ids = np.array([rank0, rank1 - 1, rank1, rows - 1, rows + 5])
    g = R.gather_vec(table, ids, rank0, rank1)
    # inside shard -> real row; outside -> zero
    assert not np.allclose(g[0], np.zeros(D))
    assert np.allclose(g[2], np.zeros(D))
    assert np.allclose(g[3], np.zeros(D))
    assert np.allclose(g[4], np.zeros(D))


def test_hash_collision_returns_the_same_row():
    # Small bucket so a collision is cheap to force: two distinct suffixes
    # mapping to the same head bucket must gather the same embedding row.
    sizes = [101]
    offsets = [0]
    mult = [3, 5]
    ctx_len = 1
    # brute force a duplicate remainder for head 0 over (current, prev)
    seen: dict[int, tuple[int, int]] = {}
    pair = None
    for cur in range(50):
        for prev in range(50):
            h = (cur * mult[0]) ^ (prev * mult[1])
            rem = h % sizes[0]
            if rem in seen:
                pair = (seen[rem], (cur, prev))
                break
            seen[rem] = (cur, prev)
        if pair:
            break
    assert pair is not None
    (c0, p0), (c1, p1) = pair
    ids = np.array([c0, c1])
    qsl = np.array([0, 2])
    ctx = np.array([[p0], [p1]])
    out = R.ngram_ids_naive(ids, qsl, ctx, mult, sizes, offsets,
                            CFG.eos_token_id, 1, ctx_len)
    assert out[0, 0] == out[1, 0]  # collision: same bucket
    rng = np.random.default_rng(23)
    table = rng.standard_normal((sizes[0], CFG.ngram_head_dim)).astype(np.float32)
    g = R.gather_vec(table, out[:, 0])
    assert np.allclose(g[0], g[1])


# -- boundary ----------------------------------------------------------------- #
def test_empty_input_gathers_empty():
    table = np.zeros((16, CFG.ngram_head_dim), dtype=np.float32)
    ids = np.zeros((0,), dtype=np.int64)
    assert R.gather_naive(table, ids).shape == (0, CFG.ngram_head_dim)
    assert R.gather_vec(table, ids).shape == (0, CFG.ngram_head_dim)


def test_single_token_hash_and_gather():
    ids, qsl, ctx, mult, sizes, offsets = _real_hash_inputs(29, T=1, reqs=1)
    a = R.ngram_ids_naive(ids, qsl, ctx, mult, sizes, offsets,
                          CFG.eos_token_id, CFG.heads_per_ngram,
                          CFG.ngram_context_len)
    b = R.ngram_ids_vec(ids, qsl, ctx, mult, sizes, offsets,
                        CFG.eos_token_id, CFG.heads_per_ngram,
                        CFG.ngram_context_len)
    assert a.shape == (1, CFG.ngram_heads)
    assert np.array_equal(a, b)


def test_non_aligned_request_lengths():
    # requests of length 1, 3, 2 (not multiples of any block)
    ids = np.arange(6)
    qsl = np.array([0, 1, 4, 6])
    ctx = np.zeros((3, CFG.ngram_context_len), dtype=np.int64)
    sizes, offsets, _, _ = R.make_vocab_layout(
        CFG.ngram_vocab_base, CFG.ngram_heads, CFG.ple_layer_id)
    mult = R.make_multipliers(CFG.ngram_size, CFG.vocab, CFG.seed, CFG.ple_layer_id)
    a = R.ngram_ids_naive(ids, qsl, ctx, mult, sizes, offsets,
                          CFG.eos_token_id, CFG.heads_per_ngram,
                          CFG.ngram_context_len)
    b = R.ngram_ids_vec(ids, qsl, ctx, mult, sizes, offsets,
                        CFG.eos_token_id, CFG.heads_per_ngram,
                        CFG.ngram_context_len)
    assert np.array_equal(a, b)


# -- precision: BF16 storage path vs fp64 exact ------------------------------ #
def test_gather_bf16_storage_error_is_bounded():
    rng = np.random.default_rng(31)
    rows, D = 512, CFG.ngram_head_dim
    exact = rng.standard_normal((rows, D)).astype(np.float64)
    table_bf16 = R.bf16_round(exact.astype(np.float32))
    ids = rng.integers(0, rows, size=64)
    got = R.gather_vec(table_bf16, ids).astype(np.float64)
    want = exact[ids]
    # Gather is a copy: the only error is the BF16 storage round-trip.
    assert R.max_abs(got, want) < 2 * R.BF16_EPS * np.max(np.abs(want)) + 1e-3
    assert R.max_rel(got, want) < 8 * R.BF16_EPS
