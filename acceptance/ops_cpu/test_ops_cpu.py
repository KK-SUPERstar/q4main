"""The operator maths, checked on a CPU node with no device in sight.

Two things are being tested, and they are different:

* the two independent implementations of each operator agree, which catches a
  transcription error in either one;
* the low-precision path (fp16 or bf16 storage with fp32 accumulation, which is
  what the kernels do) stays inside the error the storage format allows when
  compared against an fp64 answer.

A test that compared fp16 against fp16 would pass on a kernel that computes the
wrong thing consistently, so every tolerance below is anchored to fp64.
"""
from __future__ import annotations

import numpy as np
import pytest

from . import reference as R


def test_gemv_naive_matches_vectorised():
    rng = np.random.default_rng(7)
    w = rng.standard_normal((64, 128)).astype(np.float32)
    x = rng.standard_normal(128).astype(np.float32)
    assert np.allclose(R.gemv_naive(w, x), R.gemv_vec(w, x), atol=1e-4)


def test_gemv_fp16_path_stays_inside_fp16_error():
    rng = np.random.default_rng(11)
    w = rng.standard_normal((128, 4096)).astype(np.float32)
    x = rng.standard_normal(4096).astype(np.float32)
    exact = R.gemv_vec(w.astype(np.float64), x.astype(np.float64))
    got = R.gemv_kernel_semantics(w, x).astype(np.float64)

    # Input rounding dominates: eps * sqrt(K) on a sum of unit-variance terms.
    bound = R.FP16_EPS * np.sqrt(w.shape[1]) * 4
    err = R.max_rel(got, exact)
    assert err < bound, (err, bound)


def test_moe_grouped_matches_naive_and_plain_gemm():
    rng = np.random.default_rng(3)
    tokens, dim, inter, experts = 32, 16, 8, 3
    x = rng.standard_normal((tokens, dim)).astype(np.float32)
    w = rng.standard_normal((experts, dim, inter)).astype(np.float32)
    route = rng.integers(0, experts, size=tokens)

    a = R.moe_grouped_naive(x, w, route)
    b = R.moe_grouped_vec(x, w, route)
    assert np.allclose(a, b, atol=1e-4)

    for e in range(experts):
        rows = np.nonzero(route == e)[0]
        if rows.size:
            assert np.allclose(a[rows], x[rows] @ w[e], atol=1e-4)


def test_moe_with_one_expert_is_a_plain_matmul():
    rng = np.random.default_rng(5)
    x = rng.standard_normal((8, 4)).astype(np.float32)
    w = rng.standard_normal((1, 4, 6)).astype(np.float32)
    assert np.allclose(R.moe_grouped_vec(x, w, np.zeros(8, int)), x @ w[0],
                       atol=1e-5)


def test_attention_matches_and_rows_are_a_distribution():
    rng = np.random.default_rng(13)
    q = rng.standard_normal((24, 32)).astype(np.float32)
    k = rng.standard_normal((24, 32)).astype(np.float32)
    v = rng.standard_normal((24, 16)).astype(np.float32)

    a = R.qsa_naive(q, k, v)
    b = R.qsa_vec(q, k, v)
    assert np.allclose(a, b, atol=1e-5)

    # A single query must reproduce the weighted average of v it defines.
    p = np.exp((q[0] @ k.T) / np.sqrt(32.0))
    p /= p.sum()
    assert np.allclose(a[0], p @ v, atol=1e-5)


def test_attention_bf16_storage_error_is_bounded():
    rng = np.random.default_rng(17)
    q = rng.standard_normal((32, 64)).astype(np.float32)
    k = rng.standard_normal((32, 64)).astype(np.float32)
    v = rng.standard_normal((32, 32)).astype(np.float32)
    exact = R.qsa_vec(q.astype(np.float64), k.astype(np.float64), v.astype(np.float64))

    got = R.qsa_vec(R.bf16_round(q), R.bf16_round(k), R.bf16_round(v))
    err = R.max_rel(got, exact)
    assert err < 8 * R.BF16_EPS, err


def test_gdn_recurrence_agrees_with_its_vectorised_form():
    rng = np.random.default_rng(23)
    t, dk, dv = 12, 8, 6
    q = rng.standard_normal((t, dk)).astype(np.float32)
    k = rng.standard_normal((t, dk)).astype(np.float32)
    v = rng.standard_normal((t, dv)).astype(np.float32)
    beta = rng.uniform(0.1, 0.9, size=t).astype(np.float32)
    gate = -rng.uniform(0.0, 0.5, size=t).astype(np.float32)

    y1, s1 = R.gdn_naive(q, k, v, beta, gate)
    y2, s2 = R.gdn_vec(q, k, v, beta, gate)
    assert np.allclose(y1, y2, atol=1e-4)
    assert np.allclose(s1, s2, atol=1e-4)


def test_gdn_state_continuation_equals_a_single_run():
    """Decode-style continuation must not drift from one pass over the sequence."""
    rng = np.random.default_rng(29)
    t, dk, dv, split = 10, 6, 5, 4
    q = rng.standard_normal((t, dk)).astype(np.float32)
    k = rng.standard_normal((t, dk)).astype(np.float32)
    v = rng.standard_normal((t, dv)).astype(np.float32)
    beta = rng.uniform(0.2, 0.8, size=t).astype(np.float32)
    gate = -rng.uniform(0.0, 0.3, size=t).astype(np.float32)

    full, _ = R.gdn_naive(q, k, v, beta, gate)
    head, state = R.gdn_naive(q[:split], k[:split], v[:split], beta[:split], gate[:split])
    tail, _ = R.gdn_naive(q[split:], k[split:], v[split:], beta[split:], gate[split:],
                          state=state)
    assert np.allclose(np.concatenate([head, tail]), full, atol=1e-5)


def test_gdn_gate_zero_beta_one_is_the_plain_delta_rule():
    rng = np.random.default_rng(31)
    t, dk, dv = 5, 4, 3
    q = rng.standard_normal((t, dk)).astype(np.float32)
    k = rng.standard_normal((t, dk)).astype(np.float32)
    v = rng.standard_normal((t, dv)).astype(np.float32)
    beta = np.ones(t, dtype=np.float32)
    gate = np.zeros(t, dtype=np.float32)

    # The delta rule's defining property: with no decay, full replacement and a
    # unit-norm key, the state after step t maps that key exactly onto v_t.
    k = k / np.linalg.norm(k, axis=1, keepdims=True)
    state = None
    for i in range(t):
        _, state = R.gdn_naive(q[i:i + 1], k[i:i + 1], v[i:i + 1],
                               beta[i:i + 1], gate[i:i + 1], state=state)
        assert np.allclose(state.T @ k[i], v[i], atol=1e-4), (i, state.T @ k[i], v[i])


def test_ple_box_filter_matches_the_definition():
    rng = np.random.default_rng(37)
    table = rng.standard_normal((16, 5)).astype(np.float32)
    ids = np.array([3, 3, 1, 9, 0, 3])
    a = R.ple_ngram(table, ids, kernel=4)
    b = R.ple_ngram_vec(table, ids, kernel=4)
    assert np.allclose(a, b, atol=1e-5)

    # kernel=1 degenerates to the gather itself.
    assert np.allclose(R.ple_ngram_vec(table, ids, kernel=1), table[ids])


def test_ple_window_pads_at_the_start_only():
    """The window is causal, so the first rows repeat the first embedding."""
    table = np.arange(12, dtype=np.float32).reshape(4, 3)
    out = R.ple_ngram_vec(table, np.array([0, 1, 2, 3]), kernel=4)
    assert np.allclose(out[3], table[[3, 2, 1, 0]].sum(axis=0))
    assert np.allclose(out[0], table[0] * 4)


def test_ple_streaming_matches_a_single_pass():
    """Prefill and token-at-a-time decode must agree, or the cache is a lie."""
    rng = np.random.default_rng(39)
    table = rng.standard_normal((12, 4)).astype(np.float32)
    ids = np.array([2, 5, 1, 1, 7, 3])
    full = R.ple_ngram_vec(table, ids, kernel=4)

    prev = None
    pieces = []
    for i in range(len(ids)):
        out = R.ple_ngram_vec(table, ids[i:i + 1], kernel=4,
                              prev=None if prev is None else prev)
        pieces.append(out)
        prev = table[ids[:i + 1]][-(3):]
    assert np.allclose(np.concatenate(pieces), full, atol=1e-6)


def test_mtp_accept_three_cases():
    assert R.mtp_accept([1, 2, 3], [1, 2, 3, 4]) == (3, [1, 2, 3, 4])
    assert R.mtp_accept([9, 2, 3], [1, 2, 3, 4]) == (0, [1])
    n, out = R.mtp_accept([1, 2, 9, 4], [1, 2, 3, 4])
    assert n == 2 and out == [1, 2, 3]


def test_tensor_parallel_sharding_reconstructs_the_full_matmul():
    rng = np.random.default_rng(41)
    w = rng.standard_normal((32, 48)).astype(np.float32)
    x = rng.standard_normal(48).astype(np.float32)
    want = w @ x

    col = R.tp_column_gather(R.tp_column_shard(w, 2))
    assert np.allclose(col, w)

    row_shards = R.tp_row_shard(w, 2)
    got = R.tp_row_reduce(row_shards, x)
    assert np.allclose(got, want, atol=1e-5)


def test_uneven_row_shards_still_reconstruct():
    """The split does not have to be even, but the reduction must not care."""
    rng = np.random.default_rng(47)
    w = rng.standard_normal((8, 5)).astype(np.float32)
    x = rng.standard_normal(5).astype(np.float32)
    shards = R.tp_row_shard(w, 2)
    assert [s.shape[1] for s in shards] == [3, 2]
    assert np.allclose(R.tp_row_reduce(shards, x), w @ x, atol=1e-5)


def test_offload_roundtrip_is_bit_exact(tmp_path):
    rng = np.random.default_rng(43)
    a = rng.standard_normal((128, 64)).astype(np.float16)
    b = R.offload_roundtrip(a, tmp_path / "e.npy")
    assert a.dtype == b.dtype and a.shape == b.shape
    assert np.array_equal(a.view(np.uint16), b.view(np.uint16))


def test_bf16_round_keeps_the_exponent_and_trims_the_mantissa():
    x = np.array([1.0, 1.0009765625, 3.1415927, -2.7182817], dtype=np.float32)
    y = R.bf16_round(x)
    assert np.all(np.signbit(x) == np.signbit(y))
    assert R.rel_err(y, x) < 2 * R.BF16_EPS
    # Round-tripping is idempotent.
    assert np.array_equal(R.bf16_round(y), y)


def test_fp16_round_is_the_identity_on_representable_values():
    x = np.array([0.5, 1.0, -2.0, 0.125], dtype=np.float32)
    assert np.array_equal(R.fp16_round(x).astype(np.float32), x)
