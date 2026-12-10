"""PLE: gated grouped-norm output + dilated depthwise short convolution.

Semantics transcribed from the official kernels:
  * gate   ple_ops.py:213-235  grouped RMSNorm (1+w), d/=sqrt(H),
           g = sigmoid(sign(d)*sqrt(max(|d|,1e-6))), gated = g*value;
           normed = grouped RMSNorm(gated) for the convolution.
  * conv   ple_ops.py:411-441  tap h = j + dilation*k, history vs current
           input; acc = sum_k w[c,k]*tap; SiLU; residual eager boundary.
  * state  ple_ops.py:475-488  decode shifts the window and appends input.

The kv_proj/value_proj GEMMs are generic linears (BoltOPs territory) and are
not re-implemented here. Real PLE shapes (config.json:18-117):
  channels = hc_count*hidden = 4*2048 = 8192, conv kernel 4,
  dilation = ngram_size = 3, state_len = (4-1)*3 = 9.
"""
from __future__ import annotations

import numpy as np
import pytest

from acceptance.checks_b12 import reference_b12 as R

CFG = R.CFG
EPS = 1e-6


def _gate_inputs(rng, T, C, head):
    key = rng.standard_normal((T, C))
    value = rng.standard_normal((T, head))
    hidden = rng.standard_normal((T, C))
    nk = rng.standard_normal(C) * 0.01
    nq = rng.standard_normal(C) * 0.01
    ncw = rng.standard_normal(C) * 0.01
    return key, value, hidden, nk, nq, ncw


# -- gate --------------------------------------------------------------------- #
def test_gate_naive_matches_vectorised():
    rng = np.random.default_rng(51)
    T, C, head = 4, 16, 4
    key, value, hidden, nk, nq, ncw = _gate_inputs(rng, T, C, head)
    g1, n1 = R.ple_gate_naive(key, value, hidden, nk, nq, ncw, EPS, head)
    g2, n2 = R.ple_gate_vec(key, value, hidden, nk, nq, ncw, EPS, head)
    assert np.allclose(g1, g2, atol=1e-9)
    assert np.allclose(n1, n2, atol=1e-9)


def test_gate_real_channel_count():
    # Real PLE width: 8192 channels, HC=4 groups, head=2048; one decode token.
    rng = np.random.default_rng(53)
    T, C, head = 1, CFG.ple_channels, CFG.hidden
    assert C // head == CFG.hc_count
    key, value, hidden, nk, nq, ncw = _gate_inputs(rng, T, C, head)
    g1, n1 = R.ple_gate_naive(key, value, hidden, nk, nq, ncw, EPS, head)
    g2, n2 = R.ple_gate_vec(key, value, hidden, nk, nq, ncw, EPS, head)
    assert g1.shape == (T, C) and n1.shape == (T, C)
    assert np.allclose(g1, g2, atol=1e-8)
    assert np.allclose(n1, n2, atol=1e-8)


def test_gate_zero_dot_gives_half_sigmoid():
    # If key and hidden norm to orthogonal/zero, d=0 -> sign 0, sqrt(1e-6),
    # g = sigmoid(sqrt(1e-6)) ~ 0.5004; gate stays a finite scalar.
    rng = np.random.default_rng(57)
    T, C, head = 1, 8, 4
    key = np.zeros((T, C))
    hidden = np.zeros((T, C))
    value = np.ones((T, head))
    nk = np.zeros(C)
    nq = np.zeros(C)
    ncw = np.zeros(C)
    g, _ = R.ple_gate_vec(key, value, hidden, nk, nq, ncw, EPS, head)
    assert np.isfinite(g).all()
    assert np.allclose(g, 0.5004 * np.ones((T, C)), atol=2e-3)


# -- convolution -------------------------------------------------------------- #
def _conv_inputs(rng, T, C, K, D):
    x = rng.standard_normal((T, C))
    residual = rng.standard_normal((T, C))
    w = rng.standard_normal((C, K))
    return x, residual, w


def test_conv_naive_matches_vectorised():
    rng = np.random.default_rng(61)
    T, C, K, D = 8, 8, CFG.ple_conv_kernel, CFG.conv_dilation
    x, res, w = _conv_inputs(rng, T, C, K, D)
    o1, s1 = R.ple_conv_prefill_naive(x, res, w, D)
    o2, s2 = R.ple_conv_prefill_vec(x, res, w, D)
    assert np.allclose(o1, o2, atol=1e-9)
    assert np.allclose(s1, s2, atol=1e-9)
    assert s1.shape == (C, CFG.conv_state_len)


def test_conv_real_channel_count_short_block():
    rng = np.random.default_rng(63)
    T, C, K, D = 2, CFG.ple_channels, CFG.ple_conv_kernel, CFG.conv_dilation
    x, res, w = _conv_inputs(rng, T, C, K, D)
    o1, s1 = R.ple_conv_prefill_naive(x, res, w, D)
    o2, s2 = R.ple_conv_prefill_vec(x, res, w, D)
    assert o1.shape == (T, C)
    assert np.allclose(o1, o2, atol=1e-7)
    assert np.allclose(s1, s2, atol=1e-7)


def test_conv_streaming_continuation_equals_single_pass():
    # Decode one token at a time must reproduce a full prefill (state carries
    # the dilated window), same invariant as the GDN continuation test.
    rng = np.random.default_rng(67)
    T, C, K, D = 12, 16, CFG.ple_conv_kernel, CFG.conv_dilation
    x, res, w = _conv_inputs(rng, T, C, K, D)
    full, _ = R.ple_conv_prefill_naive(x, res, w, D)
    state = None
    pieces = []
    for i in range(T):
        o, state = R.ple_conv_prefill_naive(x[i:i + 1], res[i:i + 1], w, D,
                                            state=state)
        pieces.append(o)
    assert np.allclose(np.concatenate(pieces), full, atol=1e-7)


def test_conv_single_token_boundary():
    rng = np.random.default_rng(71)
    C, K, D = 6, CFG.ple_conv_kernel, CFG.conv_dilation
    x, res, w = _conv_inputs(rng, 1, C, K, D)
    o1, s1 = R.ple_conv_prefill_naive(x, res, w, D)
    o2, s2 = R.ple_conv_prefill_vec(x, res, w, D)
    assert o1.shape == (1, C)
    assert np.allclose(o1, o2, atol=1e-9)


def test_conv_non_aligned_channel_count():
    rng = np.random.default_rng(73)
    T, C, K, D = 5, 10, CFG.ple_conv_kernel, CFG.conv_dilation  # C not multiple
    x, res, w = _conv_inputs(rng, T, C, K, D)
    o1, _ = R.ple_conv_prefill_naive(x, res, w, D)
    o2, _ = R.ple_conv_prefill_vec(x, res, w, D)
    assert np.allclose(o1, o2, atol=1e-9)


def test_conv_kernel_one_is_plain_input_times_weight():
    rng = np.random.default_rng(79)
    T, C, D = 4, 6, 3
    x, res, w = _conv_inputs(rng, T, C, 1, D)
    o, _ = R.ple_conv_prefill_vec(x, res, w, D)
    expect = res + R.silu(x * w[:, 0])
    assert np.allclose(o, expect, atol=1e-9)


def test_conv_long_sequence_state_window():
    rng = np.random.default_rng(83)
    T, C = 64, 12
    x, res, w = _conv_inputs(rng, T, C, CFG.ple_conv_kernel, CFG.conv_dilation)
    o1, s1 = R.ple_conv_prefill_naive(x, res, w, CFG.conv_dilation)
    o2, s2 = R.ple_conv_prefill_vec(x, res, w, CFG.conv_dilation)
    assert np.allclose(o1, o2, atol=1e-8)
    assert s1.shape == (C, CFG.conv_state_len)


# -- precision: BF16 storage, fp32 accumulate, vs fp64 exact ---------------- #
def test_gate_bf16_path_stays_inside_format_error():
    rng = np.random.default_rng(89)
    T, C, head = 4, 16, 4
    key, value, hidden, nk, nq, ncw = _gate_inputs(rng, T, C, head)
    exact_g, exact_n = R.ple_gate_vec(key.astype(np.float64), value.astype(np.float64),
                                       hidden.astype(np.float64), nk.astype(np.float64),
                                       nq.astype(np.float64), ncw.astype(np.float64),
                                       EPS, head)
    got_g, got_n = R.ple_gate_vec(R.bf16_round(key), R.bf16_round(value),
                                  R.bf16_round(hidden), R.bf16_round(nk),
                                  R.bf16_round(nq), R.bf16_round(ncw), EPS, head)
    # Dot over H terms: input rounding dominates, eps * sqrt(H) slack.
    bound = R.BF16_EPS * np.sqrt(head) * 4
    assert R.max_rel(got_g, exact_g) < bound
    assert R.max_rel(got_n, exact_n) < bound


def test_conv_bf16_path_stays_inside_format_error():
    rng = np.random.default_rng(97)
    T, C, K, D = 8, 8, CFG.ple_conv_kernel, CFG.conv_dilation
    x, res, w = _conv_inputs(rng, T, C, K, D)
    exact, _ = R.ple_conv_prefill_vec(x.astype(np.float64), res.astype(np.float64),
                                      w.astype(np.float64), D)
    got, _ = R.ple_conv_prefill_vec(R.bf16_round(x), R.bf16_round(res),
                                    R.bf16_round(w), D)
    bound = R.BF16_EPS * np.sqrt(K) * 4
    assert R.max_rel(got, exact) < bound
