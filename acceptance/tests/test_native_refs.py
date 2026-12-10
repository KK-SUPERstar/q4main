"""Reference maths, verified by hand on tiny cases.

This is the part that must be right before any GPU comparison means anything:
if the reference is wrong, a correct kernel is reported as broken. Runs with
numpy only, so it is testable on a CPU login node.
"""
from __future__ import annotations

import numpy as np
import pytest

from acceptance.g0g9.ops import refs


def test_gemv_matches_hand_product():
    W = np.array([[1, 2], [3, 4]], np.float16)
    x = np.array([1, 1], np.float16)
    assert np.allclose(refs.ref_gemv(W, x), [3, 7])


def test_moe_indexing_is_expert_major():
    # W[e,n,k], X[e,m,k] -> Y[e,m,n]
    W = np.zeros((1, 2, 2), np.float16)
    W[0, 0, 0] = 1
    W[0, 1, 1] = 1
    X = np.zeros((1, 1, 2), np.float16)
    X[0, 0, 0] = 2
    X[0, 0, 1] = 3
    Y = refs.ref_moe(W, X)
    assert Y.shape == (1, 1, 2)
    assert np.allclose(Y[0, 0], [2, 3])


def test_conv1d_is_causal_and_zero_padded():
    x = np.array([[1], [2]], np.float16)          # T=2, C=1
    w = np.array([[1, 1]], np.float16)            # K=2
    b = np.zeros(1, np.float16)
    y = refs.ref_conv1d(x, w, b, 2)
    # t=0 sees only the current sample, t=1 sees both
    assert np.allclose(y[:, 0], [1, 3])


def test_conv1d_includes_bias_every_step():
    x = np.zeros((3, 1), np.float16)
    w = np.zeros((1, 3), np.float16)
    b = np.array([0.5], np.float16)
    y = refs.ref_conv1d(x, w, b, 3)
    assert np.allclose(y[:, 0], [0.5, 0.5, 0.5])


def test_gdn_decode_hand_traced():
    """One head, D=2, decay=1, beta=1.

    S=[[1,0],[0,1]], k=[1,0], q=[1,0], v=[0,0]
      Sh = S
      kv = Sh^T k = [1,0]
      dd = (v - kv) = [-1,0]
      Sh = Sh + outer(k,dd) = [[0,0],[0,1]]
      o  = Sh^T q = [0,0]
    """
    S = np.array([[[1.0, 0.0], [0.0, 1.0]]])
    q = np.array([[1.0, 0.0]])
    k = np.array([[1.0, 0.0]])
    v = np.zeros((1, 2))
    beta = np.array([1.0])
    g = np.array([0.0])
    S_new, o = refs.ref_gdn_decode(S, q, k, v, beta, g, 1, 1, 2)
    assert np.allclose(o, [[0.0, 0.0]])
    assert np.allclose(S_new[0], [[0.0, 0.0], [0.0, 1.0]])


def test_gdn_decode_does_not_mutate_input():
    S = np.ones((1, 2, 2), np.float32)
    before = S.copy()
    refs.ref_gdn_decode(S, np.ones((1, 2), np.float32),
                        np.ones((1, 2), np.float32),
                        np.ones((1, 2), np.float32),
                        np.array([0.5], np.float32),
                        np.array([0.0], np.float32), 1, 1, 2)
    assert np.array_equal(S, before), "reference mutated the caller's state"


def test_gdn_decode_decay_shrinks_state():
    """A large negative log-decay must suppress the contribution of old state."""
    S = np.eye(2, dtype=np.float32)[None, :, :]
    q = np.array([[1.0, 0.0]], np.float32)
    k = np.zeros((1, 2), np.float32)
    v = np.zeros((1, 2), np.float32)
    _, o_fresh = refs.ref_gdn_decode(S, q, k, v, np.array([0.0]),
                                     np.array([0.0]), 1, 1, 2)
    _, o_decayed = refs.ref_gdn_decode(S, q, k, v, np.array([0.0]),
                                       np.array([-50.0]), 1, 1, 2)
    assert abs(o_fresh[0, 0]) > 0.9
    assert abs(o_decayed[0, 0]) < 1e-6


def test_rel_err_scale_and_zero():
    ref = np.array([1.0, 0.0])
    assert refs.rel_err(ref, ref) == 0.0
    assert refs.rel_err(ref, np.array([1.1, 0.0])) == pytest.approx(0.1, 1e-6)


def test_rel_err_is_relative_not_absolute():
    big = np.array([1000.0])
    assert refs.rel_err(big, np.array([1001.0])) == pytest.approx(0.001, 1e-9)
