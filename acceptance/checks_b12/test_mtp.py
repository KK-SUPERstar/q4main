"""MTP (B13): greedy speculative verification + acceptance-rate metric.

Semantics from vLLM's rejection_greedy_sample_kernel
(t_n5_spec_accept_diff.py:122-140): walk each request's draft against the
target argmax; emit the target token at every position until the first
mismatch; the bonus token is appended ONLY when the whole draft matched.

The draft fc_embedding / fc_hidden projections are generic linears and are
covered by BoltOPs; this file pins the acceptance control flow, which is the
MTP-specific part.
"""
from __future__ import annotations

import numpy as np
import pytest

from acceptance.checks_b12 import reference_b12 as R

CFG = R.CFG
PAD = -1


def _batch(draft, targ, cu, bonus, is_greedy=None):
    B = len(cu)
    if is_greedy is None:
        is_greedy = np.ones(B, dtype=bool)
    return (np.asarray(draft, dtype=np.int64), np.asarray(targ, dtype=np.int64),
            np.asarray(cu, dtype=np.int64), np.asarray(bonus, dtype=np.int64),
            np.asarray(is_greedy, dtype=bool))


# -- hand-computed greedy cases --------------------------------------------- #
def test_all_accepted_emits_bonus():
    d, t, cu, b, g = _batch([1, 2, 3], [1, 2, 3, 4], [3], [4])
    out = R.verify_greedy_naive(d, cu, t, b, g, 3)
    assert out[0].tolist() == [1, 2, 3, 4]
    assert R.verify_greedy_vec(d, cu, t, b, g, 3).tolist() == out.tolist()


def test_first_position_rejected_no_bonus_recovers_target():
    d, t, cu, b, g = _batch([9, 2, 3], [1, 2, 3, 4], [3], [4])
    out = R.verify_greedy_naive(d, cu, t, b, g, 3)
    # rejected at p=0: recovered target argmax 1, no bonus.
    assert out[0].tolist() == [1, PAD, PAD, PAD]
    assert R.verify_greedy_vec(d, cu, t, b, g, 3).tolist() == out.tolist()


def test_partial_match_accepts_prefix_then_recovers():
    d, t, cu, b, g = _batch([1, 2, 9, 4], [1, 2, 3, 4], [4], [7])
    out = R.verify_greedy_naive(d, cu, t, b, g, 4)
    assert out[0].tolist() == [1, 2, 3, PAD, PAD]
    assert R.verify_greedy_vec(d, cu, t, b, g, 4).tolist() == out.tolist()


def test_naive_matches_vectorised_on_mixed_batch():
    rng = np.random.default_rng(41)
    B, L, V = 8, 5, CFG.vocab
    counts = rng.integers(1, L + 1, size=B)
    cu = np.cumsum(counts)
    n = int(cu[-1])
    draft = rng.integers(0, V, size=n)
    # Make roughly half the positions match.
    targ = draft.copy()
    flip = rng.random(n) < 0.5
    targ[flip] = rng.integers(0, V, size=int(flip.sum()))
    bonus = rng.integers(0, V, size=B)
    out_a = R.verify_greedy_naive(draft, cu, targ, bonus, np.ones(B, bool), L)
    out_b = R.verify_greedy_vec(draft, cu, targ, bonus, np.ones(B, bool), L)
    assert np.array_equal(out_a, out_b)


# -- acceptance rate metric --------------------------------------------------- #
def test_acceptance_rate_is_position_level():
    # req0: 2/3 accepted; req1: 3/3 accepted.
    d = [1, 2, 9, 5, 6, 7]
    t = [1, 2, 3, 5, 6, 7]
    cu = [3, 6]
    st = R.acceptance_stats(np.asarray(d), np.asarray(cu), np.asarray(t))
    assert st["accepted_tokens"] == 5
    assert st["draft_positions"] == 6
    assert st["acceptance_rate"] == pytest.approx(5 / 6)
    assert st["fully_accepted"] == 1
    assert st["fully_accepted_fraction"] == pytest.approx(0.5)


def test_acceptance_rate_all_rejected():
    d = [9, 9, 9]
    t = [1, 2, 3]
    st = R.acceptance_stats(np.asarray(d), np.asarray([3]), np.asarray(t))
    assert st["accepted_tokens"] == 0
    assert st["acceptance_rate"] == 0.0
    assert st["fully_accepted"] == 0


def test_acceptance_rate_all_accepted():
    d = [1, 2, 3]
    t = [1, 2, 3]
    st = R.acceptance_stats(np.asarray(d), np.asarray([3]), np.asarray(t))
    assert st["accepted_tokens"] == 3
    assert st["acceptance_rate"] == 1.0
    assert st["fully_accepted"] == 1


# -- boundary: beam width 1 vs >1, ragged lengths, padding -------------------- #
def test_beam_width_one_single_request():
    d, t, cu, b, g = _batch([7], [7], [1], [9])
    out = R.verify_greedy_naive(d, cu, t, b, g, 1)
    assert out[0].tolist() == [7, 9]  # single draft fully accepted -> bonus


def test_beam_width_greater_than_one_batch():
    rng = np.random.default_rng(43)
    B, L = 4, 7
    counts = np.full(B, L)
    cu = np.cumsum(counts)
    draft = rng.integers(0, CFG.vocab, size=int(cu[-1]))
    targ = draft.copy()
    targ[::3] = rng.integers(0, CFG.vocab, size=(int(cu[-1]) + 2) // 3)
    bonus = rng.integers(0, CFG.vocab, size=B)
    out_a = R.verify_greedy_naive(draft, cu, targ, bonus, np.ones(B, bool), L)
    out_b = R.verify_greedy_vec(draft, cu, targ, bonus, np.ones(B, bool), L)
    assert np.array_equal(out_a, out_b)
    assert out_a.shape == (B, L + 1)


def test_ragged_per_request_draft_lengths():
    d = [1, 2, 3, 4, 5]
    t = [1, 9, 4, 4, 5]
    cu = [1, 3, 5]
    bonus = [7, 8, 9]
    out = R.verify_greedy_naive(np.asarray(d), np.asarray(cu), np.asarray(t),
                                np.asarray(bonus), np.ones(3, bool), 3)
    # req0 len1 match -> bonus; req1 len2 reject at 0, recover 9; req2 match.
    assert out[0].tolist()[:2] == [1, 7]
    assert out[1].tolist()[:2] == [9, PAD]
    assert out[2].tolist()[:3] == [4, 5, 9]


def test_padding_draft_token_forced_reject():
    # draft -1 (padding) can never equal a real target id -> reject.
    d = [-1, 2]
    t = [2, 2]
    out = R.verify_greedy_naive(np.asarray(d), np.asarray([2]), np.asarray(t),
                                np.asarray([0]), np.ones(1, bool), 2)
    assert out[0, 0] == 2  # recovered target
    assert out[0, 1] == PAD


def test_non_greedy_request_is_skipped():
    d, t, cu, b, g = _batch([1, 2], [9, 9], [2], [0], is_greedy=[False])
    out = R.verify_greedy_naive(d, cu, t, b, g, 2)
    assert (out[0] == PAD).all()


def test_empty_batch_is_noop():
    cu = np.zeros(0, dtype=np.int64)
    out = R.verify_greedy_naive(np.zeros(0, np.int64), cu, np.zeros(0, np.int64),
                                np.zeros(0, np.int64), np.zeros(0, bool), 3)
    assert out.shape == (0, 4)


# -- legacy prefix+bonus cross-check (reference.py:198) ------------------------ #
def test_legacy_accept_prefix_matches_repo_reference():
    assert R.mtp_accept_prefix([1, 2, 3], [1, 2, 3, 4]) == (3, [1, 2, 3, 4])
    assert R.mtp_accept_prefix([9, 2, 3], [1, 2, 3, 4]) == (0, [1])
    n, out = R.mtp_accept_prefix([1, 2, 9, 4], [1, 2, 3, 4])
    assert (n, out) == (2, [1, 2, 3])


# -- real-shape anchor -------------------------------------------------------- #
def test_real_shape_anchor_dims():
    assert CFG.vocab == 248320
    assert CFG.hidden == 2048
    # MTP drafter: 1 layer, fc_embedding/fc_hidden [2048,2048], HC multi stream
    # [T, hc_count*H] = [T, 8192]. Verify itself is integer over vocab.
    assert CFG.hc_count * CFG.hidden == 8192
