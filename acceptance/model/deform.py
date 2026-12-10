"""Deformation tests: TP sharding, batch, KV-cache and prefill/decode paths.

Each deformation runs on CPU with seeded random weights and reports either
``equivalent`` or ``differed`` with the measured max absolute / relative error.
The all-reduce semantics for TP are reproduced in numpy (row-parallel partial
products summed; column-parallel slices concatenated), matching the ops_cpu TP
helpers.

These are random-weight CPU checks. They prove the serving paths agree in
arithmetics; real serving behaviour on the card is 待真机.
"""
from __future__ import annotations

import copy

import numpy as np

from acceptance.ops_cpu.tiny_model import Cache, TinyConfig, TinyQwen4
from acceptance.model.diff_ref import NaiveModel, VectorizedModel, make_weights, _err


def _cfg(**kw) -> TinyConfig:
    base = dict(vocab=12, hidden=16, layers=2, experts=2, heads=2,
                head_dim=4, value_dim=4, ple_dim=8, ngram=4, seed=5)
    base.update(kw)
    return TinyConfig(**base)


def test_tp1_vs_tp2() -> dict[str, object]:
    """TP=1 and TP=2 must produce the same logits after all-reduce."""
    m = TinyQwen4(_cfg())
    ids = np.array([1, 2, 3, 4])
    one = m.forward(ids, tp_parts=1)
    two = m.forward(ids, tp_parts=2)
    err = _err(one, two)
    return {"deform": "TP=1 vs TP=2", "verdict": "equivalent" if err["within"] else "differed",
            **err, "note": "row-parallel partial sums reduced (all-reduce) in numpy"}


def test_batch_consistency() -> dict[str, object]:
    """Batch 1/2/4/8: finite shapes; first-token logits match isolated forward.

    Causal attention means row 0 attends only to itself, so its logits must be
    identical regardless of how many later rows are packed.
    """
    m = TinyQwen4(_cfg())
    tok = 3
    lone = m.forward(np.array([tok]))[-1]
    records = []
    for b in (1, 2, 4, 8):
        ids = np.array([tok] + [1 + (i % 9) for i in range(b - 1)])
        out = m.forward(ids)
        finite = bool(np.isfinite(out).all())
        err = _err(lone, out[0])
        records.append({"batch": b, "finite": finite, "shape": list(out.shape),
                        "first_row": err})
    all_ok = all(r["finite"] and r["first_row"]["within"] for r in records)
    max_abs = max(r["first_row"]["max_abs"] for r in records)
    max_rel = max(r["first_row"]["max_rel"] for r in records)
    return {"deform": "batch 1/2/4/8", "verdict": "equivalent" if all_ok else "differed",
            "max_abs": max_abs, "max_rel": max_rel, "batches": records,
            "note": "first row is causal-isolated; later rows attend within the packed sequence"}


def test_cache_prefill_decode() -> dict[str, object]:
    """prefill -> decode must reproduce the one-shot full forward."""
    m = TinyQwen4(_cfg())
    ids = np.array([3, 9, 1, 1, 8, 2])
    full = m.forward(ids)

    cache = Cache()
    m.forward(ids[:2], cache=cache)
    tail = m.forward(ids[2:], cache=cache)
    err = _err(full[2:], tail)
    return {"deform": "cache prefill->decode vs full forward",
            "verdict": "equivalent" if err["within"] else "differed", **err}


def test_prefill_vs_decode_hidden() -> dict[str, object]:
    """Same token's last-layer hidden state agrees across prefill and decode.

    Uses the two diff implementations with explicit hidden-state capture:
    one-shot prefill hidden vs cached-decode hidden for the final token.
    """
    cfg = _cfg()
    weights = make_weights(5, cfg)
    ids = np.array([4, 4, 6, 2])

    pre = NaiveModel(copy.deepcopy(weights), cfg)
    pre_logits, pre_hid = pre.forward(ids)

    dec = NaiveModel(copy.deepcopy(weights), cfg)
    cache: dict = {}
    dec.forward(ids[:-1], cache=cache)
    dec_logits, dec_hid = dec.forward(ids[-1:], cache=cache)

    err = _err(pre_hid[-1][-1], dec_hid[-1][-1])
    return {"deform": "prefill vs decode hidden state (last token)",
            "verdict": "equivalent" if err["within"] else "differed", **err,
            "note": "GDN state and PLE n-gram tail travel with the cache"}


def run_all() -> dict[str, object]:
    records = [test_tp1_vs_tp2(), test_batch_consistency(),
               test_cache_prefill_decode(), test_prefill_vs_decode_hidden()]
    all_ok = all(r["verdict"] == "equivalent" for r in records)
    return {"deformations": records,
            "all_equivalent": all_ok,
            "declaration": (
                "Random-weight CPU deformation checks. Serving-path equivalence "
                "on the real card (RCCL all-reduce, paged KV, scheduler chunking) "
                "is 待真机.")}
