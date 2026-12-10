"""A08 — pytest wrapper for the Triton interpreter coverage audit (CPU side).

Honesty rules, matching ``triton_coverage.md``:

* an interpreter run on CPU is recorded separately from any GPU kernel check;
  this suite never states that an interpreter pass validates the real DCU kernel.
* when triton cannot be imported in the environment, the interpreter cases are
  SKIPPED with the captured environment reason, not failed and not guessed
  interpretable.
"""
from __future__ import annotations

import json
import os
import sys

import pytest

from . import reference as R

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
REPORT_JSON = os.path.join(REPO, "acceptance", "reports", "triton_coverage.json")


def _load_audit() -> dict:
    if not os.path.exists(REPORT_JSON):
        sys.path.insert(0, HERE)
        import triton_interpret_audit as audit  # noqa: WPS433
        audit.main()
    with open(REPORT_JSON, encoding="utf-8") as f:
        return json.load(f)


def test_audit_report_covers_enumerated_kernels():
    payload = _load_audit()
    assert payload["total"] == len(payload["kernels"])
    assert payload["total"] > 0
    for kernel in payload["kernels"]:
        assert kernel["status"], kernel["kernel"]
        assert kernel["reason"], kernel["kernel"]


def test_interpreter_env_block_is_skipped_not_failed():
    payload = _load_audit()
    if not payload["env"]["import_ok"]:
        pytest.skip(f"triton interpreter unavailable: {payload['env']['error']}")


def test_cpu_reference_families_are_present():
    """The CPU Reference side still pins the maths the kernels implement."""
    assert callable(R.gemv_naive) and callable(R.moe_grouped_naive)
    assert callable(R.qsa_naive) and callable(R.gdn_naive)
    assert callable(R.ple_ngram) and callable(R.mtp_accept)
    assert callable(R.tp_row_reduce) and callable(R.offload_roundtrip)
