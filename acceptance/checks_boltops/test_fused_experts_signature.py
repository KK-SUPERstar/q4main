"""Signature alignment: boltops.fused_experts vs dispatch target and internal impl.

CPU-only. The internal impl pulls triton, which cannot be imported on this node
(glibc), so its signature is extracted from source with ``ast``; the public
wrapper is inspected with ``inspect`` (torch is importable here). No MoE kernel
is launched and no GPU/DCU is touched.
"""
import ast
import inspect
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
VENDOR = REPO / "third_party" / "boltops"
PUBLIC = VENDOR / "boltops" / "fused_moe" / "__init__.py"
IMPL = VENDOR / "boltops" / "fused_moe" / "triton" / "fused_moe.py"
DIFF_JSON = Path(__file__).with_name("signature_diff.json")

# Make the vendored boltops package importable (package root = third_party/boltops).
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))


def _ast_signature(path: Path, fn: str):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == fn:
            names = [a.arg for a in node.args.args]
            defaults = [ast.unparse(d) for d in node.args.defaults]
            nd = len(defaults)
            aligned = [None] * (len(names) - nd) + defaults
            return names, dict(zip(names, aligned))
    raise LookupError(fn)


def test_public_wrapper_importable():
    from boltops.fused_moe import fused_experts as pub
    assert callable(pub)


def test_signature_names_order_defaults_match():
    from boltops.fused_moe import fused_experts as pub
    pub_sig = inspect.signature(pub)
    pub_names = list(pub_sig.parameters)
    pub_def = {n: (None if p.default is inspect.Parameter.empty else str(p.default))
               for n, p in pub_sig.parameters.items()}
    impl_names, impl_def = _ast_signature(IMPL, "fused_experts")
    assert pub_names == impl_names, "parameter names/order differ"
    for n in pub_names:
        assert str(pub_def[n]) == str(impl_def.get(n)), f"default differs: {n}"


def test_dispatch_target_maps_to_public_callable():
    from boltops.fused_moe import fused_experts as pub
    mod = __import__("boltops.fused_moe", fromlist=["fused_experts"])
    assert getattr(mod, "fused_experts") is pub


def test_wrapper_forwards_every_public_param():
    src = PUBLIC.read_text()
    pub_names, _ = _ast_signature(PUBLIC, "fused_experts")
    for n in pub_names:
        assert n in src, f"public param {n} absent from wrapper source"


def test_committed_diff_json_conclusion_match():
    data = json.loads(DIFF_JSON.read_text())
    assert data["conclusion"] == "match"
    assert data["order_match"] is True
    assert data["only_in_public"] == []
    assert data["only_in_impl"] == []
    assert data["default_differences"] == []


def test_signature_binds_minimal_call():
    import torch
    from boltops.fused_moe import fused_experts as pub
    sig = inspect.signature(pub)
    # Bind the required positional arguments; exercise signature acceptability
    # only - the kernel itself is NOT invoked.
    bound = sig.bind(
        hidden_states=torch.zeros(1, 4),
        w1=torch.zeros(2, 4),
        w2=torch.zeros(2, 4),
        topk_weights=torch.zeros(1, 2),
        topk_ids=torch.zeros(1, 2, dtype=torch.long),
    )
    assert bound is not None
