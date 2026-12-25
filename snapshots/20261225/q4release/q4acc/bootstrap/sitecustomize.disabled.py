"""Q4 per-model-forward host phase ledger (opt-in Q4_STEP_LEDGER=1).

Diagnostic only: wraps qwen4_exp decoder submodules with perf_counter_ns.
It records CPU-side call regions (launch + host wait), NOT device kernel time;
pair with a torch profiler chrome trace for the GPU/async timeline.

Output: one JSON line per Qwen4ExpModel.forward invocation to
Q4_LEDGER_FILE.<pid>.jsonl (or $Q4_LEDGER_DIR/ledger_<rank>_<pid>.jsonl).
All logic is best-effort and must never break inference.
"""
import json
import os
import sys
import threading
import time

if os.environ.get("Q4_STEP_LEDGER") != "1":
    pass

_NS = time.perf_counter_ns
_LOCAL = threading.local()
_TARGET = "vllm.models.qwen4_exp.amd.model"
_PATCHED = False


def _cur():
    return getattr(_LOCAL, "rec", None)


def _wrap_child(module, attr, bucket):
    m = getattr(module, attr, None)
    if m is None or getattr(m, "_q4led_wrapped", False):
        return
    orig = m.forward

    def wrapped(*args, **kwargs):
        rec = _cur()
        if rec is None:
            return orig(*args, **kwargs)
        t0 = _NS()
        try:
            return orig(*args, **kwargs)
        finally:
            dt = _NS() - t0
            rec[bucket] = rec.get(bucket, 0) + dt
            bn = bucket + "_n"
            rec[bn] = rec.get(bn, 0) + 1

    m.forward = wrapped
    try:
        m._q4led_wrapped = True
    except Exception:
        pass


def _tensor_m(args, kwargs):
    try:
        import torch
        for x in list(args) + list(kwargs.values()):
            if isinstance(x, torch.Tensor) and x.dim() >= 1:
                return int(x.shape[0])
    except Exception:
        pass
    return None


def _emit(rec):
    try:
        d = os.environ.get("Q4_LEDGER_DIR", "/root/private_data/q4tmp/logs")
        os.makedirs(d, exist_ok=True)
        rank = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "x"))
        path = os.path.join(d, "ledger_rank%s_pid%d.jsonl" % (rank, os.getpid()))
        rec["ts"] = time.time()
        with open(path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _patch(mod):
    global _PATCHED
    if _PATCHED:
        return True

    Decoder = getattr(mod, "Qwen4ExpDecoderLayer", None)
    Backbone = getattr(mod, "Qwen4ExpModel", None)
    if Decoder is None or Backbone is None:
        return False

    orig_init = Decoder.__init__

    def init_wrapped(self, *a, **k):
        orig_init(self, *a, **k)
        try:
            _wrap_child(self, "ple", "ple_ns")
            _wrap_child(self, "attn_hyper_connection", "hc_attn_ns")
            _wrap_child(self, "mlp_hyper_connection", "hc_mlp_ns")
            if getattr(self, "linear_attn", None) is not None:
                _wrap_child(self, "linear_attn", "gdn_ns")
            if getattr(self, "self_attn", None) is not None:
                cls = type(self.self_attn).__name__
                bucket = "qsa_ns" if "QSA" in cls else "fullattn_ns"
                _wrap_child(self, "self_attn", bucket)
            _wrap_child(self, "mlp", "moe_ns")
        except Exception:
            pass

    Decoder.__init__ = init_wrapped

    orig_layer_fwd = Decoder.forward

    def layer_wrapped(self, *a, **k):
        rec = _cur()
        if rec is None:
            return orig_layer_fwd(self, *a, **k)
        t0 = _NS()
        try:
            return orig_layer_fwd(self, *a, **k)
        finally:
            rec["layer_ns"] = rec.get("layer_ns", 0) + (_NS() - t0)
            rec["layers_n"] = rec.get("layers_n", 0) + 1

    Decoder.forward = layer_wrapped

    orig_fwd = Backbone.forward
    _SEQ = {"n": 0}

    def backbone_wrapped(self, *a, **k):
        parent = _cur()
        rec = {"seq": _SEQ["n"], "pid": os.getpid(),
               "m_rows": _tensor_m(a, k)}
        _SEQ["n"] += 1
        _LOCAL.rec = rec
        t0 = _NS()
        try:
            return orig_fwd(self, *a, **k)
        finally:
            rec["wall_ns"] = _NS() - t0
            # derived residuals (CPU regions)
            child_keys = ("ple_ns", "hc_attn_ns", "hc_mlp_ns",
                          "gdn_ns", "qsa_ns", "fullattn_ns", "moe_ns")
            child_sum = sum(rec.get(x, 0) for x in child_keys)
            rec["child_sum_ns"] = child_sum
            rec["layer_glue_ns"] = max(0, rec.get("layer_ns", 0) - child_sum)
            rec["outside_layers_ns"] = max(
                0, rec["wall_ns"] - rec.get("layer_ns", 0))
            if parent is None:
                _emit(rec)
                _LOCAL.rec = None
            else:
                # nested backbone (should not normally happen); fold upward
                for kk, vv in rec.items():
                    if kk.endswith("_ns") and isinstance(vv, int):
                        parent[kk] = parent.get(kk, 0) + vv
                _LOCAL.rec = parent

    Backbone.forward = backbone_wrapped
    _PATCHED = True
    return True


def _try_patch():
    try:
        mod = sys.modules.get(_TARGET)
        if mod is not None and _patch(mod):
            return True
    except Exception:
        pass
    return False


if os.environ.get("Q4_STEP_LEDGER") == "1" and not _try_patch():
    import builtins
    _orig_import = builtins.__import__

    def _import_hook(name, *a, **k):
        m = _orig_import(name, *a, **k)
        try:
            if not _PATCHED and name == _TARGET:
                _patch(sys.modules.get(_TARGET))
        except Exception:
            pass
        return m

    builtins.__import__ = _import_hook
