"""Q4 TP2 one-shot step diagnostics for gfx936.

Designed around the production FULL_CUDAGRAPH path: decode replay goes through
CudaGraphManager.run_fullgraph and does NOT call Qwen4ExpModel.forward, so
module-level forward wrappers cannot see decode. The primary ledger is therefore
at GPUModelRunner.execute_model / sample_tokens, with:

  * CPU perf_counter wall time for the two worker RPC stages;
  * CUDA event GPU elapsed ranges for execute (target graph) and sample/draft;
  * M / request count / full-cudagraph flag;
  * optional one-step torch.profiler chrome trace after warmup.

Runtime markers (same directory):
  ENABLE   : install import hooks (pth already imports this module)
  RECORD   : write runner JSONL records
  PROF     : arm one M=3 torch.profiler trace

All instrumentation is best-effort and must never break inference.
"""
import atexit
import json
import os
import sys
import threading
import time
import traceback

DIR = os.environ.get("Q4_LEDGER_DIR", "/root/private_data/q4tmp/logs/ledger08")
ENABLE_MARKER = os.path.join(DIR, "ENABLE")
RECORD_MARKER = os.path.join(DIR, "RECORD")
PROF_MARKER = os.path.join(DIR, "PROF")
TARGET_MODEL = "vllm.models.qwen4_exp.amd.model"
TARGET_RUNNER = "vllm.v1.worker.gpu.model_runner"
_NS = time.perf_counter_ns
_LOCK = threading.Lock()
_PATCHED_MODEL = False
_PATCHED_RUNNER = False
_STATE = {
    "decode_seen": 0,
    "flush_every": 8,
    "pending": [],
    "prof": None,
    "prof_done": False,
    "prof_started_seq": None,
}


# --------------------------------------------------------------------------- #
# basics
# --------------------------------------------------------------------------- #
def _marker(path):
    try:
        return os.path.exists(path)
    except Exception:
        return False


def enabled():
    return os.environ.get("Q4_STEP_LEDGER") == "1" or _marker(ENABLE_MARKER)


def recording():
    return os.environ.get("Q4_LEDGER_RECORD") == "1" or _marker(RECORD_MARKER)


def profiling_armed():
    return os.environ.get("Q4_LEDGER_PROF") == "1" or _marker(PROF_MARKER)


def _role():
    try:
        with open("/proc/self/cmdline", "rb") as f:
            cmd = f.read().replace(b"\0", b" ").decode("utf-8", "ignore")
        if "Worker_TP" in cmd:
            return "tp" + cmd.split("Worker_TP", 1)[1][:1]
    except Exception:
        pass
    rank = os.environ.get("RANK", os.environ.get("LOCAL_RANK"))
    return ("rank" + rank) if rank is not None else "p"


def _path(kind):
    return os.path.join(DIR, f"{kind}_{_role()}_pid{os.getpid()}.jsonl")


def _write(kind, rec):
    try:
        os.makedirs(DIR, exist_ok=True)
        rec["ts"] = time.time()
        with open(_path(kind), "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    except Exception:
        pass


def _status(msg, **kw):
    try:
        os.makedirs(DIR, exist_ok=True)
        kw.update({"ts": time.time(), "pid": os.getpid(), "role": _role(),
                   "msg": msg})
        with open(os.path.join(DIR, "status.log"), "a") as f:
            f.write(json.dumps(kw, ensure_ascii=False, default=str) + "\n")
    except Exception:
        pass


def _err(where):
    _status("error", where=where, tb=traceback.format_exc(limit=4))


def _cuda_event():
    try:
        import torch
        return torch.cuda.Event(enable_timing=True)
    except Exception:
        return None


def _event_ms(a, b):
    try:
        if a is None or b is None:
            return None
        return float(a.elapsed_time(b))
    except Exception:
        return None


def _sched_m(scheduler_output):
    try:
        n = getattr(scheduler_output, "total_num_scheduled_tokens", None)
        if isinstance(n, int):
            return n
        d = getattr(scheduler_output, "num_scheduled_tokens", None)
        if isinstance(d, dict):
            return int(sum(int(v) for v in d.values()))
    except Exception:
        pass
    return None


def _batch_from_state(runner):
    """Read InputBatch M/reqs from execute_model_state before sample consumes it."""
    try:
        st = getattr(runner, "execute_model_state", None)
        ib = getattr(st, "input_batch", None)
        if ib is not None:
            return (getattr(ib, "num_tokens", None),
                    getattr(ib, "num_reqs", None))
    except Exception:
        pass
    return None, None


def _full_flag(runner_mod):
    try:
        st = getattr(runner_mod, "step_timing", None)
        batch = getattr(st, "_batch", None)
        if batch and len(batch) >= 3:
            return bool(batch[0]), int(batch[1]), int(batch[2])
    except Exception:
        pass
    return None, None, None


# --------------------------------------------------------------------------- #
# GPU event flush
# --------------------------------------------------------------------------- #
_TIMING = threading.local()


def _stamp():
    try:
        event = _cuda_event()
        if event is not None:
            event.record()
        return event
    except Exception:
        return None


# Call sites in GPUModelRunner.execute_model (the pinned Runner V2).
# Method wrappers have identical arguments and return values to the originals.
EXEC_HOST_HOOKS = {
    "runner": {
        "update_pp_decode_requests": "pp_requests",
        "finish_requests": "finish_requests",
        "free_states": "free_states",
        "add_requests": "add_requests",
        "update_requests": "update_requests",
        "gather_batch_req_state": "batch_state",
        "prepare_inputs": "prepare_inputs",
        "prepare_attn": "prepare_attn",
    },
    "block_tables": {"apply_staged_writes": "block_table_writes"},
    "sampler": {"apply_staged_writes": "sampler_upload"},
    "model_state": {
        "preprocess_state": "preprocess_state",
        "prepare_attn": "attn_metadata",
        "prepare_inputs_embeds": "input_embeds",
        "prepare_inputs": "model_inputs",
    },
    "eplb": {"prepare_forward": "eplb_prepare"},
    "kv_connector": {"pre_forward": "kv_pre_forward", "finish_forward": "kv_finish_forward"},
    "runner_module": {
        "dispatch_cg_and_sync_dp": "dispatch_graph",
        "build_slot_mappings_by_layer": "slot_mappings",
    },
}


# --------------------------------------------------------------------------- #
# Per-attention-group split of build_attn_metadata (Q4_ATTN_SPLIT=1)
# --------------------------------------------------------------------------- #
_ATTN_SPLIT = {"patched": False, "span_list": None, "n": 0}


def _split_wrap_group(group, idx):
    builder_cls = "?"
    builder = None
    try:
        builder = group.get_metadata_builder(0)
        builder_cls = type(builder).__name__
    except Exception:
        builder = None
    targets = []
    for name, kind in (("build_metadata", "b"),
                       ("update_block_table", "u"),
                       ("build_metadata_for_cudagraph_capture", "c")):
        fn = getattr(group, name, None)
        if callable(fn):
            targets.append((group, name, "g%d%s.%s" % (idx, kind, builder_cls)))
    if builder is not None:
        fn = getattr(builder, "update_block_table", None)
        if callable(fn):
            targets.append((builder, "update_block_table",
                            "g%dB.%s" % (idx, builder_cls)))
        fn = getattr(builder, "build", None)
        if callable(fn):
            targets.append((builder, "build", "g%ds.%s" % (idx, builder_cls)))
    for obj, name, label in targets:
        orig = getattr(obj, name, None)
        if not callable(orig) or getattr(orig, "_q4split", False):
            continue

        def timed(*a, _o=orig, _l=label, **k):
            spans = getattr(_TIMING, "spans", None)
            if spans is None:
                return _o(*a, **k)
            t0 = _NS()
            prev = _OP_SPAN.get("in")
            _OP_SPAN["in"] = _l
            try:
                return _o(*a, **k)
            finally:
                _OP_SPAN["in"] = prev
                spans.append((_l, None, None, _NS() - t0, t0))

        timed._q4split = True
        try:
            setattr(obj, name, timed)
        except (AttributeError, TypeError):
            pass


def _install_attn_split():
    if _ATTN_SPLIT["patched"]:
        return
    for modname in ("vllm.v1.worker.gpu.attn_utils",
                    "vllm.v1.worker.gpu.model_states.mamba_hybrid",
                    "vllm.v1.worker.gpu.spec_decode.speculator"):
        mod = sys.modules.get(modname)
        if mod is None:
            continue
        orig = getattr(mod, "build_attn_metadata", None)
        if not callable(orig) or getattr(orig, "_q4split_outer", False):
            continue

        def outer(*a, _o=orig, **k):
            groups = a[0] if a else k.get("attn_groups")
            if groups:
                for i, gs in enumerate(groups):
                    for g in gs:
                        if not getattr(g, "_q4split_done", False):
                            _split_wrap_group(g, i)
                            try:
                                g._q4split_done = True
                            except Exception:
                                pass
            spans = getattr(_TIMING, "spans", None)
            if spans is None:
                return _o(*a, **k)
            if _ATTN_SPLIT["span_list"] is not spans:
                _ATTN_SPLIT["span_list"] = spans
                _ATTN_SPLIT["n"] = 0
            label = "buildcall%d" % _ATTN_SPLIT["n"]
            _ATTN_SPLIT["n"] += 1
            t0 = _NS()
            try:
                return _o(*a, **k)
            finally:
                spans.append((label, None, None, _NS() - t0, t0))

        outer._q4split_outer = True
        mod.build_attn_metadata = outer
    _ATTN_SPLIT["patched"] = True


# --------------------------------------------------------------------------- #
# H2D copy spans + content cache inside attention metadata builders
# (Q4_H2D_SPAN=1 to record, Q4_H2D_CACHE=1 to reuse identical uploads)
# --------------------------------------------------------------------------- #
_H2D = {"patched": False}


def _h2d_key(data, device):
    try:
        if hasattr(data, "detach"):
            t = data.detach()
            if t.device.type != "cpu":
                return None
            t = t.cpu().contiguous()
            return (str(t.dtype), tuple(t.shape), t.numpy().tobytes(), str(device))
        return (type(data).__name__, repr(data)[:256], str(device))
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# GC switch + per-op spans inside attention metadata builders
# (Q4_GC_OFF=1 disables cyclic GC, Q4_OP_SPAN=1 times torch ops inside builders)
# --------------------------------------------------------------------------- #
if os.environ.get("Q4_GC_OFF") == "1":  # experiment only, not a shipping default
    try:
        import gc

        gc.disable()
        _status("gc_disabled")
    except Exception:
        _err("gc_off")

_OP_SPAN = {"in": None, "patched": False}


def _install_op_span():
    if _OP_SPAN["patched"]:
        return
    import torch as _torch
    names = ("diff", "cumsum", "argsort", "repeat_interleave", "gather",
             "arange", "empty", "zeros", "full", "cat", "tensor", "stack",
             "index_select", "nonzero")
    for name in names:
        orig = getattr(_torch, name, None)
        if not callable(orig) or getattr(orig, "_q4op", False):
            continue

        def make(fn, label):
            def w(*a, **k):
                cur = _OP_SPAN["in"]
                if cur is None:
                    return fn(*a, **k)
                spans = getattr(_TIMING, "spans", None)
                if spans is None:
                    return fn(*a, **k)
                t0 = _NS()
                try:
                    return fn(*a, **k)
                finally:
                    spans.append(("op_%s" % label, None, None, _NS() - t0, t0))
            w._q4op = True
            return w
        try:
            setattr(_torch, name, make(orig, name))
        except Exception:
            _err("op_span")
    _OP_SPAN["patched"] = True


def mark(label, t0_ns):
    """Append a host span measured from an external checkpoint."""
    spans = getattr(_TIMING, "spans", None)
    if spans is None:
        return
    spans.append((label, None, None, _NS() - t0_ns, t0_ns))


_TSPAN = {"patched": False}


def _install_tensor_span():
    if _TSPAN["patched"]:
        return
    import torch as _torch

    names = ("item", "copy_", "fill_", "zero_", "clamp_", "index_fill_", "to",
             "sum", "max", "any", "squeeze", "unsqueeze", "contiguous",
             "numel", "dim", "view", "reshape", "flatten", "tolist", "numpy")
    for name in names:
        orig = getattr(_torch.Tensor, name, None)
        if not callable(orig) or getattr(orig, "_q4t", False):
            continue

        def make(fn, label):
            def w(self, *a, **k):
                cur = _OP_SPAN.get("in")
                if cur is None:
                    return fn(self, *a, **k)
                spans = getattr(_TIMING, "spans", None)
                if spans is None:
                    return fn(self, *a, **k)
                t0 = _NS()
                try:
                    return fn(self, *a, **k)
                finally:
                    spans.append(("t_%s" % label, None, None, _NS() - t0, t0))
            w._q4t = True
            return w
        try:
            setattr(_torch.Tensor, name, make(orig, name))
        except Exception:
            _err("tensor_span")
    _TSPAN["patched"] = True


# --------------------------------------------------------------------------- #
# Callsite-tagged blocking calls + global sync probes (Q4_CALLSITE_SPAN=1)
# --------------------------------------------------------------------------- #
_CS = {"patched": False}


def _callsite(depth=2):
    try:
        f = sys._getframe(depth)
        return "%s:%d" % (f.f_code.co_filename.rsplit("/", 1)[-1], f.f_lineno)
    except Exception:
        return "?"


def _install_callsite_span():
    if _CS["patched"]:
        return
    import torch as _t

    targets = (
        ("copy_", True), ("fill_", True), ("to", True), ("clamp_", True),
        ("index_fill_", True), ("item", True), ("cpu", True),
        ("numpy", True), ("tolist", True),
    )
    for meth, gated in targets:
        orig = getattr(_t.Tensor, meth, None)
        if not callable(orig) or getattr(orig, "_q4cs", False):
            continue

        def make(fn, label, need_window):
            def w(*a, **k):
                spans = getattr(_TIMING, "spans", None)
                if spans is None:
                    return fn(*a, **k)
                if need_window and _OP_SPAN.get("in") is None:
                    return fn(*a, **k)
                site = _callsite(2) if need_window else "all"
                t0 = _NS()
                try:
                    return fn(*a, **k)
                finally:
                    try:
                        spans.append(("cs.%s@%s" % (label, site), None, None,
                                      _NS() - t0, t0))
                    except Exception:
                        pass
            w._q4cs = True
            return w
        try:
            setattr(_t.Tensor, meth, make(orig, meth, True))
        except Exception:
            _err("cs_wrap")

    def wrap_global(obj, name, label):
        orig = getattr(obj, name, None)
        if not callable(orig) or getattr(orig, "_q4csg", False):
            return

        def wg(*a, **k):
            spans = getattr(_TIMING, "spans", None)
            if spans is None:
                return orig(*a, **k)
            t0 = _NS()
            try:
                return orig(*a, **k)
            finally:
                try:
                    spans.append((label, None, None, _NS() - t0, t0))
                except Exception:
                    pass
        wg._q4csg = True
        try:
            setattr(obj, name, wg)
        except Exception:
            pass

    wrap_global(_t.cuda, "synchronize", "sync.cuda")
    if hasattr(_t.cuda, "Stream"):
        wrap_global(_t.cuda.Stream, "synchronize", "sync.stream")
    if hasattr(_t.cuda, "Event"):
        wrap_global(_t.cuda.Event, "synchronize", "sync.event")
    try:
        wrap_global(_t.cuda, "empty_cache", "sync.empty_cache")
    except Exception:
        pass
    _CS["patched"] = True


def _install_h2d():
    if _H2D["patched"]:
        return
    cache = {}
    keep = os.environ.get("Q4_H2D_CACHE") == "1"
    record = os.environ.get("Q4_H2D_SPAN") == "1"
    names = ("vllm.v1.attention.backends.short_conv_attn",
             "vllm.v1.attention.backends.gdn_attn",
             "vllm.v1.attention.backends.mamba_attn",
             "vllm.v1.worker.gpu.model_states.mamba_hybrid")
    for modname in names:
        mod = sys.modules.get(modname)
        if mod is None:
            continue
        tag = modname.rsplit(".", 1)[-1]
        orig = getattr(mod, "async_tensor_h2d", None)
        if callable(orig) and not getattr(orig, "_q4h2d", False):
            def make_h2d(fn, t):
                def w(data, device=None, dtype=None, out=None):
                    spans = getattr(_TIMING, "spans", None)
                    if out is not None or spans is None:
                        return fn(data, device, dtype, out)
                    if keep:
                        key = _h2d_key(data, device)
                        if key is not None:
                            hit = cache.get(key)
                            if hit is not None:
                                if record:
                                    spans.append(("%s.h2d_hit" % t, None, None, 0, _NS()))
                                return hit
                    t0 = _NS()
                    r = fn(data, device, dtype, out)
                    dt = _NS() - t0
                    if record:
                        spans.append(("%s.h2d" % t, None, None, dt, t0))
                    if keep and key is not None and len(cache) < 512:
                        cache[key] = r
                    return r
                w._q4h2d = True
                return w
            try:
                setattr(mod, "async_tensor_h2d", make_h2d(orig, tag))
            except Exception:
                _err("h2d_wrap")
        gather = getattr(mod, "mamba_get_block_table_tensor", None)
        if callable(gather) and not getattr(gather, "_q4h2d", False):
            def make_bt(fn, t):
                def wg(*a, **k):
                    spans = getattr(_TIMING, "spans", None)
                    t0 = _NS()
                    try:
                        return fn(*a, **k)
                    finally:
                        if record and spans is not None:
                            spans.append(("%s.blocktable" % t, None, None, _NS() - t0, t0))
                wg._q4h2d = True
                return wg
            try:
                setattr(mod, "mamba_get_block_table_tensor", make_bt(gather, tag))
            except Exception:
                _err("bt_wrap")
    _H2D["patched"] = True


def _instrument(runner, runner_module=None):
    # Wrap the graph managers themselves, never a function inside a capture.
    # Replays in an eager fallback are absent, not measured as zero.
    def wrap(obj, name, label, *, device=True):
        original = getattr(obj, name, None)
        if not callable(original) or getattr(original, "_q4_timed", False):
            return

        def timed(*args, **kwargs):
            spans = getattr(_TIMING, "spans", None)
            if spans is None:
                return original(*args, **kwargs)
            start = _stamp() if device else None
            t0 = _NS()
            try:
                return original(*args, **kwargs)
            finally:
                elapsed_ns = _NS() - t0
                end = _stamp() if device else None
                spans.append((label, start, end, elapsed_ns, t0))

        timed._q4_timed = True
        try:
            setattr(obj, name, timed)
        except (AttributeError, TypeError):
            _status("unavailable", label=label)

    draft = getattr(runner, "speculator", None)
    wrap(getattr(runner, "cudagraph_manager", None), "run_fullgraph", "target")
    wrap(getattr(runner, "model", None), "compute_logits", "head")
    wrap(runner, "sample", "verify")
    wrap(runner, "postprocess_sampled", "commit")
    wrap(draft, "_build_uniform_attn_metadata", "draft_metadata")
    wrap(draft, "propose", "propose")
    wrap(getattr(draft, "prefill_cudagraph_manager", None), "run_fullgraph", "draft0")
    wrap(getattr(draft, "decode_cudagraph_manager", None), "run_fullgraph", "draft_next")

    for owner, methods in EXEC_HOST_HOOKS.items():
        if owner == "runner":
            obj = runner
        elif owner == "runner_module":
            obj = runner_module
        else:
            obj = getattr(runner, owner, None)
        for name, label in methods.items():
            wrap(obj, name, label, device=False)
    hybrid_state = sys.modules.get("vllm.v1.worker.gpu.model_states.mamba_hybrid")
    wrap(hybrid_state, "build_attn_metadata", "attn_build", device=False)

    if os.environ.get("Q4_ATTN_SPLIT") == "1":
        try:
            _install_attn_split()
        except Exception:
            _err("attn_split")

    if os.environ.get("Q4_H2D_SPAN") == "1":
        try:
            _install_h2d()
        except Exception:
            _err("h2d")

    if os.environ.get("Q4_OP_SPAN") == "1":
        try:
            _install_op_span()
        except Exception:
            _err("op_span_install")

    if os.environ.get("Q4_TENSOR_SPAN") == "1":
        try:
            _install_tensor_span()
        except Exception:
            _err("tensor_span_install")

    if os.environ.get("Q4_CALLSITE_SPAN") == "1":
        try:
            _install_callsite_span()
        except Exception:
            _err("callsite_span_install")


def _flush_pending(force=False):
    # Nonblocking polling on the request path. Only shutdown may wait.
    ready = []
    with _LOCK:
        pending = _STATE["pending"]
        if not force and len(pending) < _STATE["flush_every"]:
            return
        for p in pending:
            events = [v for k, v in p.items() if k.endswith("_ev") and v is not None]
            events.extend(ev for sp in p["spans"] for ev in (sp[1], sp[2])
                          if ev is not None)
            if not force and not all(ev.query() for ev in events):
                break
            if force:
                for ev in events:
                    ev.synchronize()
            ready.append(p)
        del pending[:len(ready)]

    out = []
    for p in ready:
        rec = {k: v for k, v in p.items() if not k.endswith("_ev") and k != "spans"}
        rec["phase"] = "step"
        for label, start, end in (
            ("exec", "exec_start", "exec_end"),
            ("sample", "sample_start", "sample_end"),
            ("handoff", "exec_end", "sample_start"),
            ("step", "exec_start", "sample_end"),
            ("between_steps", "previous_end", "exec_start"),
        ):
            rec[label + "_gpu_ms"] = _event_ms(p.get(start + "_ev"), p.get(end + "_ev"))
        for span in p["spans"]:
            label, start, end = span[0], span[1], span[2]
            host_ns = span[3] if len(span) > 3 else 0
            counted = False
            if host_ns:
                hk = label + "_host_ms"
                rec[hk] = rec.get(hk, 0.0) + host_ns / 1e6
                counted = True
            ms = _event_ms(start, end)
            if ms is not None:
                key = label + "_gpu_ms"
                rec[key] = rec.get(key, 0.0) + ms
                counted = True
            if counted:
                rec[label + "_calls"] = rec.get(label + "_calls", 0) + 1
        if rec.get("target_calls"):
            rec["full_cg"] = True
        out.append(rec)
        _write("step", rec)
    return out


def _maybe_profiler_exit(sample_result=None):
    prof = _STATE.get("prof")
    if prof is None:
        return
    try:
        prof.__exit__(None, None, None)
        fn = os.path.join(DIR, f"mtp_step_trace_{_role()}_pid{os.getpid()}.json")
        prof.export_chrome_trace(fn)
        _status("profiler_exported", path=fn)
    except Exception:
        _err("profiler_exit")
    finally:
        _STATE["prof"] = None
        _STATE["prof_done"] = True
        try:
            if os.path.exists(PROF_MARKER):
                os.remove(PROF_MARKER)
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# GPUModelRunner patches
# --------------------------------------------------------------------------- #
def _patch_runner(mod):
    global _PATCHED_RUNNER
    if _PATCHED_RUNNER:
        return True
    cls = getattr(mod, "GPUModelRunner", None)
    if cls is None:
        return False

    orig_exec = cls.execute_model
    orig_sample = cls.sample_tokens

    def execute_wrapped(self, *a, **k):
        if not recording():
            return orig_exec(self, *a, **k)

        scheduler_output = a[0] if a else k.get("scheduler_output")
        m_sched = _sched_m(scheduler_output)
        if isinstance(m_sched, int) and 1 <= m_sched <= 8:
            _STATE["decode_seen"] += 1
        seq = _STATE["decode_seen"]

        # One complete execute+sample step trace after warmup. Start before
        # execute so the target graph replay is included; exit in sample().
        if (not _STATE["prof_done"] and profiling_armed()
                and _STATE["prof"] is None
                and _STATE["decode_seen"] >= 12
                and m_sched == 3
                and not getattr(scheduler_output, "scheduled_new_reqs", None)
                and getattr(scheduler_output, "scheduled_spec_decode_tokens", None)):
            try:
                from torch.profiler import profile, ProfilerActivity
                acts = [ProfilerActivity.CPU]
                if hasattr(ProfilerActivity, "CUDA"):
                    acts.append(ProfilerActivity.CUDA)
                p = profile(activities=acts, record_shapes=False,
                            with_stack=False)
                p.__enter__()
                _STATE["prof"] = p
                _STATE["prof_started_seq"] = seq
                _status("profiler_start", seq=seq, m=m_sched)
            except Exception:
                _STATE["prof"] = None
                _err("profiler_start")

        try:
            _instrument(self, mod)
        except Exception:
            _err("instrument")
        previous_spans = getattr(_TIMING, "spans", None)
        spans = []
        _TIMING.spans = spans
        es = _stamp()
        m0 = _NS()
        try:
            out = orig_exec(self, *a, **k)
            return out
        finally:
            host_ns = _NS() - m0
            _TIMING.spans = previous_spans
            ee = _stamp()
            full, bm, reqs = _full_flag(mod)
            ib_m, ib_reqs = _batch_from_state(self)
            m = ib_m or bm or m_sched
            reqs = ib_reqs or reqs
            rec = {
                "phase": "execute",
                "seq": seq,
                "m": m,
                "m_sched": m_sched,
                "reqs": reqs,
                "full_cg": full,
                "exec_host_us": host_ns / 1e3,
                # Keep absolute times private to this process. These
                # intervals are relative to execute entry and exclude sample.
                "exec_host_intervals_ns": [
                    [name, begin - m0, begin - m0 + elapsed]
                    for name, _, _, elapsed, begin in spans
                ],
                "spans": spans,
                "exec_start_ev": es,
                "previous_end_ev": _STATE.get("last_sample_end"),
                "exec_begin_ns": m0,
                "exec_end_ev": ee,
            }
            with _LOCK:
                # Bound diagnostics even if the driver stops reporting readiness.
                if len(_STATE["pending"]) >= 128:
                    _STATE["pending"].pop(0)
                _STATE["pending"].append(rec)

    def sample_wrapped(self, *a, **k):
        if not recording():
            return orig_sample(self, *a, **k)

        ib_m, ib_reqs = _batch_from_state(self)
        previous_spans = getattr(_TIMING, "spans", None)
        spans = []
        _TIMING.spans = spans
        ss = _stamp()
        t0 = _NS()
        try:
            out = orig_sample(self, *a, **k)
            return out
        finally:
            host_ns = _NS() - t0
            _TIMING.spans = previous_spans
            se = _stamp()
            _STATE["last_sample_end"] = se
            seq = None
            m = ib_m
            reqs = ib_reqs
            with _LOCK:
                if _STATE["pending"]:
                    p = _STATE["pending"][-1]
                    # Pair only when sample M matches or execute had no M.
                    if m is None or p.get("m") in (None, m):
                        p["spans"].extend(spans)
                        p["sample_host_us"] = host_ns / 1e3
                        p["sample_begin_ns"] = t0
                        p["sample_end_ns"] = t0 + host_ns
                        p["sample_start_ev"] = ss
                        p["sample_end_ev"] = se
                        seq = p.get("seq")
                        p["m_sample"] = m
                        if reqs is not None:
                            p["reqs_sample"] = reqs
            try:
                _flush_pending(False)
            except Exception:
                _err("flush")
            if _STATE.get("prof") is not None:
                _maybe_profiler_exit()

    cls.execute_model = execute_wrapped
    cls.sample_tokens = sample_wrapped
    _PATCHED_RUNNER = True
    _status("runner_patched")
    atexit.register(lambda: _flush_pending(True))
    return True


# --------------------------------------------------------------------------- #
# Eager/prefill model-level ledger (not used by FULL graph decode replay)
# --------------------------------------------------------------------------- #
def _patch_model(mod):
    global _PATCHED_MODEL
    if _PATCHED_MODEL:
        return True
    Decoder = getattr(mod, "Qwen4ExpDecoderLayer", None)
    Backbone = getattr(mod, "Qwen4ExpModel", None)
    if Decoder is None or Backbone is None:
        return False

    def wrap_child(module, attr, bucket):
        m = getattr(module, attr, None)
        if m is None or getattr(m, "_q4led", False):
            return
        orig = m.forward

        def w(*a, **k):
            rec = getattr(_LOCAL, "rec", None)
            if rec is None:
                return orig(*a, **k)
            t0 = _NS()
            try:
                return orig(*a, **k)
            finally:
                dt = _NS() - t0
                rec[bucket] = rec.get(bucket, 0) + dt
                bn = bucket + "_n"
                rec[bn] = rec.get(bn, 0) + 1
        m.forward = w
        try:
            m._q4led = True
        except Exception:
            pass

    _LOCAL = threading.local()
    orig_init = Decoder.__init__

    def init_w(self, *a, **k):
        orig_init(self, *a, **k)
        try:
            wrap_child(self, "ple", "ple_ns")
            wrap_child(self, "attn_hyper_connection", "hc_attn_ns")
            wrap_child(self, "mlp_hyper_connection", "hc_mlp_ns")
            if getattr(self, "linear_attn", None) is not None:
                wrap_child(self, "linear_attn", "gdn_ns")
            if getattr(self, "self_attn", None) is not None:
                b = "qsa_ns" if "QSA" in type(self.self_attn).__name__ else "attn_ns"
                wrap_child(self, "self_attn", b)
            wrap_child(self, "mlp", "moe_ns")
        except Exception:
            pass

    Decoder.__init__ = init_w
    orig_fwd = Backbone.forward

    def fwd_w(self, *a, **k):
        if not recording():
            return orig_fwd(self, *a, **k)
        rec = {"pid": os.getpid(), "m_rows": None}
        try:
            import torch
            for x in list(a) + list(k.values()):
                if isinstance(x, torch.Tensor) and x.dim() >= 1:
                    rec["m_rows"] = int(x.shape[0])
                    break
        except Exception:
            pass
        _LOCAL.rec = rec
        t0 = _NS()
        try:
            return orig_fwd(self, *a, **k)
        finally:
            rec["wall_ns"] = _NS() - t0
            for b in ("ple_ns", "hc_attn_ns", "hc_mlp_ns", "gdn_ns",
                      "qsa_ns", "attn_ns", "moe_ns"):
                rec[b] = rec.get(b, 0)
            _write("eager_model", rec)
            _LOCAL.rec = None

    Backbone.forward = fwd_w
    _PATCHED_MODEL = True
    return True


# --------------------------------------------------------------------------- #
# import hook
# --------------------------------------------------------------------------- #
def _try_all():
    ok_r = ok_m = False
    try:
        mr = sys.modules.get(TARGET_RUNNER)
        if mr is not None:
            ok_r = _patch_runner(mr)
    except Exception:
        _err("patch_runner")
    try:
        mm = sys.modules.get(TARGET_MODEL)
        if mm is not None:
            ok_m = _patch_model(mm)
    except Exception:
        _err("patch_model")
    return ok_r and ok_m


def install():
    if not enabled():
        return
    _status("import", runner_in=TARGET_RUNNER in sys.modules,
            model_in=TARGET_MODEL in sys.modules,
            record=recording(), prof=profiling_armed())
    if _try_all():
        return
    import builtins
    orig_import = builtins.__import__

    def hook(name, *a, **k):
        m = orig_import(name, *a, **k)
        try:
            if name in (TARGET_RUNNER, TARGET_MODEL):
                _try_all()
        except Exception:
            _err("import_hook")
        return m

    builtins.__import__ = hook


install()
