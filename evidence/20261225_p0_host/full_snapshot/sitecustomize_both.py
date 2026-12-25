"""Auto-loaded by Python's site machinery when on sys.path.

Rank-agnostic thread-pool env caps ONLY when an explicit diagnostic override
`Q4_THREADS_PER_WORKER=<n>` is set (not default; runJ showed OMP=16 has no
net gain and does not reduce the ~99 worker threads). Default: no-op.

All NUMA/CPU-affinity detection, binding and verification is a runtime
capability done in `WorkerProc.__init__` via `q4_runtime_numa.apply_worker_runtime_policy`,
where `local_rank` is an authoritative argument.
"""
import os


def _set_thread_env():
    n = os.environ.get("Q4_THREADS_PER_WORKER", "").strip()
    if not (n.isdigit() and int(n) > 0):
        return
    os.environ.setdefault("OMP_NUM_THREADS", n)
    os.environ.setdefault("MKL_NUM_THREADS", n)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", n)
    os.environ.setdefault("TORCH_NUM_THREADS", n)


_set_thread_env()

if os.environ.get("Q4_ATTN_FAST") == "1":
    try:
        import q4_attn_fast as _q4af
        _q4af.install()
    except Exception:
        pass

if os.environ.get("Q4_HOST_FAST") == "1" or os.environ.get("Q4_EMB_FULL") == "1":
    try:
        import q4_host_fast as _q4hf
        _q4hf.install()
    except Exception:
        pass

if os.environ.get("Q4_META_FAST", "1") != "0":
    try:
        import q4_meta_fast as _q4mf
        _q4mf.install()
    except Exception:
        pass

if os.environ.get("Q4_INPUT_FAST", "1") != "0":
    try:
        import q4_input_fast as _q4if
        _q4if.install()
    except Exception:
        pass

if os.environ.get("Q4_HEAD_FAST") == "1":
    try:
        import q4_head_fast as _q4hd
        _q4hd.install()
    except Exception:
        pass

try:
    import os as _os_g
    if _os_g.environ.get("Q4_GDN_EMPTY", "0") == "1":
        import q4_gdn_fast as _q4g
        _q4g.install()
except Exception:
    pass

try:
    import q4_moe_tune as _q4mt
    _q4mt.install()
except Exception:
    pass
