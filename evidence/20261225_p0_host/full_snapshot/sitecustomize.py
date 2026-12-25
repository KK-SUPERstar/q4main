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

# q4migrate: prevent fork-inherited tempfile.mktemp() collisions between TP workers
try:
    import os as _q4m_os, tempfile as _q4m_tf
    if not getattr(_q4m_tf, "_q4_pid_prefix", False):
        _q4m_orig_mktemp = _q4m_tf.mktemp
        def _q4m_mktemp(prefix="tmp", suffix="", dir=None):
            return _q4m_orig_mktemp(prefix=f"{prefix}_p{_q4m_os.getpid()}_", suffix=suffix, dir=dir)
        _q4m_tf.mktemp = _q4m_mktemp
        _q4m_tf._q4_pid_prefix = True
except Exception:
    pass

if os.environ.get("Q4_TRACE_CLANG") == "1":
    try:
        import subprocess as _q4tc_sp, json as _q4tc_json, time as _q4tc_time
        if not getattr(_q4tc_sp, "_q4_trace_installed", False):
            _q4tc_orig_run = _q4tc_sp.run
            def _q4tc_run(*a, **kw):
                p = _q4tc_orig_run(*a, **kw)
                try:
                    cmd = a[0] if a else kw.get("args")
                    if isinstance(cmd, (list, tuple)) and "-S" in cmd and any("clang" in str(x) for x in cmd):
                        with open("/tmp/q4_clang_calls.log", "a") as f:
                            f.write(_q4tc_json.dumps({"t": _q4tc_time.time(), "pid": os.getpid(), "cmd": [str(x) for x in cmd], "rc": p.returncode, "out": (p.stdout or "")[:2000], "err": (p.stderr or "")[:4000]}, ensure_ascii=False) + "\n")
                except Exception:
                    pass
                return p
            _q4tc_sp.run = _q4tc_run
            _q4tc_sp._q4_trace_installed = True
    except Exception:
        pass

if os.environ.get("Q4_LOG_KEY") == "1":
    try:
        import hashlib as _q4hk
        if not getattr(_q4hk, "_q4_key_logged", False):
            _q4hk_orig = _q4hk.sha256
            def _q4hk_sha256(data=b"", *a, **kw):
                try:
                    if isinstance(data, (bytes, bytearray)):
                        s = data.decode("utf-8", "ignore")
                        if "clang version" in s and "GPUTarget" in s:
                            with open("/tmp/q4_triton_key.log", "a") as f:
                                f.write(s + "\n===END===\n")
                except Exception:
                    pass
                return _q4hk_orig(data, *a, **kw)
            _q4hk.sha256 = _q4hk_sha256
            _q4hk._q4_key_logged = True
    except Exception:
        pass
