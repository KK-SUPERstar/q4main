"""Q4 lm_head direct-triton fast path (opt-in Q4_HEAD_FAST=1).

Replaces the flag_gems `linear` wrapper for the tied lm_head shard
(N=124160, K=2048, bf16, M<=16) with a direct launch of the same
tl.dot K-loop tiling (BM=16, BN=32, BK=256, warps=4, stages=1).
Numerics are bit-identical to flag_gems linear (verified neq=0 on GPU);
the win is only skipping per-call python/dispatch overhead (~45us/call,
3 calls/step: target logits + 2 draft logits).
"""
import os
import sys
import traceback

_ENABLED = os.environ.get("Q4_HEAD_FAST", "0") == "1"
_LP_NAME = "vllm.model_executor.layers.logits_processor"
_N = 124160
_K = 2048
_LOGGED = False


def _log(msg):
    try:
        sys.stderr.write("[q4headfast] %s\n" % msg)
        sys.stderr.flush()
    except Exception:
        pass


def _build_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def _q4_head_lin_kernel(
        inp_ptr, w_ptr, out_ptr, M, N, K,
        si0, si1, sw0, sw1, so0, so1,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_k = tl.arange(0, BK)
        ip = inp_ptr + (offs_m[:, None] * si0 + offs_k[None, :] * si1)
        wp = w_ptr + (offs_k[:, None] * sw1 + offs_n[None, :] * sw0)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BK)):
            mk = offs_k < (K - k * BK)
            a = tl.load(ip, mask=(offs_m < M)[:, None] & mk[None, :], other=0.0)
            b = tl.load(wp, mask=mk[:, None] & (offs_n < N)[None, :], other=0.0)
            acc += tl.dot(a, b, allow_tf32=False)
            ip += BK * si1
            wp += BK * sw1
        op = out_ptr + offs_m[:, None] * so0 + offs_n[None, :] * so1
        tl.store(op, acc.to(out_ptr.dtype.element_ty),
                 mask=(offs_m < M)[:, None] & (offs_n < N)[None, :])

    return _q4_head_lin_kernel


_kernel = None


def _run(x, w):
    global _kernel, _LOGGED
    import torch
    if _kernel is None:
        _kernel = _build_kernel()
    import triton
    M = x.shape[0]
    out = torch.empty((M, _N), dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(M, 16), triton.cdiv(_N, 32))
    _kernel[grid](
        x, w, out, M, _N, _K,
        x.stride(0), x.stride(1), w.stride(0), w.stride(1),
        out.stride(0), out.stride(1),
        BM=16, BN=32, BK=256, num_warps=4, num_stages=1,
    )
    if not _LOGGED:
        _LOGGED = True
        _log("direct triton lm_head linear active M=%d" % M)
    return out


_DRAFT_CTX = False
_SPLITK = {"lib": None, "scratch": None, "cnt": None, "failed": False}


def _run_splitk(x, w):
    """Draft-only faster lm_head GEMV (libq4gemv_nt_splitk_fused_cg).

    Differs from the flag_gems tl.dot path by <=1 bf16 ulp on ~0.02% logits.
    Used only for draft proposal (get_top_tokens) where greedy verification
    keeps the emitted token sequence invariant.
    """
    global _SPLITK
    import ctypes
    import torch
    st = _SPLITK
    if st["lib"] is None:
        if st["failed"]:
            return None
        try:
            import glob
            cands = []
            for m in list(sys.modules.values()):
                f = getattr(m, "__file__", None)
                if f and "qwen4_exp" in f:
                    d = os.path.dirname(f)
                    cands += glob.glob(os.path.join(d, "**", "libq4gemv_nt_splitk_fused.so"), recursive=True)
                    break
            if not cands:
                import vllm
                vd = list(vllm.__path__)[0]
                cands = glob.glob(os.path.join(vd, "**", "libq4gemv_nt_splitk_fused.so"), recursive=True)
            if not cands:
                st["failed"] = True
                return None
            lib = ctypes.CDLL(cands[0])
            lib.q4_gemv_bf16_nt_splitk_fused_cg.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
            lib.q4_gemv_bf16_nt_splitk_fused_cg.restype = ctypes.c_int
            st["lib"] = lib
            st["scratch"] = torch.empty(16 * _N, dtype=torch.float32, device=x.device)
            st["cnt"] = torch.zeros((_N + 7) // 8, dtype=torch.int32, device=x.device)
        except Exception:
            st["failed"] = True
            _log("splitk init failed\n" + traceback.format_exc())
            return None
    out = torch.empty((x.shape[0], _N), dtype=x.dtype, device=x.device)
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    rc = st["lib"].q4_gemv_bf16_nt_splitk_fused_cg(
        ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(w.data_ptr()),
        ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(st["scratch"].data_ptr()),
        ctypes.c_void_p(st["cnt"].data_ptr()), x.shape[0], _K, _N, stream)
    if rc != 0:
        return None
    return out


def _patch_lp(mod):
    import torch
    cls = getattr(mod, "LogitsProcessor", None)
    if cls is None or getattr(cls, "_q4_head_fast_patched", False):
        return
    orig = cls._apply_head

    def _apply_head(self, lm_head, hidden_states, embedding_bias):
        try:
            if embedding_bias is None and hidden_states.dim() == 2:
                x = hidden_states
                w = getattr(lm_head, "weight", None)
                hd = getattr(self, "head_dtype", None)
                if (
                    x.dtype == torch.bfloat16
                    and x.is_contiguous()
                    and x.shape[1] == _K
                    and 0 < x.shape[0] <= 16
                    and (hd is None or hd == torch.bfloat16)
                    and w is not None
                    and w.dtype == torch.bfloat16
                    and w.is_contiguous()
                    and tuple(w.shape) == (_N, _K)
                ):
                    if _DRAFT_CTX and x.shape[0] == 1:
                        o = _run_splitk(x, w)
                        if o is not None:
                            return o
                    return _run(x, w)
        except Exception:
            _log("head fast path failed; fallback\n" + traceback.format_exc())
        return orig(self, lm_head, hidden_states, embedding_bias)

    cls._apply_head = _apply_head
    orig_top = getattr(cls, "get_top_tokens", None)
    if orig_top is not None:
        def get_top_tokens(self, *args, **kwargs):
            global _DRAFT_CTX
            prev = _DRAFT_CTX
            _DRAFT_CTX = True
            try:
                return orig_top(self, *args, **kwargs)
            finally:
                _DRAFT_CTX = prev
        cls.get_top_tokens = get_top_tokens
    cls._q4_head_fast_patched = True
    _log("LogitsProcessor._apply_head fast path installed")


def _on_import(name, module):
    try:
        if name == _LP_NAME:
            _patch_lp(module)
    except Exception:
        _log("patch failed\n" + traceback.format_exc())


class _PostImportPatcher:
    def find_spec(self, fullname, path=None, target=None):
        if fullname != _LP_NAME:
            return None
        spec = None
        for f in sys.meta_path:
            if f is self:
                continue
            try:
                spec = f.find_spec(fullname, path, target)
            except Exception:
                spec = None
            if spec is not None:
                break
        if spec is None or spec.loader is None:
            return None
        loader = spec.loader
        orig_exec = loader.exec_module

        def exec_module(module):
            orig_exec(module)
            _on_import(fullname, module)

        try:
            loader.exec_module = exec_module
        except Exception:
            return spec
        return spec


_INSTALLED = False


def install():
    global _INSTALLED
    if _INSTALLED or not _ENABLED:
        return
    sys.meta_path.insert(0, _PostImportPatcher())
    _INSTALLED = True
    _log("installed")
