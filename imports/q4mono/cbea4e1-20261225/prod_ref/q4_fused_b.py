"""Q4_FUSED_B: model-specific fused kernels for Qwen4 BF16 decode on gfx936.

Two fusions (each replaces a chain of small per-layer kernels in the 40-layer
MoE blocks):

  1) shared-expert gate:  ReplicatedLinear(hidden->1) + sigmoid + broadcast mul
     is replaced by one kernel `q4_fb_shared_gate` (in-place out *= sigmoid(x.w)).
     Original chain per layer: gemv(N=1, 2048) + sigmoid + mul  (~15.4 us).

  2) router top-k softmax:  FlagGems `topk_gating_softmax` (softmax over E,
     iterative top-k argmax, renormalize) + optional `masked_fill(is_padding)`
     is replaced by one warp-per-row kernel `q4_fb_router_topk` that also
     writes token_expert_indices (source_rows) like the FlagGems kernel.
     Original chain per layer: topk_gating_softmax + masked_fill (~15.4 us).

Guard rails (fall back to the original path otherwise):
  * env Q4_FUSED_B=1 must be set (checked at install time and per call);
  * router: scoring_func == "softmax", contiguous 2D logits bf16/fp32,
    E <= 256, M <= 64, topk <= 16, indices dtype int32, cuda device;
  * shared gate: hidden==2048, M<=16, bf16 contiguous x / weight / out, cuda.
Installed lazily via a meta_path hook so sitecustomize does not import torch.
"""
import os
import sys
import traceback

_ROUTER = "vllm_fl.ops.fused_moe.router"
_QWEN2MOE = "vllm.model_executor.models.qwen2_moe"
_MARK = "_q4fb_patched"
_LIB = [None]
_LOGGED = [False, False]


def _load_lib():
    if _LIB[0] is not None:
        return _LIB[0]
    import ctypes

    path = os.environ.get("Q4_FUSEDB_SO") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "libq4fusedb.so"
    )
    if not os.path.exists(path):
        sys.stderr.write("[q4fb] lib missing: %s\n" % path)
        return None
    L = ctypes.CDLL(path)
    P = ctypes.c_void_p
    L.q4_fb_shared_gate.argtypes = [P, P, P, ctypes.c_int, ctypes.c_int, P]
    L.q4_fb_shared_gate.restype = ctypes.c_int
    L.q4_fb_router_topk.argtypes = [P, P, P, P, P, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_int, ctypes.c_int, ctypes.c_int, P]
    L.q4_fb_router_topk.restype = ctypes.c_int
    _LIB[0] = L
    return L


def _patch_router(mod):
    import torch

    orig = getattr(mod, "fused_topk", None)
    if orig is None or getattr(orig, _MARK, False):
        return
    get_pad = getattr(mod, "_get_padding_mask", None)

    def fused_topk(hidden_states, gating_output, topk, renormalize,
                   indices_type=None, scoring_func="softmax"):
        L = _LIB[0]
        try:
            if (L is not None and scoring_func == "softmax"
                    and gating_output.is_cuda and gating_output.dim() == 2
                    and gating_output.is_contiguous() and gating_output.size(0) <= 64
                    and 0 < gating_output.size(1) <= 256 and 0 < topk <= 16
                    and indices_type in (None, torch.int32)):
                M, E = gating_output.shape
                pad = get_pad(M) if get_pad is not None else None
                pad_ptr = None
                pad_ok = True
                if pad is not None:
                    if (not pad.is_cuda) or (not pad.is_contiguous()) or pad.dtype not in (torch.bool, torch.uint8):
                        pad_ok = False
                    else:
                        pad_ptr = pad.data_ptr()
                dt = None
                if gating_output.dtype == torch.bfloat16:
                    dt = 0
                elif gating_output.dtype == torch.float32:
                    dt = 1
                if pad_ok and dt is not None and hidden_states.size(0) == M:
                    dev = hidden_states.device
                    topk_weights = torch.empty(M, topk, dtype=torch.float32, device=dev)
                    topk_ids = torch.empty(M, topk, dtype=torch.int32, device=dev)
                    tok_idx = torch.empty(M, topk, dtype=torch.int32, device=dev)
                    st = ctypes_void(torch.cuda.current_stream().cuda_stream)
                    rc = L.q4_fb_router_topk(
                        gating_output.data_ptr(), topk_weights.data_ptr(),
                        topk_ids.data_ptr(), tok_idx.data_ptr(), pad_ptr,
                        M, E, topk, 1 if renormalize else 0, dt, st)
                    if rc == 0:
                        if not _LOGGED[0]:
                            _LOGGED[0] = True
                            sys.stderr.write("[q4fb] router_topk active M=%d E=%d k=%d pad=%s\n" % (M, E, topk, pad is not None))
                            sys.stderr.flush()
                        return topk_weights, topk_ids, tok_idx
                    sys.stderr.write("[q4fb] router kernel rc=%d fallback\n" % rc)
        except Exception:
            sys.stderr.write("[q4fb] router guard error\n" + traceback.format_exc())
        return orig(hidden_states, gating_output, topk, renormalize,
                    indices_type=indices_type, scoring_func=scoring_func)

    fused_topk._q4fb_patched = True
    mod.fused_topk = fused_topk
    sys.stderr.write("[q4fb] patched %s.fused_topk\n" % mod.__name__)
    sys.stderr.flush()


def _patch_mlp(mod):
    import torch

    cls = getattr(mod, "Qwen2MoeMLP", None)
    if cls is None or getattr(cls, _MARK, False):
        return
    orig_fwd = cls.forward

    def forward(self, x):
        L = _LIB[0]
        eg = self.expert_gate
        if L is not None and eg is not None:
            gate_up, _ = self.gate_up_proj(x)
            out = self.act_fn(gate_up)
            out, _ = self.down_proj(out)
            w = eg.weight
            if (x.is_cuda and out.is_cuda and x.dtype == torch.bfloat16
                    and out.dtype == torch.bfloat16 and w.dtype == torch.bfloat16
                    and x.is_contiguous() and out.is_contiguous() and w.is_contiguous()
                    and x.dim() == 2 and 0 < x.size(0) <= 16 and x.size(1) == 2048
                    and w.dim() == 2 and w.size(0) == 1 and w.size(1) == 2048):
                rc = L.q4_fb_shared_gate(x.data_ptr(), w.data_ptr(), out.data_ptr(),
                                         x.size(0), 2048,
                                         ctypes_void(torch.cuda.current_stream().cuda_stream))
                if rc == 0:
                    if not _LOGGED[1]:
                        _LOGGED[1] = True
                        sys.stderr.write("[q4fb] shared_gate active\n")
                        sys.stderr.flush()
                    return out
                sys.stderr.write("[q4fb] shared_gate rc=%d fallback\n" % rc)
            if eg is not None:
                out = torch.sigmoid(eg(x)[0]) * out
            return out
        return orig_fwd(self, x)

    cls.forward = forward
    cls._q4fb_patched = True
    sys.stderr.write("[q4fb] patched %s.forward\n" % mod.__name__)
    sys.stderr.flush()


def ctypes_void(v):
    import ctypes
    return ctypes.c_void_p(v)


class _Patcher:
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in (_ROUTER, _QWEN2MOE):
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
            try:
                if fullname == _ROUTER:
                    _patch_router(module)
                else:
                    _patch_mlp(module)
            except Exception:
                sys.stderr.write("[q4fb] patch failed\n" + traceback.format_exc())

        try:
            loader.exec_module = exec_module
        except Exception:
            return spec
        return spec


_INSTALLED = False


def install():
    global _INSTALLED
    if _INSTALLED:
        return
    if os.environ.get("Q4_FUSED_B", "0") != "1":
        return
    if _load_lib() is None:
        return
    sys.meta_path.insert(0, _Patcher())
    _INSTALLED = True
    sys.stderr.write("[q4fb] hook installed\n")
    sys.stderr.flush()
