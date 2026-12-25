"""Isolated HIP calls for the fixed TP2 BF16 geometry. No host slot reads."""
import ctypes as c
import os
import torch

P = c.c_void_p
I = c.c_int
class _Params(c.Structure):
    _fields_ = ([(k, P) for k in "x w a b log_a dt conv ssm out slots accepted cu".split()]
                + [(k, c.c_int64) for k in "xs cs cd ct ss ast bst".split()]
                + [(k, I) for k in "nc ns dt_fp32 conv_fp32".split()])


HC = os.getenv("Q4_HC_NT") == "1"
HC_DOWN = os.getenv("Q4_HC_DOWN") == "1"
GDN = os.getenv("Q4_GDN_SPEC3") == "1"
if HC or HC_DOWN or GDN:
    lib = c.CDLL(os.environ["Q4_SINGLE100_SO"])
    if lib.q4_single100_abi() != 1 or lib.q4_params_bytes() != c.sizeof(_Params):
        raise RuntimeError("incompatible q4_single100 ABI")
    if HC_DOWN:
        lib.q4_hc_down.argtypes = [P, P, P, P, P, I, I, P]
        lib.q4_hc_down.restype = I
    lib.q4_hc_up_nt.argtypes = [P, P, P, P, I, I, P]
    lib.q4_gdn_spec3.argtypes = [c.POINTER(_Params), P]
    lib.q4_hc_up_nt.restype = lib.q4_gdn_spec3.restype = I

_seen = set()


def _hit(name):
    if name not in _seen:
        _seen.add(name)
        print("[single100] dispatched", name, "pid", os.getpid(), flush=True)


def hc_down(x, proj):
    # Read these buffers from the same unquantized GEMV method that the
    # normal projection uses. Honor the original runtime dispatch switches.
    method = proj.quant_method
    w = proj.weight
    scratch = getattr(method, "_scratch", None)
    counters = getattr(method, "_counters", None)
    if (not x.is_cuda or x.ndim != 2 or x.shape[1] != 8192
            or not 1 <= x.shape[0] <= 3 or w.shape not in ((256, 8192), (272, 8192))
            or x.device != w.device or x.dtype != w.dtype or x.dtype != torch.bfloat16
            or not x.is_contiguous() or not w.is_contiguous()
            or not getattr(method, "_enabled", False) or getattr(method, "_split", 0) < 2
            or scratch is None or counters is None
            or os.getenv("Q4_GEMV_SPLITK_FUSED", "1") == "0"
            or os.getenv("Q4_GEMV_SPLITK_CG", "1") == "0"):
        return None
    from vllm import envs
    if envs.VLLM_BATCH_INVARIANT:
        return None
    rows, cols = x.shape[0], w.shape[0]
    out = x.new_empty((rows, cols))
    rc = lib.q4_hc_down(x.data_ptr(), w.data_ptr(), out.data_ptr(),
                       scratch.data_ptr(), counters.data_ptr(), rows, cols,
                       torch.cuda.current_stream(x.device).cuda_stream)
    if rc:
        raise RuntimeError(f"HC down launch failed ({rc})")
    _hit(f"hc_down_m{rows}")
    return out


def hc_up(lora, proj, xn):
    if not HC or lora.ndim != 2 or not lora.is_cuda:
        return None
    w = proj.weight
    m = lora.shape[0]
    if not (1 <= m <= 3 and lora.shape[1] == 256 and xn.shape == (m, 8192)
            and w.shape == (8192, 256) and getattr(proj, "bias", None) is None
            and w.dtype == xn.dtype == lora.dtype == torch.bfloat16
            and w.device == xn.device == lora.device
            and w.is_contiguous() and xn.is_contiguous()
            and lora.stride(1) == 1 and lora.stride(0) in (256, 272)
            and not (lora.data_ptr() % 16 or w.data_ptr() % 16)):
        return None
    out = xn.new_empty((m, 2048))
    rc = lib.q4_hc_up_nt(lora.data_ptr(), w.data_ptr(), xn.data_ptr(),
                         out.data_ptr(), m, lora.stride(0),
                         torch.cuda.current_stream(xn.device).cuda_stream)
    if rc:
        raise RuntimeError(f"HC launch failed ({rc})")
    _hit(f"hc_nt_m{m}")
    return out


def spec3(x, w, a, b, log_a, dt, conv, ssm, out, slots, accepted, cu, bias, activation):
    # Guard before launch. Never retry a stateful operation after a HIP error.
    args = (x, w, a, b, log_a, dt, conv, ssm, out, slots, accepted, cu)
    if (not GDN or bias is not None or activation not in ("silu", "swish")
            or not x.is_cuda or any(t is None or t.device != x.device for t in args)):
        return False
    if not (x.shape == (3, 4096) and w.shape == (4096, 4) and w.is_contiguous()
            and a.shape == b.shape == (3, 16)
            and log_a.shape == dt.shape == (16,) and log_a.dtype == torch.float32
            and dt.dtype in (torch.float32, torch.bfloat16)
            and log_a.is_contiguous() and dt.is_contiguous()
            and x.dtype == w.dtype == a.dtype == b.dtype == out.dtype == torch.bfloat16
            and x.stride(1) == a.stride(1) == b.stride(1) == 1
            and conv.ndim == 3 and conv.shape[1:] == (4096, 5)
            and conv.stride()[1:] in ((1, 4096), (5, 1)) and conv.stride(0) >= 20480
            and conv.dtype in (torch.float32, torch.bfloat16)
            and ssm.ndim == 4 and ssm.shape[1:] == (16, 128, 128)
            and ssm.stride()[1:] == (16384, 128, 1) and ssm.stride(0) >= 262144
            and ssm.dtype == torch.float32 and out.shape == (3, 16, 128)
            and out.is_contiguous() and slots.shape == (1, 3) and slots.stride(1) == 1
            and slots.dtype == accepted.dtype == cu.dtype == torch.int32
            and accepted.numel() == 1 and cu.numel() >= 2 and cu.is_contiguous()):
        return False
    params = _Params(*(t.data_ptr() for t in args), x.stride(0), *conv.stride(),
                     ssm.stride(0), a.stride(0), b.stride(0), conv.shape[0],
                     ssm.shape[0], dt.dtype == torch.float32, conv.dtype == torch.float32)
    rc = lib.q4_gdn_spec3(c.byref(params), torch.cuda.current_stream(x.device).cuda_stream)
    if rc:
        raise RuntimeError(f"GDN launch failed ({rc}); abort without retry")
    _hit("gdn_spec3")
    return True
