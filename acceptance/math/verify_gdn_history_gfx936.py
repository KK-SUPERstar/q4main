"""Check Q/K history and recurrence on the real gfx936 library."""
import sys
import ctypes
import math
from pathlib import Path

import torch
import torch.nn.functional as F


def reference(qkv, history, weight, bias, a, b, alpha, dt, state, hk, hv):
    history = history.float().clone()
    state = state.clone()
    result = []
    for i, row in enumerate(qkv.float()):
        window = torch.cat((history, row[:, None]), dim=1)
        conv = F.silu((window * weight.float()).sum(dim=1) + bias.float())
        q, k, v = conv.split((hk * 128, hk * 128, hv * 128))
        q = q.view(hk, 128).repeat_interleave(hv // hk, dim=0)
        k = k.view(hk, 128).repeat_interleave(hv // hk, dim=0)
        q = q * torch.rsqrt(q.square().sum(dim=1, keepdim=True) + 1e-6) / math.sqrt(128)
        k = k * torch.rsqrt(k.square().sum(dim=1, keepdim=True) + 1e-6)
        v = v.view(hv, 128)
        decay = torch.exp(-alpha.exp() * F.softplus(a[i].float() + dt, threshold=20.0))
        state *= decay[:, None, None]
        delta = (v - (state @ k.unsqueeze(-1)).squeeze(-1)) * b[i].float().sigmoid()[:, None]
        state += delta.unsqueeze(-1) * k.unsqueeze(1)
        result.append((state @ q.unsqueeze(-1)).squeeze(-1))
        history = window[:, 1:]
    return torch.stack(result).to(qkv.dtype), history, state


def run(library, hk, hv, tokens, qdtype, hdtype, replays):
    width = (2 * hk + hv) * 128
    scale = 128 ** -0.5
    qkv = torch.randn(tokens, width).to(qdtype)
    history = (torch.randn(width, 3) / 4).to(hdtype)
    weight = (torch.randn(width, 4) / 3).to(qdtype)
    bias = (torch.randn(width) / 10).to(qdtype)
    a, b = (torch.randn(tokens, hv).to(qdtype) for _ in range(2))
    alpha, dt = torch.randn(hv) / 6, torch.randn(hv) / 5
    state = torch.randn(hv, 128, 128) / 40
    out = torch.empty(tokens, hv, 128, dtype=qdtype, device="cuda")
    s, q, h, w, cb, g, beta, al, td = (
        t.cuda() for t in (state, qkv, history, weight, bias, a, b, alpha, dt)
    )
    suffix = "ff" if qdtype == torch.float32 else ("bb" if hdtype == qdtype else "bf")
    fn = getattr(library, f"q4_gdn_conv_scan_{suffix}")
    fn.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int] * 5 + [
        ctypes.c_float, ctypes.c_void_p
    ]
    fn.restype = ctypes.c_int

    def launch():
        rc = fn(*(t.data_ptr() for t in (s, q, h, w, cb, g, beta, al, td, out)),
                tokens, hv, hk, 128, width, scale, torch.cuda.current_stream().cuda_stream)
        assert rc == 0, rc

    if replays > 1:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch()
        base = history
        for index in range(replays):
            graph.replay()
            expected, base, state = reference(qkv, base, weight, bias, a, b, alpha, dt,
                                              state, hk, hv)
            torch.cuda.synchronize()
            assert torch.equal(h.cpu(), base.to(hdtype)), index
            assert torch.allclose(s.cpu(), state, atol=2e-6, rtol=2e-5), index
    else:
        launch()
        expected, base, state = reference(qkv, history, weight, bias, a, b, alpha, dt,
                                          state, hk, hv)
        torch.cuda.synchronize()
        assert torch.equal(h.cpu(), base.to(hdtype))
        assert torch.allclose(s.cpu(), state, atol=2e-6, rtol=2e-5)
    got = out.cpu()
    max_error = (got.float() - expected.float()).abs().max().item()
    assert torch.allclose(got.float(), expected.float(),
                          atol=2e-5 if suffix == "ff" else 1e-3,
                          rtol=2e-5 if suffix == "ff" else 8e-3)
    print(f"{suffix} Hk={hk} HV={hv} T={tokens} replays={replays} "
          f"qk_exact={2*hk*128}/{2*hk*128} v_exact={hv*128}/{hv*128} "
          f"output_max_abs={max_error:.3g}", flush=True)


def main():
    torch.set_num_threads(2)
    torch.manual_seed(331)
    library = ctypes.CDLL(str(Path(sys.argv[1]).resolve(strict=True)))
    for case in ((8, 16, 1, torch.bfloat16, torch.bfloat16, 4),
                 (8, 16, 2, torch.bfloat16, torch.float32, 1),
                 (8, 16, 3, torch.float32, torch.float32, 1),
                 (8, 16, 5, torch.bfloat16, torch.bfloat16, 1),
                 (8, 8, 1, torch.float32, torch.float32, 4)):
        run(library, *case)
    print("PASS", flush=True)


if __name__ == "__main__":
    main()
