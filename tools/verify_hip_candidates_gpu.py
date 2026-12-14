"""Isolated gfx936 candidate checks. Run on an idle card; no service required."""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


def ptr(t: torch.Tensor) -> int:
    return t.data_ptr()


def stream() -> ctypes.c_void_p:
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)


def compare(got: torch.Tensor, expected: torch.Tensor) -> dict:
    delta = (got.float() - expected.float()).abs()
    return {
        "shape": list(got.shape),
        "bf16_different": int((got != expected).sum().item()),
        "max_abs": float(delta.max().item()),
        "rel_linf": float(delta.max().item() / max(expected.float().abs().max().item(), 1e-6)),
    }


def hc_check(library: Path) -> None:
    lib = ctypes.CDLL(str(library))
    assert lib.q4_hc_candidate_abi_version() == 2
    down = lib.q4_hc_gemv_down_silu
    down.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    down.restype = ctypes.c_int
    up = lib.q4_hc_up_gate_mix
    up.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    up.restype = ctypes.c_int
    torch.manual_seed(123)
    w_down = (torch.randn(272, 8192, device="cuda") / math.sqrt(8192)).to(torch.bfloat16)
    w_up = (torch.randn(8192, 256, device="cuda") / math.sqrt(256)).to(torch.bfloat16)
    wd_t, wu_t = w_down.t().contiguous(), w_up.t().contiguous()
    for m in (1, 2):
        x = torch.randn(m, 8192, device="cuda", dtype=torch.bfloat16)
        down_out = torch.empty(m, 272, device="cuda", dtype=torch.bfloat16)
        ref_d = F.linear(x, w_down)
        lora = ref_d[:, :256].float() / 4
        lora = (lora * torch.sigmoid(lora)).to(torch.bfloat16)
        ref_down = torch.cat((lora, ref_d[:, 256:]), dim=1)
        assert down(ptr(x), ptr(wd_t), ptr(down_out), m, 8192, 272, stream()) == 0
        gate = F.linear(lora, w_up)
        ref_up = (torch.sigmoid(gate.float()) * x.float()).view(m, 4, 2048)
        ref_up = (ref_up.sum(dim=1) / 4).to(torch.bfloat16)
        up_out = torch.empty(m, 2048, device="cuda", dtype=torch.bfloat16)
        lora_contig = lora.contiguous()
        assert up(ptr(lora_contig), ptr(wu_t), ptr(x), ptr(up_out),
                  m, 256, 4, 2048, stream()) == 0
        torch.cuda.synchronize()
        first = up_out.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            rc = up(ptr(lora_contig), ptr(wu_t), ptr(x), ptr(up_out),
                    m, 256, 4, 2048, stream())
            assert rc == 0
        graph.replay()
        torch.cuda.synchronize()
        replay_equal = torch.equal(first, up_out)
        print(json.dumps({"candidate": "hc", "rows": m,
                          "down": compare(down_out, ref_down),
                          "up_mix": compare(up_out, ref_up),
                          "graph_replay_equal": replay_equal}), flush=True)
        assert replay_equal


def moe_check(library: Path) -> None:
    lib = ctypes.CDLL(str(library))
    assert lib.q4_moe_candidate_abi_version() == 2
    up = lib.q4_moe_grouped_bf16_indirect
    down = lib.q4_moe_down_swiglu_h
    for fn in (up, down):
        fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
        fn.restype = ctypes.c_int
    torch.manual_seed(456)
    pool, experts, k, half, n = 16, 8, 2048, 512, 2048
    x = torch.randn(1, k, device="cuda", dtype=torch.bfloat16)
    w13 = (torch.randn(pool, 2 * half, k, device="cuda") / math.sqrt(k)).to(torch.bfloat16)
    w2 = (torch.randn(pool, n, half, device="cuda") / math.sqrt(half)).to(torch.bfloat16)
    ids_cpu = [0, 3, 7, 1, 12, 4, 15, 9]
    ids = torch.tensor(ids_cpu, device="cuda", dtype=torch.int32)
    h = torch.empty(experts, 1, 2 * half, device="cuda", dtype=torch.bfloat16)
    y = torch.empty(experts, 1, n, device="cuda", dtype=torch.bfloat16)
    assert up(ptr(w13), ptr(x), ptr(h), ptr(ids), experts, 2 * half,
              k, 1, 4, pool, stream()) == 0
    assert down(ptr(h), ptr(w2), ptr(y), ptr(ids), experts, n,
                half, 1, 4, pool, stream()) == 0
    torch.cuda.synchronize()
    ref_h = torch.stack([F.linear(x, w13[eid]) for eid in ids_cpu])
    gate, up_val = ref_h[..., :half], ref_h[..., half:]
    activated = (F.silu(gate.float()) * up_val.float()).to(torch.bfloat16)
    ref_y = torch.stack([F.linear(activated[i], w2[eid])
                         for i, eid in enumerate(ids_cpu)])
    result = {"candidate": "moe", "up": compare(h, ref_h),
              "down": compare(y, ref_y)}
    first_h, first_y = h.clone(), y.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert up(ptr(w13), ptr(x), ptr(h), ptr(ids), experts, 2 * half,
                  k, 1, 4, pool, stream()) == 0
        assert down(ptr(h), ptr(w2), ptr(y), ptr(ids), experts, n,
                    half, 1, 4, pool, stream()) == 0
    graph.replay()
    torch.cuda.synchronize()
    result["graph_replay_equal"] = torch.equal(h, first_h) and torch.equal(y, first_y)
    print(json.dumps(result), flush=True)
    assert result["graph_replay_equal"]


def gdn_index_check(library: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo / "acceptance" / "math"))
    from verify_gdn_history_gfx936 import reference

    lib = ctypes.CDLL(str(library))
    fn = lib.q4_gdn_conv_scan_indexed_bf
    fn.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_int] * 8 + [ctypes.c_float,
                                                                    ctypes.c_void_p]
    fn.restype = ctypes.c_int
    torch.manual_seed(789)
    hk, hv, slots, width = 8, 16, 2, 4096
    qkv = torch.randn(1, width, dtype=torch.bfloat16)
    history = torch.randn(slots, width, 3) / 4
    weight = (torch.randn(width, 4) / 3).to(torch.bfloat16)
    bias = (torch.randn(width) / 10).to(torch.bfloat16)
    a = torch.randn(1, hv).to(torch.bfloat16)
    b = torch.randn(1, hv).to(torch.bfloat16)
    alpha, dt = torch.randn(hv) / 6, torch.randn(hv) / 5
    state = torch.randn(slots, hv, 128, 128) / 40
    gh, gs = history.cuda(), state.cuda()
    gq, gw, gb, ga, gbb, gal, gdt = (
        t.cuda() for t in (qkv, weight, bias, a, b, alpha, dt)
    )
    out = torch.empty(1, hv, 128, device="cuda", dtype=torch.bfloat16)
    idx = torch.zeros(1, device="cuda", dtype=torch.int32)

    def launch() -> None:
        rc = fn(ptr(gs), ptr(gq), ptr(gh), ptr(gw), ptr(gb), ptr(ga),
                ptr(gbb), ptr(gal), ptr(gdt), ptr(out), ptr(idx),
                gh.stride(0), gs.stride(0), slots, 1, hv, hk, 128, width,
                128 ** -0.5, stream())
        assert rc == 0, rc

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    gh.copy_(history.cuda())
    gs.copy_(state.cuda())
    ref_h, ref_s = history.clone(), state.clone()
    for slot in (1, 0, 1):
        idx.fill_(slot)
        graph.replay()
        expected, ref_h[slot], ref_s[slot] = reference(
            qkv, ref_h[slot], weight, bias, a, b, alpha, dt,
            ref_s[slot], hk, hv
        )
        torch.cuda.synchronize()
        assert torch.equal(gh.cpu(), ref_h), f"conv slot {slot}"
        assert torch.allclose(gs.cpu(), ref_s, atol=2e-6, rtol=2e-5), f"SSM slot {slot}"
        assert torch.allclose(out.cpu().float(), expected.float(), atol=1e-3, rtol=8e-3)
        print(json.dumps({"candidate": "gdn_index", "slot": slot,
                          "history_exact": True,
                          "state_max_abs": float((gs.cpu() - ref_s).abs().max())}), flush=True)
    snapshot_h, snapshot_s = gh.clone(), gs.clone()
    idx.fill_(-1)
    out.fill_(17)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(gh, snapshot_h)
    assert torch.equal(gs, snapshot_s)
    assert torch.all(out == 17)
    print(json.dumps({"candidate": "gdn_index", "invalid_slot_untouched": True}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate", choices=("hc", "moe", "gdn_index"))
    parser.add_argument("library", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.candidate == "hc":
        hc_check(args.library.resolve(strict=True))
    elif args.candidate == "moe":
        moe_check(args.library.resolve(strict=True))
    else:
        gdn_index_check(args.library.resolve(strict=True))


if __name__ == "__main__":
    main()
