"""real_loader.py — bind real BF16 checkpoint layers into MonoKernel engine objects.

Each call loads exactly one layer for one TP rank (~0.8GB for a GDN/MoE layer)
so the real weights can be validated on a machine that still hosts the live
Modular service, and so a full 40-layer build can stream layers without
requiring 2x peak checkpoint memory.
"""
from __future__ import annotations
from types import SimpleNamespace
import real_weights as rw


def hc_to_engine(hc):
    return SimpleNamespace(norm=hc.norm, w_down=hc.w_down, w_up=hc.w_up)


def build_gdn_weights(packed):
    a = packed.attn
    return SimpleNamespace(w_qkvz=a.w_qkvz, w_ba=a.w_ba, w_conv=a.w_conv, b_conv=a.b_conv,
                           A_log=a.A_log.float().contiguous(), dt_bias=a.dt_bias.float().contiguous(),
                           norm_w=a.norm_w, w_out=a.w_out)


def build_qsa_weights(packed):
    a = packed.attn
    return SimpleNamespace(w_qkv=a.w_qkv, q_norm=a.q_norm, k_norm=a.k_norm,
                           w_o=a.w_o, w_qk=a.w_qk, qln=a.qln, kln=a.kln)


def build_moe_weights(packed):
    m = packed.moe
    return SimpleNamespace(w_router=m.w_router, w13=m.w13, w2=m.w2,
                           w13_s=m.w13_s, w2_s=m.w2_s, wgate_s=m.wgate_s)


def load_layer_weights(cp, idx, rank, device, tp=2):
    """Return (kind, hc_attn, hc_mlp, attn_weights, moe_weights, packed)."""
    packed = rw.pack_layer(cp, idx, rank, tp=tp, device=device)
    if packed.kind == "gdn":
        attn = build_gdn_weights(packed)
    else:
        attn = build_qsa_weights(packed)
    return packed.kind, hc_to_engine(packed.hc_attn), hc_to_engine(packed.hc_mlp), attn, build_moe_weights(packed), packed


def build_engine_layer(engine, cp, idx, rank, device, M, ws_factory=None, tp=2):
    """Instantiate a real-weight GDNLayer/QSA layer via mono_engine classes."""
    kind, hca, hcm, attn_w, moe_w, packed = load_layer_weights(cp, idx, rank, device, tp)
    if kind == "gdn":
        layer = engine.GDNLayer(device, M, attn_w, moe_w, hca, hcm)
    else:
        kw = dict(((ws_factory or {}).get(idx, {})))
        ws = engine.QSAWorkspace(device, M, **kw)
        layer = engine.QSALayer(device, M, attn_w, moe_w, ws, hca, hcm)
    layer.real_idx = idx; layer.real_kind = kind
    return layer, packed
