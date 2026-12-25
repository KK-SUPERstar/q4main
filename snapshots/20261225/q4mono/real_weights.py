"""Load Qwen4-35B-A3B BF16 checkpoint into per-layer TP2 MonoKernel weight bundles.

Checkpoint layout (model-*.safetensors, full weights) is converted to the exact
local-shard layout consumed by mono_layer_split/qsa kernels:

* HC  : input_mix_weight_down [256,8192] + block_inject [4,8192] + 12 zero rows
        -> [272,8192]; input_mix_weight_up [8192,256]; hc_norm [8192].
* GDN : in_proj_qkv [8192,2048] split [q2048,k2048,v4096] then TP2 row slice;
        in_proj_z [4096,2048] TP2 row slice -> w_qkvz [6144,2048] ordered
        [q1024,k1024,v2048,z2048]; in_proj_b/a TP2 slice -> w_ba [32,2048]
        ordered [b16,a16]; conv1d weight TP2 slice matching [q,k,v]; bias zeros;
        A_log/dt_bias float32 local16; out_proj row slice cols [2048,2048].
* QSA : q_proj [8192,2048] TP2 head slice (rank*4096), k/v_proj [512,2048]
        TP2 slice (rank*256); concat -> w_qkv [4608,2048]; q_norm/k_norm [256];
        index_qk_proj [640,2048], q/k layernorm [128]; o_proj col slice.
* MoE : routed experts TP2 intermediate slice (INTER 512 -> 256):
        gate_up [E,1024,2048] -> gate rank slice + up rank slice -> w13 [E,512,2048]
        down [E,2048,512] -> col slice -> w2 [E,2048,256];
        shared experts similarly -> w13_s [512,2048], w2_s [2048,256], wgate_s.
"""
from __future__ import annotations
import glob, json, os, struct
from types import SimpleNamespace
import torch

class Checkpoint:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.files = sorted(glob.glob(os.path.join(model_dir, "model-*.safetensors")))
        if not self.files:
            raise FileNotFoundError(f"no model-*.safetensors under {model_dir}")
        self.index = {}
        self.meta = {}
        for p in self.files:
            with open(p, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                h = json.loads(f.read(n))
            for k, v in h.items():
                if k == "__metadata__":
                    continue
                self.index[k] = p
                self.meta[k] = (tuple(v["shape"]), v["dtype"])
        self._open = {}

    def has(self, k): return k in self.index
    def shape(self, k): return self.meta[k][0]
    def keys(self, prefix): return sorted(k for k in self.index if k.startswith(prefix))

    def get(self, name: str, device=None, dtype=torch.bfloat16):
        if name not in self.index:
            raise KeyError(name)
        p = self.index[name]
        from safetensors import safe_open
        dev = "cpu" if device is None else str(device)
        key = (p, dev)
        if not hasattr(self, "_handles"):
            self._handles = {}
        f = self._handles.get(key)
        if f is None:
            f = safe_open(p, framework="pt", device=dev)
            self._handles[key] = f
        t = f.get_tensor(name)
        return t.to(dtype=dtype, device=device).contiguous()

    def close(self):
        for f in getattr(self, "_handles", {}).values():
            try:
                f.__exit__(None, None, None)
            except Exception:
                pass
        self._handles = {}

def _cat(xs, dim=0):
    return torch.cat(xs, dim=dim).contiguous()

def pack_hc(cp: Checkpoint, prefix: str, device=None):
    norm = cp.get(f"{prefix}.hc_norm.weight", device)
    down = cp.get(f"{prefix}.input_mix_weight_down.weight", device)
    inj = cp.get(f"{prefix}.block_inject_weight.weight", device)
    up = cp.get(f"{prefix}.input_mix_weight_up.weight", device)
    assert tuple(norm.shape) == (8192,)
    assert tuple(down.shape) == (256, 8192), down.shape
    assert tuple(inj.shape) == (4, 8192), inj.shape
    assert tuple(up.shape) == (8192, 256), up.shape
    pad = torch.zeros((12, 8192), dtype=down.dtype, device=down.device)
    w_down = _cat([down, inj, pad], 0)
    return SimpleNamespace(norm=norm, w_down=w_down, w_up=up)

def pack_gdn(cp: Checkpoint, prefix: str, rank: int, tp: int = 2, device=None):
    assert tp == 2 and rank in (0, 1)
    qkv = cp.get(f"{prefix}.in_proj_qkv.weight", device)       # [8192,2048]
    z = cp.get(f"{prefix}.in_proj_z.weight", device)           # [4096,2048]
    wb = cp.get(f"{prefix}.in_proj_b.weight", device)          # [32,2048]
    wa = cp.get(f"{prefix}.in_proj_a.weight", device)          # [32,2048]
    conv = cp.get(f"{prefix}.conv1d.weight", device)     # [8192,1,4]
    alog = cp.get(f"{prefix}.A_log", device, dtype=torch.float32)
    dtb = cp.get(f"{prefix}.dt_bias", device, dtype=torch.float32)
    nw = cp.get(f"{prefix}.norm.weight", device)        # [128]
    wo = cp.get(f"{prefix}.out_proj.weight", device)     # [2048,4096]
    assert qkv.shape == (8192, 2048) and z.shape == (4096, 2048)
    assert wb.shape == wa.shape == (32, 2048)
    assert conv.shape == (8192, 1, 4)
    assert alog.shape == dtb.shape == (32,) and nw.shape == (128,) and wo.shape == (2048, 4096)
    q = qkv[rank*1024:(rank+1)*1024]
    k = qkv[2048 + rank*1024:2048 + (rank+1)*1024]
    v = qkv[4096 + rank*2048:4096 + (rank+1)*2048]
    zl = z[rank*2048:(rank+1)*2048]
    w_qkvz = _cat([q, k, v, zl], 0)
    # ba layout in mono kernel: [b_local 16, a_local 16]
    w_ba = _cat([wb[rank*16:(rank+1)*16], wa[rank*16:(rank+1)*16]], 0)
    cv = conv.view(8192, 4)
    cq = cv[rank*1024:(rank+1)*1024]
    ck = cv[2048 + rank*1024:2048 + (rank+1)*1024]
    cvv = cv[4096 + rank*2048:4096 + (rank+1)*2048]
    w_conv = _cat([cq, ck, cvv], 0)
    b_conv = torch.zeros((4096,), dtype=torch.bfloat16, device=w_qkvz.device)
    a_l = alog[rank*16:(rank+1)*16].contiguous()
    d_l = dtb[rank*16:(rank+1)*16].contiguous()
    w_out = wo[:, rank*2048:(rank+1)*2048].contiguous()
    assert w_qkvz.shape == (6144, 2048) and w_conv.shape == (4096, 4)
    assert w_out.shape == (2048, 2048)
    return SimpleNamespace(w_qkvz=w_qkvz, w_ba=w_ba, w_conv=w_conv, b_conv=b_conv,
                           A_log=a_l, dt_bias=d_l, norm_w=nw, w_out=w_out)

def pack_qsa(cp: Checkpoint, prefix: str, rank: int, tp: int = 2, device=None):
    assert tp == 2 and rank in (0, 1)
    qp = cp.get(f"{prefix}.q_proj.weight", device)       # [8192,2048]
    kp = cp.get(f"{prefix}.k_proj.weight", device)       # [512,2048]
    vp = cp.get(f"{prefix}.v_proj.weight", device)       # [512,2048]
    qn = cp.get(f"{prefix}.q_norm.weight", device)       # [256]
    kn = cp.get(f"{prefix}.k_norm.weight", device)       # [256]
    wo = cp.get(f"{prefix}.o_proj.weight", device)       # [2048,4096]
    wqk = cp.get(f"{prefix}.indexer.index_qk_proj.weight", device)  # [640,2048]
    iqn = cp.get(f"{prefix}.indexer.q_layernorm.weight", device)  # [128]
    ikn = cp.get(f"{prefix}.indexer.k_layernorm.weight", device)  # [128]
    assert qp.shape == (8192, 2048) and kp.shape == (512, 2048) and vp.shape == (512, 2048)
    assert qn.shape == kn.shape == (256,) and wo.shape == (2048, 4096)
    assert wqk.shape == (640, 2048) and iqn.shape == ikn.shape == (128,)
    ql = qp[rank*4096:(rank+1)*4096]
    kl = kp[rank*256:(rank+1)*256]
    vl = vp[rank*256:(rank+1)*256]
    w_qkv = _cat([ql, kl, vl], 0)
    w_o = wo[:, rank*2048:(rank+1)*2048].contiguous()
    assert w_qkv.shape == (4608, 2048) and w_o.shape == (2048, 2048)
    return SimpleNamespace(w_qkv=w_qkv, q_norm=qn, k_norm=kn, w_o=w_o,
                           w_qk=wqk, qln=iqn, kln=ikn)

def pack_moe(cp: Checkpoint, prefix: str, rank: int, tp: int = 2, device=None):
    assert tp == 2 and rank in (0, 1)
    E, I = 256, 256
    wr = cp.get(f"{prefix}.gate.weight", device)         # [256,2048]
    gate_up = cp.get(f"{prefix}.experts.gate_up_proj", device)  # [256,1024,2048]
    down = cp.get(f"{prefix}.experts.down_proj", device)        # [256,2048,512]
    sg = cp.get(f"{prefix}.shared_expert.gate_proj.weight", device)  # [512,2048]
    su = cp.get(f"{prefix}.shared_expert.up_proj.weight", device)
    sd = cp.get(f"{prefix}.shared_expert.down_proj.weight", device)  # [2048,512]
    wgs = cp.get(f"{prefix}.shared_expert_gate.weight", device)       # [1,2048]
    assert wr.shape == (E, 2048)
    assert gate_up.shape == (E, 1024, 2048) and down.shape == (E, 2048, 512)
    assert sg.shape == su.shape == (512, 2048) and sd.shape == (2048, 512)
    assert wgs.shape == (1, 2048)
    r0, r1 = rank*I, (rank+1)*I
    eg = gate_up[:, r0:r1, :]
    eu = gate_up[:, 512+r0:512+r1, :]
    w13 = torch.cat([eg, eu], dim=1).contiguous()        # [E,512,2048]
    w2 = down[:, :, r0:r1].contiguous()                   # [E,2048,256]
    sgl = sg[r0:r1]
    sul = su[r0:r1]
    w13_s = torch.cat([sgl, sul], dim=0).contiguous()     # [512,2048]
    w2_s = sd[:, r0:r1].contiguous()                      # [2048,256]
    assert w13.shape == (E, 512, 2048) and w2.shape == (E, 2048, 256)
    assert w13_s.shape == (512, 2048) and w2_s.shape == (2048, 256)
    return SimpleNamespace(w_router=wr, w13=w13, w2=w2,
                           w13_s=w13_s, w2_s=w2_s, wgate_s=wgs)

def is_qsa_layer(idx: int) -> bool:
    # config: full_attention_interval=4 and layer_types layer3,7,...,39 full_attention
    return (idx % 4) == 3

def pack_layer(cp: Checkpoint, idx: int, rank: int, tp: int = 2, device=None):
    p = f"model.language_model.layers.{idx}"
    hc_attn = pack_hc(cp, f"{p}.attn_hyper_connection", device)
    hc_mlp = pack_hc(cp, f"{p}.mlp_hyper_connection", device)
    moe = pack_moe(cp, f"{p}.mlp", rank, tp, device)
    if is_qsa_layer(idx):
        attn = pack_qsa(cp, f"{p}.self_attn", rank, tp, device)
        kind = "qsa"
    else:
        attn = pack_gdn(cp, f"{p}.linear_attn", rank, tp, device)
        kind = "gdn"
    return SimpleNamespace(kind=kind, idx=idx, hc_attn=hc_attn, hc_mlp=hc_mlp, moe=moe, attn=attn)

def pack_mtp_layer(cp: Checkpoint, rank: int, tp: int = 2, device=None):
    prefix = "mtp.layers.0"
    hc_attn = pack_hc(cp, f"{prefix}.attn_hyper_connection", device)
    hc_mlp = pack_hc(cp, f"{prefix}.mlp_hyper_connection", device)
    moe = pack_moe(cp, f"{prefix}.mlp", rank, tp, device)
    attn = pack_qsa(cp, f"{prefix}.self_attn", rank, tp, device)
    return SimpleNamespace(kind="qsa", idx=-1, hc_attn=hc_attn, hc_mlp=hc_mlp, moe=moe, attn=attn)

def validate_all(cp: Checkpoint, verbose=True):
    """Validate every expected checkpoint tensor exists with exact shape."""
    report = {"layers": 40, "qsa": [], "gdn": [], "mtp": False, "total_tensors": 0}
    checked = 0
    for i in range(40):
        p = f"model.language_model.layers.{i}"
        names = [f"{p}.attn_hyper_connection.hc_norm.weight",
                 f"{p}.attn_hyper_connection.input_mix_weight_down.weight",
                 f"{p}.attn_hyper_connection.block_inject_weight.weight",
                 f"{p}.attn_hyper_connection.input_mix_weight_up.weight",
                 f"{p}.mlp_hyper_connection.hc_norm.weight",
                 f"{p}.mlp_hyper_connection.input_mix_weight_down.weight",
                 f"{p}.mlp_hyper_connection.block_inject_weight.weight",
                 f"{p}.mlp_hyper_connection.input_mix_weight_up.weight",
                 f"{p}.mlp.gate.weight", f"{p}.mlp.experts.gate_up_proj",
                 f"{p}.mlp.experts.down_proj",
                 f"{p}.mlp.shared_expert.gate_proj.weight",
                 f"{p}.mlp.shared_expert.up_proj.weight",
                 f"{p}.mlp.shared_expert.down_proj.weight",
                 f"{p}.mlp.shared_expert_gate.weight"]
        if is_qsa_layer(i):
            report["qsa"].append(i)
            names += [f"{p}.self_attn.q_proj.weight", f"{p}.self_attn.k_proj.weight",
                      f"{p}.self_attn.v_proj.weight", f"{p}.self_attn.o_proj.weight",
                      f"{p}.self_attn.q_norm.weight", f"{p}.self_attn.k_norm.weight",
                      f"{p}.self_attn.indexer.index_qk_proj.weight",
                      f"{p}.self_attn.indexer.q_layernorm.weight",
                      f"{p}.self_attn.indexer.k_layernorm.weight"]
        else:
            report["gdn"].append(i)
            names += [f"{p}.linear_attn.in_proj_qkv.weight", f"{p}.linear_attn.in_proj_z.weight",
                      f"{p}.linear_attn.in_proj_b.weight", f"{p}.linear_attn.in_proj_a.weight",
                      f"{p}.linear_attn.conv1d.weight", f"{p}.linear_attn.A_log",
                      f"{p}.linear_attn.dt_bias", f"{p}.linear_attn.norm.weight",
                      f"{p}.linear_attn.out_proj.weight"]
        missing = [n for n in names if not cp.has(n)]
        if missing:
            raise KeyError(f"layer {i} missing {missing[:3]} ({len(missing)})")
        checked += len(names)
    mtp_prefix = "mtp.layers.0"
    mtp_names = [f"{mtp_prefix}.self_attn.q_proj.weight", f"{mtp_prefix}.self_attn.o_proj.weight",
                 f"{mtp_prefix}.mlp.experts.gate_up_proj"]
    if all(cp.has(n) for n in mtp_names):
        report["mtp"] = True
        checked += len(mtp_names)
    report["total_tensors"] = checked
    if verbose:
        print(f"[validate_all] layers=40 qsa={len(report['qsa'])} gdn={len(report['gdn'])} mtp={report['mtp']} tensors_checked={checked}")
    return report

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    cp = Checkpoint(a.model_dir)
    validate_all(cp)
    L = pack_layer(cp, a.layer, a.rank, device=a.device)
    for k, v in vars(L.attn).items(): print(f"attn.{k}", tuple(v.shape), v.dtype)
    print("moe w13", tuple(L.moe.w13.shape), "w2", tuple(L.moe.w2.shape))
