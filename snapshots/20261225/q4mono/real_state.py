"""real_state.py — vLLM-aligned GDN/MTP state binding for the monokernel engine.

State layout is the real production contract for max_num_seqs=1, MTP K=2:
  conv_live / conv_cand : float32 or bf16 [4096, 3] ring per row (W=4 needs 3 history)
  ssm_live  / ssm_cand  : float32 [16, 128, 128]
  accepted_dev          : int32 device scalar = number of accepted verify tokens
During a verify step (M=3) GDN kernels read the committed state and write only
candidate snapshots (row t = state after t+1 tokens).  After the target samples,
`commit()` copies candidate row accepted-1 into the committed slot in a single
kernel launch; skipping commit is the rollback path.

This module is intentionally usable on CPU for contract tests (no CUDA calls).
"""
from __future__ import annotations
import ctypes
from dataclasses import dataclass, field

CONV_N = 4096 * 3
SSM_N = 16 * 128 * 128


@dataclass
class RealGDNState:
    conv_live: object
    ssm_live: object
    conv_cand: object | None
    ssm_cand: object | None
    accepted_dev: object | None
    M: int
    dtype_code: int = 0          # 0=float32, 1=bf16
    device: object | None = None

    @classmethod
    def allocate(cls, torch_mod, device, M=3, dtype=None, candidate=True):
        dt = dtype or torch_mod.float32
        code = 1 if dt == torch_mod.bfloat16 else 0
        conv_live = torch_mod.zeros(1, 4096, 3, dtype=dt, device=device)
        ssm_live = torch_mod.zeros(1, 16, 128, 128, dtype=torch_mod.float32, device=device)
        if candidate:
            conv_cand = torch_mod.zeros(M, 4096, 3, dtype=dt, device=device)
            ssm_cand = torch_mod.zeros(M, 16, 128, 128, dtype=torch_mod.float32, device=device)
        else:
            conv_cand = ssm_cand = None
        accepted_dev = torch_mod.ones(1, dtype=torch_mod.int32, device=device)
        return cls(conv_live, ssm_live, conv_cand, ssm_cand, accepted_dev, M, code, device)

    # -- kernel parameter binding -------------------------------------
    def fill_gdn_param(self, p, slot=0):
        p.conv_state = self.conv_live.data_ptr()
        p.ssm_state = self.ssm_live.data_ptr()
        p.conv_cand = self.conv_cand.data_ptr() if self.conv_cand is not None else 0
        p.ssm_cand = self.ssm_cand.data_ptr() if self.ssm_cand is not None else 0
        p.accepted_dev = self.accepted_dev.data_ptr() if self.accepted_dev is not None else 0
        p.slot = slot
        p.conv_stride = CONV_N
        p.ssm_stride = SSM_N
        p.state_bf16 = self.dtype_code
        p.accepted = self.M

    def set_accepted_host(self, n):
        """Non-graph path: update accepted count synchronously (1..M)."""
        if not 1 <= n <= self.M:
            raise ValueError(f"accepted={n} outside 1..{self.M}")
        if self.accepted_dev is not None:
            self.accepted_dev.fill_(n)

    def candidate_row(self, accepted):
        """Return views of candidate state after `accepted` tokens."""
        if self.conv_cand is None:
            raise RuntimeError("candidate buffers not allocated")
        if not 1 <= accepted <= self.M:
            raise ValueError(f"accepted={accepted} outside 1..{self.M}")
        i = accepted - 1
        return self.conv_cand[i], self.ssm_cand[i]


def build_mtp_commit(ctypes, torch_mod, states, conv_n=CONV_N, ssm_n=SSM_N, device=None,
                     dtype_code=0, slot=0):
    """Build MtpCommitParams for a list of RealGDNState (all same dtype/M).

    Works on CPU tensors too: pointer arrays are built on the device when the
    states live on CUDA, otherwise pointer arrays are plain ctypes arrays and
    the helper returns (params, keepalive) for inspection by CPU tests.
    """
    n = len(states)
    if n == 0:
        raise ValueError("no GDN layers")
    is_cuda = bool(torch_mod and states[0].conv_live.is_cuda)

    class P(ctypes.Structure):
        _fields_ = [("conv_cand", ctypes.c_void_p), ("ssm_cand", ctypes.c_void_p),
                    ("conv_live", ctypes.c_void_p), ("ssm_live", ctypes.c_void_p),
                    ("conv_n", ctypes.c_void_p), ("ssm_n", ctypes.c_void_p),
                    ("num_layers", ctypes.c_int), ("sel", ctypes.c_int),
                    ("dtype", ctypes.c_int), ("sel_dev", ctypes.c_void_p)]

    def ptr_array(ptrs):
        if is_cuda:
            import torch
            return torch.tensor(ptrs, dtype=torch.int64, device=device or states[0].conv_live.device).contiguous()
        arr = (ctypes.c_void_p * n)(*ptrs)
        return arr

    keep = {}
    for name, getter in (
        ("conv_cand", lambda s: s.conv_cand[0].data_ptr() if s.conv_cand is not None else 0),
        ("ssm_cand", lambda s: s.ssm_cand[0].data_ptr() if s.ssm_cand is not None else 0),
        ("conv_live", lambda s: s.conv_live[slot].data_ptr() if s.conv_live.ndim == 3 else s.conv_live.data_ptr()),
        ("ssm_live", lambda s: s.ssm_live[slot].data_ptr() if s.ssm_live.ndim == 4 else s.ssm_live.data_ptr()),
    ):
        keep[name] = ptr_array([getter(s) for s in states])
    keep["conv_n"] = ptr_array([conv_n] * n)
    keep["ssm_n"] = ptr_array([ssm_n] * n)
    p = P()
    p.conv_cand = keep["conv_cand"].data_ptr() if is_cuda else ctypes.addressof(keep["conv_cand"])
    p.ssm_cand = keep["ssm_cand"].data_ptr() if is_cuda else ctypes.addressof(keep["ssm_cand"])
    p.conv_live = keep["conv_live"].data_ptr() if is_cuda else ctypes.addressof(keep["conv_live"])
    p.ssm_live = keep["ssm_live"].data_ptr() if is_cuda else ctypes.addressof(keep["ssm_live"])
    p.conv_n = keep["conv_n"].data_ptr() if is_cuda else ctypes.addressof(keep["conv_n"])
    p.ssm_n = keep["ssm_n"].data_ptr() if is_cuda else ctypes.addressof(keep["ssm_n"])
    p.num_layers = n
    p.sel = 0
    p.dtype = dtype_code
    p.sel_dev = 0
    return p, keep


def ref_gdn_step(conv_hist, ssm, qkvz, ba, conv_w, b_conv, A_log, dt_bias, norm_w,
                 scale=128 ** -0.5, eps=1e-6, dt_limit=None, gate=True):
    """Torch reference for one GDN verify row with the production math.

    conv_hist [4096,3] fp32; ssm [16,128,128] fp32; qkvz [6144] (q|k|v|z);
    ba [32] (b|a); conv_w [4096,4]; b_conv [4096]; A_log/dt_bias [16];
    norm_w [128] (applied as 1+w by GemmaRMSNorm).
    Returns dict(core_out[2048], normed_out[2048], conv_hist_new, ssm_new).
    """
    import torch
    qkvz = qkvz.float(); ba = ba.float(); h = conv_hist.float().clone(); cw = conv_w.float()
    pre = h * cw[:, :3]
    zc = (pre.sum(-1) + qkvz[:4096] * cw[:, 3] + b_conv.float())
    conv_out = zc * torch.sigmoid(zc)
    h_new = torch.stack([h[:, 1], h[:, 2], qkvz[:4096]], dim=1)
    q = conv_out[:1024].view(8, 128); k = conv_out[1024:2048].view(8, 128); v = conv_out[2048:].view(16, 128)
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + eps) * scale
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + eps)
    s = ssm.float().clone(); core = torch.empty(16, 128)
    for hv in range(16):
        kh = hv // 2
        xa = ba[16 + hv] + dt_bias.float()[hv]
        decay = torch.exp(-torch.exp(A_log.float()[hv]) * torch.nn.functional.softplus(xa))
        beta = torch.sigmoid(ba[hv])
        s[hv] = s[hv] * decay
        kvdot = (s[hv] * k[kh].unsqueeze(0)).sum(-1)
        dd = (v[hv] - kvdot) * beta
        s[hv] = s[hv] + dd.unsqueeze(-1) * k[kh].unsqueeze(0)
        core[hv] = (s[hv] * q[kh].unsqueeze(0)).sum(-1)
    z = qkvz[4096:6144].view(16, 128)
    rstd = torch.rsqrt(core.pow(2).mean(-1, keepdim=True) + eps)
    normed = core * rstd * norm_w.float()
    if gate:
        normed = normed * torch.nn.functional.silu(z)
    return {"core_out": core.reshape(-1), "normed_out": normed.reshape(-1),
            "conv_hist_new": h_new, "ssm_new": s}
