"""Per-layer intermediate buffer ownership, deterministic reset, and inventory."""
from __future__ import annotations

from typing import Dict, Iterable, List

import torch

from .weights import NATIVE_DIR
import sys

if str(NATIVE_DIR) not in sys.path:
    sys.path.insert(0, str(NATIVE_DIR))
import mono_engine as me  # noqa: E402

DEFAULT_QSA_KW = dict(
    num_req=1, page_size=16, main_ptw=8, main_pages=16,
    idx_ptw=8, idx_pages=16, ringn=8,
)
QWS_COPY = (
    "positions", "slots", "req", "seq", "qsl", "main_bt", "idx_bt", "cc", "ring", "cslot",
    "kc", "vc", "kv_tmp", "qo", "go", "idx", "iqo", "qkt", "pool", "logits", "sk", "attn",
    "gated", "out", "part", "lse",
)
QWS_SYNC = ("sc", "sr", "isc", "isr", "psc", "psr", "csc", "csr")


class BufferManager:
    def __init__(self, device: torch.device, M: int, rank: int, qsa_kw: Dict | None = None):
        self.device = device
        self.M = int(M)
        self.rank = int(rank)
        self.qsa_kw = dict(qsa_kw or DEFAULT_QSA_KW)

        torch.manual_seed(700 + self.rank)
        self.cs0 = (torch.randn(1, 4096, 3, device=device) * 0.02).float().contiguous()
        self.ss0 = (torch.randn(1, 16, 128, 128, device=device) * 0.02).float().contiguous()
        self.base_hidden = (torch.randn(self.M, 8192, device=device) * 0.3).to(torch.bfloat16).contiguous()
        self.base_prev_mlp = (torch.randn(self.M, 2048, device=device) * 0.3).to(torch.bfloat16).contiguous()
        self.base_prev_inj = (torch.randn(self.M, 4, device=device) * 0.1).to(torch.bfloat16).contiguous()

        qinit = me.QSAWorkspace(device, self.M, **self.qsa_kw)
        pos = list(range(125, 125 + self.M))
        qinit.positions.copy_(torch.tensor(pos, dtype=torch.int32, device=device))
        qinit.slots.copy_(torch.tensor(pos, dtype=torch.int32, device=device))
        qinit.seq.copy_(torch.tensor([128], dtype=torch.int32, device=device))
        qinit.req.zero_()
        qinit.qsl.copy_(torch.tensor([0, self.M], dtype=torch.int32, device=device))
        cslot = [-1] * self.M
        cslot[-1] = 31
        qinit.cslot.copy_(torch.tensor(cslot, dtype=torch.int32, device=device))
        qinit.main_bt[0].copy_(torch.arange(8, dtype=torch.int32, device=device))
        qinit.idx_bt[0].copy_(torch.arange(8, dtype=torch.int32, device=device))
        torch.manual_seed(720 + self.rank)
        for nm in ("ring", "kc", "vc", "cc"):
            t = getattr(qinit, nm)
            t.copy_((torch.randn_like(t.float()) * 0.2).to(torch.bfloat16))
        self.qinit = qinit

    def clone_qws(self, dst, src) -> None:
        for nm in QWS_COPY:
            getattr(dst, nm).copy_(getattr(src, nm))
        for nm in QWS_SYNC:
            getattr(dst, nm).zero_()

    def zero_scratch(self, layer) -> None:
        for ws in (layer.hca, layer.hcm, layer.mws):
            for nm in ("ro", "xn", "lora", "inj", "bi"):
                if hasattr(ws, nm):
                    getattr(ws, nm).zero_()
            for nm in ("sc", "sr"):
                if hasattr(ws, nm):
                    getattr(ws, nm).zero_()
        if isinstance(layer, me.GDNLayer):
            for nm in ("qkvz", "ba", "conv_out", "core_out", "norm_out", "out"):
                getattr(layer.gws, nm).zero_()
            layer.gws.sc.zero_()
            layer.gws.sr.zero_()
        else:
            for nm in QWS_SYNC:
                getattr(layer.qws, nm).zero_()
        for nm in ("logits", "eid", "wt", "H", "gu", "out", "Hs", "gus", "sg", "mb"):
            getattr(layer.mws, nm).zero_()

    def reset_layers(self, layers: Iterable) -> None:
        for layer in layers:
            if isinstance(layer, me.GDNLayer):
                layer.gws.conv_state.copy_(self.cs0)
                layer.gws.ssm_state.copy_(self.ss0)
                self.zero_scratch(layer)
            else:
                self.clone_qws(layer.qws, self.qinit)
                self.zero_scratch(layer)

    def initial_inputs(self):
        return (
            self.base_hidden.clone(),
            self.base_prev_mlp.clone(),
            self.base_prev_inj.clone(),
        )

    def inventory(self, layers: Iterable) -> Dict:
        unique: Dict[int, int] = {}
        per_layer = []
        for idx, layer in enumerate(layers):
            kind = "qsa" if isinstance(layer, me.QSALayer) else "gdn"
            workspaces = [layer.hca, layer.hcm, layer.mws]
            if kind == "gdn":
                workspaces.append(layer.gws)
            else:
                workspaces.append(layer.qws)
            bytes_layer = 0
            seen_local = set()
            for ws in workspaces:
                for name, val in vars(ws).items():
                    if not isinstance(val, torch.Tensor):
                        continue
                    ptr = int(val.data_ptr())
                    nbytes = int(val.numel() * val.element_size())
                    if ptr in seen_local:
                        continue
                    seen_local.add(ptr)
                    bytes_layer += nbytes
                    unique.setdefault(ptr, nbytes)
            per_layer.append({"layer": idx, "kind": kind, "workspace_bytes": bytes_layer})
        return {
            "layers": len(per_layer),
            "unique_workspace_tensors": len(unique),
            "unique_workspace_bytes": sum(unique.values()),
            "unique_workspace_mib": round(sum(unique.values()) / 2**20, 2),
            "per_layer_bytes": per_layer,
        }