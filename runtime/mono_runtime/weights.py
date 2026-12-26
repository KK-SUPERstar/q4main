"""Unified weight binding for the Mono Target Runtime.

Real BF16 checkpoint weights are loaded once and bound into per-kind bundles.
During coexistence with the live production service only layer0 GDN, layer3 QSA
and layer0 HC/MoE weights fit; reuse_by_kind is therefore the default and is
recorded explicitly rather than being mistaken for 40 independent layer weights.
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
from typing import Dict, List, Optional

import torch

NATIVE_DIR = Path(__file__).resolve().parent / "native"
if str(NATIVE_DIR) not in sys.path:
    sys.path.insert(0, str(NATIVE_DIR))

import real_weights as rw  # noqa: E402
import real_loader as rl  # noqa: E402

QSA_LAYER_INDEX = 3
GDN_LAYER_INDEX = 0
MOE_HC_LAYER_INDEX = 0


def _tensor_bytes(t: torch.Tensor) -> int:
    return int(t.numel() * t.element_size())


class WeightBinder:
    def __init__(
        self,
        model_dir: str,
        rank: int,
        device: torch.device,
        tp: int = 2,
        policy: str = "reuse_by_kind",
    ):
        self.model_dir = str(model_dir)
        self.rank = int(rank)
        self.device = device
        self.tp = int(tp)
        self.policy = policy
        self.cp = rw.Checkpoint(self.model_dir)
        self._bundles: Dict[str, Dict] = {}
        self._per_layer: Dict[int, Dict] = {}
        self.binding_events: List[Dict] = []

    def _bind_kind(self, kind: str) -> Dict:
        p = "model.language_model.layers"
        if kind == "gdn":
            idx = GDN_LAYER_INDEX
            attn = rl.build_gdn_weights(
                SimpleNamespace(attn=rw.pack_gdn(self.cp, f"{p}.{idx}.linear_attn", self.rank, self.tp, self.device))
            )
            hc_attn = rl.hc_to_engine(rw.pack_hc(self.cp, f"{p}.{idx}.attn_hyper_connection", self.device))
            b = {
                "kind": "gdn",
                "source_layer": idx,
                "attn": attn,
                "hc_attn": hc_attn,
                "hc_mlp": self._shared_hc_mlp(),
                "moe": self._shared_moe(),
                "shared": ["hc_mlp:layer0", "moe:layer0"],
            }
        elif kind == "qsa":
            idx = QSA_LAYER_INDEX
            attn = rl.build_qsa_weights(
                SimpleNamespace(attn=rw.pack_qsa(self.cp, f"{p}.{idx}.self_attn", self.rank, self.tp, self.device))
            )
            hc_attn = rl.hc_to_engine(rw.pack_hc(self.cp, f"{p}.{idx}.attn_hyper_connection", self.device))
            b = {
                "kind": "qsa",
                "source_layer": idx,
                "attn": attn,
                "hc_attn": hc_attn,
                "hc_mlp": self._shared_hc_mlp(),
                "moe": self._shared_moe(),
                "shared": ["hc_mlp:layer0", "moe:layer0"],
            }
        else:
            raise ValueError(f"unknown layer kind {kind}")
        self._bundles[kind] = b
        self.binding_events.append({
            "kind": kind,
            "source_layer": idx,
            "policy": "reuse_by_kind",
        })
        return b

    def _shared_hc_mlp(self):
        if "_hc_mlp" not in self.__dict__:
            p = "model.language_model.layers"
            self._hc_mlp = rl.hc_to_engine(
                rw.pack_hc(self.cp, f"{p}.{MOE_HC_LAYER_INDEX}.mlp_hyper_connection", self.device)
            )
        return self._hc_mlp

    def _shared_moe(self):
        if "_moe" not in self.__dict__:
            p = "model.language_model.layers"
            self._moe = rl.build_moe_weights(
                SimpleNamespace(moe=rw.pack_moe(self.cp, f"{p}.{MOE_HC_LAYER_INDEX}.mlp", self.rank, self.tp, self.device))
            )
        return self._moe

    def bundle_for_layer(self, index: int) -> Dict:
        kind = "qsa" if rw.is_qsa_layer(index) else "gdn"
        if self.policy == "per_layer":
            if index not in self._per_layer:
                kind, hca, hcm, attn, moe, _packed = rl.load_layer_weights(
                    self.cp, index, self.rank, self.device, self.tp
                )
                self._per_layer[index] = {
                    "kind": kind,
                    "source_layer": index,
                    "attn": attn,
                    "hc_attn": hca,
                    "hc_mlp": hcm,
                    "moe": moe,
                    "shared": [],
                }
            return self._per_layer[index]
        return self._bundles.get(kind) or self._bind_kind(kind)

    def _tensor_dicts(self) -> List[Dict]:
        items: List[Dict] = []
        seen_attrs = set()
        for b in list(self._bundles.values()) + list(self._per_layer.values()):
            for key in ("attn", "hc_attn", "hc_mlp", "moe"):
                obj = b.get(key)
                if obj is None or id(obj) in seen_attrs:
                    continue
                seen_attrs.add(id(obj))
                for name, val in vars(obj).items():
                    if isinstance(val, torch.Tensor):
                        items.append({"slot": f"{b['kind']}.{key}.{name}", "tensor": val})
        if "_hc_mlp" in self.__dict__ and id(self._hc_mlp) not in seen_attrs:
            seen_attrs.add(id(self._hc_mlp))
            for name, val in vars(self._hc_mlp).items():
                if isinstance(val, torch.Tensor):
                    items.append({"slot": f"shared.hc_mlp.{name}", "tensor": val})
        if "_moe" in self.__dict__ and id(self._moe) not in seen_attrs:
            seen_attrs.add(id(self._moe))
            for name, val in vars(self._moe).items():
                if isinstance(val, torch.Tensor):
                    items.append({"slot": f"shared.moe.{name}", "tensor": val})
        return items

    def inventory(self) -> Dict:
        unique: Dict[int, Dict] = {}
        for item in self._tensor_dicts():
            t = item["tensor"]
            ptr = int(t.data_ptr())
            if ptr not in unique:
                unique[ptr] = {
                    "bytes": _tensor_bytes(t),
                    "shape": list(t.shape),
                    "dtype": str(t.dtype),
                    "slots": [item["slot"]],
                }
            else:
                unique[ptr]["slots"].append(item["slot"])
        return {
            "policy": self.policy,
            "binding_events": self.binding_events,
            "unique_tensors": len(unique),
            "unique_bytes": sum(v["bytes"] for v in unique.values()),
            "unique_mib": round(sum(v["bytes"] for v in unique.values()) / 2**20, 2),
            "tensors": [
                {"bytes": v["bytes"], "shape": v["shape"], "dtype": v["dtype"], "slots": v["slots"]}
                for v in unique.values()
            ],
        }

    def load_lm_head(self, rank: int, device: torch.device) -> torch.Tensor:
        from safetensors import safe_open
        path = None
        shape = None
        for fpath in sorted(glob.glob(os.path.join(self.model_dir, "model-*.safetensors"))):
            with open(fpath, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                h = json.loads(f.read(n))
            if "lm_head.weight" in h:
                path = fpath
                shape = tuple(h["lm_head.weight"]["shape"])
                break
        if path is None:
            raise FileNotFoundError("lm_head.weight not found in checkpoint")
        if shape != (248320, 2048):
            raise RuntimeError(f"unexpected lm_head.weight shape {shape}")
        with safe_open(path, framework="pt", device="cpu") as f:
            full = f.get_tensor("lm_head.weight")
            local = full[rank * 124160:(rank + 1) * 124160].to(device=device, dtype=torch.bfloat16).contiguous()
            del full
        return local

    def close(self) -> None:
        self.cp.close()