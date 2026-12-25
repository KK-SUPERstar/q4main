"""Hybrid production bridge: live vLLM HC segments executed by the monokernel split library.

Weights are bound zero-copy from the live vLLM parameters through AliasLedger
(data_ptr/shape/stride/device/dtype/rank checks, strong owner references).
The Modular path still runs attention/PLE/MoE/Shared Expert; only the verified
HC combine+mix segment is replaced when Q4_MONO_MODE=hybrid.
"""
import ctypes, json, os, sys
from pathlib import Path

sys.path.insert(0, '/workspace/q4mono')
import torch
import vllm_weight_alias as va
import mono_engine as me

_RUNTIME = None

class HybridHC:
    def __init__(self, layer_idx, attn_hc, mlp_hc, dev, rank, max_m=4):
        self.layer_idx = int(layer_idx); self.dev = dev; self.max_m = int(max_m)
        self.ledger = va.AliasLedger(rank, dev)
        self.ah = self._bind(hc=attn_hc, prefix=f"L{layer_idx}.hc_attn")
        self.mh = self._bind(hc=mlp_hc, prefix=f"L{layer_idx}.hc_mlp")
        self.hca = me.HCWorkspace(dev, self.max_m)
        self.hcm = me.HCWorkspace(dev, self.max_m)
        out = Path('/workspace/q4mono') / f"hybrid_alias_ledger_r{rank}.json"
        old = []
        if out.exists():
            try: old = json.loads(out.read_text())
            except Exception: old = []
        old = [r for r in old if not r.get('name','').startswith(f"L{layer_idx}.")]
        old.extend(self.ledger.report())
        out.write_text(json.dumps(old, indent=1))

    def _bind(self, hc, prefix):
        norm = hc.hc_norm.weight
        wdown = hc.input_mix_weight_down_block_inject.weight
        wup = hc.input_mix_weight_up.weight
        self.ledger.bind(f"{prefix}.norm", norm, norm, (8192,))
        self.ledger.bind(f"{prefix}.w_down", wdown, wdown, (272, 8192))
        self.ledger.bind(f"{prefix}.w_up", wup, wup, (8192, 256))
        ns = type('HCAlias', (), {})()
        ns.norm, ns.w_down, ns.w_up = norm, wdown, wup
        return ns

    @staticmethod
    def _as_hcw(ns):
        w = me.HCWeights.__new__(me.HCWeights)
        w.norm, w.w_down, w.w_up = ns.norm, ns.w_down, ns.w_up
        return w

    def _run(self, kind, hidden, prev_block, prev_inj):
        if hidden.shape[0] > self.max_m:
            return None
        hw = self.ah if kind == 'attn' else self.mh
        ws = self.hca if kind == 'attn' else self.hcm
        hp = me.HP()
        me._fill_hp(hp, hidden, prev_block, prev_inj, self._as_hcw(hw), ws)
        hp.M = hidden.shape[0]
        rc = me.load_libs()['split'].q4_split_hc_launch(ctypes.byref(hp), me.stream_ptr())
        if rc != 0:
            raise RuntimeError(f"q4_split_hc_launch rc={rc}")
        return ws.ro[:hidden.shape[0]], ws.bi[:hidden.shape[0]], ws.inj[:hidden.shape[0]]

    def attn_combine_mix(self, hidden, prev_block, prev_inj):
        return self._run('attn', hidden, prev_block, prev_inj)

    def mlp_combine_mix(self, hidden, prev_block, prev_inj):
        return self._run('mlp', hidden, prev_block, prev_inj)

class HybridRuntime:
    def __init__(self):
        self.hc = {}  # layer_idx -> HybridHC

    def get_hc(self, layer, attn_hc, mlp_hc, hidden):
        key = (getattr(layer, 'layer_idx', id(layer)), hidden.device)
        if key not in self.hc:
            from vllm.distributed import get_tensor_model_parallel_rank
            rank = get_tensor_model_parallel_rank()
            self.hc[key] = HybridHC(key[0], attn_hc, mlp_hc, hidden.device, rank,
                                    max_m=int(os.environ.get('Q4_MONO_HYBRID_MAX_M', '4')))
        return self.hc[key]

def get_runtime():
    global _RUNTIME
    if _RUNTIME is None:
        _RUNTIME = HybridRuntime()
    return _RUNTIME

def mode():
    return os.environ.get('Q4_MONO_MODE', 'modular').strip().lower()
