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

def _bind_hc_ledger(ledger, hc, prefix):
    norm = hc.hc_norm.weight
    wdown = hc.input_mix_weight_down_block_inject.weight
    wup = hc.input_mix_weight_up.weight
    ledger.bind(f"{prefix}.norm", norm, norm, (8192,))
    ledger.bind(f"{prefix}.w_down", wdown, wdown, (272, 8192))
    ledger.bind(f"{prefix}.w_up", wup, wup, (8192, 256))
    ns = type('HCAlias', (), {})()
    ns.norm, ns.w_down, ns.w_up = norm, wdown, wup
    ns.hc = hc
    return ns

def _as_hcw(ns):
    w = me.HCWeights.__new__(me.HCWeights)
    w.norm, w.w_down, w.w_up = ns.norm, ns.w_down, ns.w_up
    return w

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
        ns.hc = hc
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
        # Production activations can be non-contiguous column views (stride-272
        # injection slices). Copy only activations; weights stay zero-copy.
        if not hidden.is_contiguous():
            hidden = hidden.contiguous()
        if prev_block is not None and not prev_block.is_contiguous():
            prev_block = prev_block.contiguous()
        if prev_inj is not None and not prev_inj.is_contiguous():
            prev_inj = prev_inj.contiguous()
        hp = me.HP()
        me._fill_hp(hp, hidden, prev_block, prev_inj, self._as_hcw(hw), ws)
        hp.M = hidden.shape[0]
        L = me.load_libs()['split']
        if os.environ.get('Q4_HC_DOWN_MODULAR', '1') != '0':
            # Strict Gate-1 path: S0 mono + production hipBLAS down/hc_silu + S2
            # mono. The down projection stays on the exact production BLAS
            # accumulation order; weights still zero-copy aliases.
            rc = L.q4_hc_s0_launch(ctypes.byref(hp), me.stream_ptr())
            if rc != 0:
                raise RuntimeError(f"q4_hc_s0_launch rc={rc}")
            M = hidden.shape[0]
            # Use the live production down projection module (split-K GEMV
            # wrapper on the shared weight) so accumulation order matches the
            # Modular reference bit-for-bit. Weight is zero-copy shared.
            down = hw.hc.input_mix_weight_down_block_inject(ws.xn[:M])
            # Pass the raw down slice (stride 272) straight to S2; the kernel
            # applies the exact production fused silu+up+gate_mix semantics.
            lora_raw = down[:, :256]
            hp.lora = lora_raw.data_ptr()
            hp.lora_ld = int(lora_raw.stride(0))
            hp.injection = down[:, 256:260].data_ptr()
            rc = L.q4_hc_s2_launch(ctypes.byref(hp), me.stream_ptr())
            if rc != 0:
                raise RuntimeError(f"q4_hc_s2_launch rc={rc}")
            if os.environ.get('Q4_MONO_AUDIT_HC') == '1':
                try:
                    from vllm.models.qwen4_exp.amd.hyperconnection import hc_combine_norm
                    from vllm.models.qwen4_exp.amd.ops import hc_fused as _hf
                    ro2, xn2 = hc_combine_norm(hidden, prev_block, prev_inj, hw.hc.hc_norm.weight, 1e-6, 4)
                    xn_d = int((ws.xn[:M].view(torch.int16) != xn2.view(torch.int16)).sum().item())
                    bi2 = _hf.hc_up_gate_mix_silu_fast(down[:, :256], hw.w_up, ws.xn[:M], 4)
                    bi_d = int((ws.bi[:M].view(torch.int16) != bi2.view(torch.int16)).sum().item()) if bi2 is not None else -1
                    bi_max = float((ws.bi[:M].float() - bi2.float()).abs().max().item()) if bi2 is not None else -1.0
                    with open(f"/workspace/q4mono/hc_stage_audit_dev{hidden.device.index}.log", "a") as _f:
                        _f.write(f"{kind} L{self.layer_idx} M{M} xn_mis={xn_d} bi_mis={bi_d} bi_max={bi_max}\n")
                except Exception as _e:
                    with open(f"/workspace/q4mono/hc_stage_audit_dev{hidden.device.index}.log", "a") as _f:
                        _f.write(f"{kind} L{self.layer_idx} M{M} audit_err={type(_e).__name__}:{_e}\n")
            return ws.ro[:M], ws.bi[:M], down[:, 256:260]
        rc = L.q4_split_hc_launch(ctypes.byref(hp), me.stream_ptr())
        if rc != 0:
            raise RuntimeError(f"q4_split_hc_launch rc={rc}")
        return ws.ro[:hidden.shape[0]], ws.bi[:hidden.shape[0]], ws.inj[:hidden.shape[0]]

    def attn_combine_mix(self, hidden, prev_block, prev_inj):
        return self._run('attn', hidden, prev_block, prev_inj)

    def mlp_combine_mix(self, hidden, prev_block, prev_inj):
        return self._run('mlp', hidden, prev_block, prev_inj)

class HybridMoE:
    """One-kernel production MLP half: HC mlp combine+mix + routed MoE + shared expert.

    Binds live vLLM MoERunner weights zero-copy (router, routed experts, split
    shared-expert gate/up/down). Returns the same tuple contract as
    (hc_mlp.combine_and_mix(...), mlp(block_input)).
    """
    def __init__(self, layer_idx, mlp, mlp_hc, dev, rank, max_m=4):
        self.layer_idx = int(layer_idx); self.rank = int(rank); self.dev = dev; self.max_m = int(max_m)
        self.ledger = va.AliasLedger(rank, dev)
        self.mw = va._bind_moe(self.ledger, mlp, f"L{layer_idx}.moe")
        self.hw_ns = _bind_hc_ledger(self.ledger, mlp_hc, f"L{layer_idx}.hc_mlp")
        self.hcw = _as_hcw(self.hw_ns)
        self.hcm = me.HCWorkspace(dev, self.max_m)
        self.mws = me.MoEWorkspace(dev, self.max_m)
        self._last_rc = None
        self._calls = 0
        out = Path('/workspace/q4mono') / f"prod_moe_alias_r{rank}.json"
        rows = []
        if out.exists():
            try:
                rows = [r for r in json.loads(out.read_text()) if not r.get('name','').startswith(f"L{layer_idx}.")]
            except Exception:
                rows = []
        rows.extend(self.ledger.report())
        out.write_text(json.dumps(rows, indent=1))

    def _moe_param(self, M):
        p = me.MP(); ws = self.mws; w = self.mw
        p.x = self.hcm.bi.data_ptr()
        p.w_router = w.w_router.data_ptr(); p.w13 = w.w13.data_ptr(); p.w2 = w.w2.data_ptr()
        p.logits = ws.logits.data_ptr(); p.eid = ws.eid.data_ptr(); p.wt = ws.wt.data_ptr()
        p.H = ws.H.data_ptr(); p.gu = ws.gu.data_ptr()
        p.out_partial = ws.out.data_ptr(); p.sync_cnt = ws.sc.data_ptr(); p.sync_rel = ws.sr.data_ptr()
        p.mb_tag = ws.mb.data_ptr(); p.M = M; p.epoch_base = 0
        p.w13_s = 0; p.w2_s = 0; p.wgate_s = w.wgate_s.data_ptr()
        p.Hs = ws.Hs.data_ptr(); p.gu_s = ws.gus.data_ptr(); p.sg = ws.sg.data_ptr()
        p.w_s_gate = w.w_s_gate.data_ptr(); p.w_s_up = w.w_s_up.data_ptr(); p.w_s_down = w.w_s_down.data_ptr()
        return p

    def run(self, residual, attn_out, inj):
        if residual.dim() != 2 or residual.shape[1] != 8192:
            raise RuntimeError(f"HybridMoE L{self.layer_idx}: unexpected residual shape {tuple(residual.shape)}")
        M = int(residual.shape[0])
        if M < 1 or M > self.max_m:
            raise RuntimeError(f"HybridMoE L{self.layer_idx}: M={M} exceeds max_m={self.max_m}")
        if not residual.is_contiguous():
            residual = residual.contiguous()
        if attn_out is not None and not attn_out.is_contiguous():
            attn_out = attn_out.contiguous()
        if inj is not None and not inj.is_contiguous():
            inj = inj.contiguous()
        _dd = os.environ.get('Q4_MONO_DUMP_DIR')
        _dbg_on = bool(_dd and os.path.exists(os.path.join(_dd, 'ON')))
        _dbg_cnt = -1
        if _dbg_on:
            _dbg_cnt = getattr(self, '_dbg_cnt', 0)
            self._dbg_cnt = _dbg_cnt + 1
            _dbg_max = int(os.environ.get('Q4_MONO_DUMP_N', '4'))
            if _dbg_cnt >= _dbg_max:
                _dbg_on = False
        _dbg_in = None
        if _dbg_on:
            import torch as _t
            _t.cuda.synchronize()
            _dbg_in = {
                'layer': self.layer_idx, 'rank': getattr(self, 'rank', -1), 'M': M,
                'res': residual.detach().cpu(),
                'attn': None if attn_out is None else attn_out.detach().cpu(),
                'inj': None if inj is None else inj.detach().cpu(),
            }
        hm = me.HP()
        me._fill_hp(hm, residual, attn_out, inj, self.hcw, self.hcm)
        hm.M = M; hm.has_prev = 1
        lp = me.LP(); lp.hc_mlp = hm; lp.moe = self._moe_param(M); lp.M = M
        L = me.load_libs()['split']
        rc = int(L.q4_split_moe_launch(ctypes.byref(lp), me.stream_ptr()))
        self._last_rc = rc; self._calls += 1
        if rc != 0:
            raise RuntimeError(f"q4_split_moe_launch rc={rc} L{self.layer_idx} M={M}")
        out = self.mws.out[:M]
        try:
            import torch.distributed as dist
            if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                dist.all_reduce(out, op=dist.ReduceOp.SUM)
        except Exception:
            raise
        if _dbg_on:
            import torch as _t
            _t.cuda.synchronize()
            _rec = dict(_dbg_in)
            _rec.update({
                'ro': self.hcm.ro[:M].detach().cpu(),
                'out': out.detach().cpu(),
                'inj_out': self.hcm.inj[:M].detach().cpu(),
                'bi': self.hcm.bi[:M].detach().cpu(),
                'xn': self.hcm.xn[:M].detach().cpu(),
                'logits': self.mws.logits[:M].detach().cpu(),
                'eid': self.mws.eid[:M*8].detach().cpu(),
                'wt': self.mws.wt[:M*8].detach().cpu(),
                'H': self.mws.H[:M*8].detach().cpu(),
                'gu': self.mws.gu[:M*8].detach().cpu(),
                'Hs': self.mws.Hs[:M].detach().cpu(),
                'gus': self.mws.gus[:M].detach().cpu(),
                'sg': self.mws.sg[:M].detach().cpu(),
            })
            try:
                _t.save(_rec, os.path.join(_dd, f"r{self.rank}_L{self.layer_idx}_c{_dbg_cnt}.pt"))
            except Exception as _e:
                with open(os.path.join(_dd, 'dump_err.log'), 'a') as _f:
                    _f.write(f"L{self.layer_idx} c{_dbg_cnt} {type(_e).__name__}: {_e}\n")
        return self.hcm.ro[:M], out, self.hcm.inj[:M]

class HybridRuntime:
    def __init__(self):
        self.hc = {}  # layer_idx -> HybridHC
        self.moe = {}  # layer_idx -> HybridMoE

    def get_hc(self, layer, attn_hc, mlp_hc, hidden):
        key = (getattr(layer, 'layer_idx', id(layer)), hidden.device)
        if key not in self.hc:
            from vllm.distributed import get_tensor_model_parallel_rank
            rank = get_tensor_model_parallel_rank()
            self.hc[key] = HybridHC(key[0], attn_hc, mlp_hc, hidden.device, rank,
                                    max_m=int(os.environ.get('Q4_MONO_HYBRID_MAX_M', '4')))
        return self.hc[key]

    def get_moe(self, layer, mlp, mlp_hc, hidden):
        key = (getattr(layer, 'layer_idx', id(layer)), hidden.device)
        if key not in self.moe:
            from vllm.distributed import get_tensor_model_parallel_rank
            rank = get_tensor_model_parallel_rank()
            self.moe[key] = HybridMoE(key[0], mlp, mlp_hc, hidden.device, rank,
                                      max_m=int(os.environ.get('Q4_MONO_HYBRID_MAX_M', '4')))
        return self.moe[key]

def get_runtime():
    global _RUNTIME
    if _RUNTIME is None:
        _RUNTIME = HybridRuntime()
    return _RUNTIME


def segments():
    """Independent segment switches, e.g. Q4_MONO_SEGMENTS=hc,gdn,qsa,moe.

    Defaults to hc only. Unknown names are rejected loudly so a typo cannot
    silently present an un-switched run as Hybrid.
    """
    raw = os.environ.get('Q4_MONO_SEGMENTS', 'hc').strip().lower()
    segs = {x.strip() for x in raw.split(',') if x.strip()}
    valid = {'hc', 'gdn', 'qsa', 'moe', 'mtp'}
    bad = segs - valid
    if bad:
        raise ValueError(f"unknown Q4_MONO_SEGMENTS: {sorted(bad)}")
    return segs


def seg_enabled(name):
    return name in segments()

def mode():
    return os.environ.get('Q4_MONO_MODE', 'modular').strip().lower()
