"""Unified Q4 Mono Target Layer Runtime v1.

Owns weight binding, per-layer workspaces, stage dispatch, TP communication and
CUDA Graph lifecycle behind one execution entry. Supports baseline RCCL and
candidate Host AR, optional QSA HC->prepare fusion, and optional Head Argmax
stage coexistence in the same graph.
"""
from __future__ import annotations

import ctypes
import os
import sys
import time
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.distributed as dist

from .buffers import BufferManager, DEFAULT_QSA_KW
from .comm import RcclComm, HostArComm, make_comm, stream_ptr
from .config import MonoRuntimeConfig
from .dispatch import RuntimeDispatcher
from .weights import WeightBinder, NATIVE_DIR

if str(NATIVE_DIR) not in sys.path:
    sys.path.insert(0, str(NATIVE_DIR))
import mono_engine as me  # noqa: E402
import real_weights as rw  # noqa: E402


def _make_lp_gdn(layer, hidden, prev_mlp, prev_inj, M: int):
    ha = me.HP()
    me._fill_hp(ha, hidden, prev_mlp, prev_inj, layer.wa, layer.hca)
    ha.M = M
    gp = layer._gdn_param()
    hm = me.HP()
    me._fill_hp(hm, layer.hca.ro, layer.gws.out, layer.hca.inj, layer.wm, layer.hcm)
    hm.M = M
    mp = layer._moe_param()
    lp = me.LP()
    lp.hc_attn = ha
    lp.gdn = gp
    lp.hc_mlp = hm
    lp.moe = mp
    lp.M = M
    return lp


def _make_qsa_params(layer, hidden, prev_mlp, prev_inj, M: int):
    ws = layer.qws
    w = layer.qw
    ha = me.HP()
    me._fill_hp(ha, hidden, prev_mlp, prev_inj, layer.wa, layer.hca)
    ha.M = M
    hm = me.HP()
    me._fill_hp(hm, layer.hca.ro, ws.out, layer.hca.inj, layer.wm, layer.hcm)
    hm.M = M
    mp = me.MP()
    mws = layer.mws
    mw = layer.mw
    mp.x = layer.hcm.bi.data_ptr()
    mp.w_router = mw.w_router.data_ptr()
    mp.w13 = mw.w13.data_ptr()
    mp.w2 = mw.w2.data_ptr()
    mp.logits = mws.logits.data_ptr()
    mp.eid = mws.eid.data_ptr()
    mp.wt = mws.wt.data_ptr()
    mp.H = mws.H.data_ptr()
    mp.gu = mws.gu.data_ptr()
    mp.out_partial = mws.out.data_ptr()
    mp.sync_cnt = mws.sc.data_ptr()
    mp.sync_rel = mws.sr.data_ptr()
    mp.mb_tag = mws.mb.data_ptr()
    mp.M = M
    mp.epoch_base = 0
    mp.w13_s = mw.w13_s.data_ptr()
    mp.w2_s = mw.w2_s.data_ptr()
    mp.wgate_s = mw.wgate_s.data_ptr()
    mp.Hs = mws.Hs.data_ptr()
    mp.gu_s = mws.gus.data_ptr()
    mp.sg = mws.sg.data_ptr()
    for attr in ("w_s_gate", "w_s_up", "w_s_down"):
        t = getattr(mw, attr, None)
        setattr(mp, attr, t.data_ptr() if t is not None else 0)
    lp = me.LP()
    lp.hc_attn = ha
    lp.hc_mlp = hm
    lp.moe = mp
    lp.M = M

    pp = me.PP()
    pp.x = layer.hca.bi.data_ptr()
    pp.w = w.w_qkv.data_ptr()
    pp.qn = w.q_norm.data_ptr()
    pp.kn = w.k_norm.data_ptr()
    pp.pos = ws.positions.data_ptr()
    pp.slot = ws.slots.data_ptr()
    pp.tmp = ws.kv_tmp.data_ptr()
    pp.qo = ws.qo.data_ptr()
    pp.go = ws.go.data_ptr()
    kptr, vptr, kvs = ws.cache_ptrs()
    pp.kc = kptr
    pp.vc = vptr
    pp.sc = ws.psc.data_ptr()
    pp.sr = ws.psr.data_ptr()
    pp.M = M
    pp.np = ws.main_pages
    pp.ps = ws.page_size
    pp.eps = 1e-6
    pp.theta = 1e7
    pp.rd = 64
    pp.kv_stride = kvs

    ip = me.IP()
    ip.x = layer.hca.bi.data_ptr()
    ip.w = w.w_qk.data_ptr()
    ip.qln = w.qln.data_ptr()
    ip.kln = w.kln.data_ptr()
    ip.pos = ws.positions.data_ptr()
    ip.req = ws.req.data_ptr()
    ip.seq = ws.seq.data_ptr()
    ip.qsl = ws.qsl.data_ptr()
    ip.bt = ws.idx_bt.data_ptr()
    ip.cc = ws.cc.data_ptr()
    ip.ring = ws.ring.data_ptr()
    ip.cslot = ws.cslot.data_ptr()
    ip.out = ws.idx.data_ptr()
    ip.qo = ws.iqo.data_ptr()
    ip.qkt = ws.qkt.data_ptr()
    ip.pool = ws.pool.data_ptr()
    ip.logits = ws.logits.data_ptr()
    ip.sk = ws.sk.data_ptr()
    ip.sc = ws.isc.data_ptr()
    ip.sr = ws.isr.data_ptr()
    ip.M = M
    ip.np = ws.idx_pages
    ip.ps = ws.page_size
    ip.ptw = ws.idx_ptw
    ip.nreq = ws.num_req
    ip.ringn = ws.ringn
    ip.cols = ws.cols
    ip.sortn = ws.sortn
    ip.eps = 1e-6
    ip.theta = 1e7

    cp_ = me.CP()
    cp_.q = ws.qo.data_ptr()
    cp_.k = kptr
    cp_.v = vptr
    cp_.idx = ws.idx.data_ptr()
    cp_.bt = ws.main_bt.data_ptr()
    cp_.t2r = ws.req.data_ptr()
    cp_.seq = ws.seq.data_ptr()
    cp_.out = ws.attn.data_ptr()
    cp_.gate = ws.go.data_ptr()
    cp_.w_o = w.w_o.data_ptr()
    cp_.gated = ws.gated.data_ptr()
    cp_.out_final = ws.out.data_ptr()
    cp_.part = ws.part.data_ptr()
    cp_.lse = ws.lse.data_ptr()
    cp_.sc = ws.csc.data_ptr()
    cp_.sr = ws.csr.data_ptr()
    cp_.M = M
    cp_.nh = 8
    cp_.qdim = 2048
    cp_.topk = 2051
    cp_.np = ws.main_pages
    cp_.ps = ws.page_size
    cp_.ptw = ws.main_ptw
    cp_.nreq = ws.num_req
    cp_.scale = 256 ** -0.5
    cp_.sl2 = 256 ** -0.5 * 1.4426950408889634
    cp_.kv_stride = kvs
    return lp, ha, pp, ip, cp_


class MonoTargetRuntime:
    def __init__(
        self,
        cfg: MonoRuntimeConfig,
        *,
        rank: int,
        world: int,
        model_dir: str,
        libs: Dict,
        weight_binder: Optional[WeightBinder] = None,
        layer_indices: Optional[Iterable[int]] = None,
        tp_comm: Optional[str] = None,
        comm=None,
        device: Optional[torch.device] = None,
        qsa_kw: Optional[Dict] = None,
        label: str = "runtime",
        shm_name: Optional[str] = None,
    ):
        self.cfg = cfg
        self.rank = int(rank)
        self.world = int(world)
        self.M = int(cfg.m)
        self.libs = libs
        self.label = label
        self.device = device or torch.device("cuda:0")
        self.qsa_kw = dict(qsa_kw or DEFAULT_QSA_KW)
        self._start_t = time.time()

        if weight_binder is None:
            weight_binder = WeightBinder(model_dir, self.rank, self.device, tp=self.world, policy=cfg.weight_policy)
            self._owns_weights = True
        else:
            self._owns_weights = False
        self.weights = weight_binder

        if layer_indices is None:
            if cfg.layer_indices:
                layer_indices = [int(x) for x in cfg.layer_indices.split(",") if x.strip() != ""]
            else:
                layer_indices = list(range(cfg.layers))
        self.layer_indices = list(layer_indices)

        self.buffers = BufferManager(self.device, self.M, self.rank, self.qsa_kw)
        self.layers = []
        for idx in self.layer_indices:
            bundle = self.weights.bundle_for_layer(idx)
            if bundle["kind"] == "gdn":
                layer = me.GDNLayer(
                    self.device, self.M, bundle["attn"], bundle["moe"],
                    bundle["hc_attn"], bundle["hc_mlp"],
                )
            else:
                layer = me.QSALayer(
                    self.device, self.M, bundle["attn"], bundle["moe"],
                    me.QSAWorkspace(self.device, self.M, **self.qsa_kw),
                    bundle["hc_attn"], bundle["hc_mlp"],
                )
            layer.source_layer_index = idx
            self.layers.append(layer)

        h, pm, pi = self.buffers.initial_inputs()
        self.inputs = (h, pm, pi)
        self.params = self._build_chain_params()

        self.tp_comm = (tp_comm or cfg.tp_comm).lower()
        if comm is not None:
            self.comm = comm
        else:
            self.comm = make_comm(
                self.tp_comm, self.rank, self.M, libs,
                nt=cfg.host_ar_nt, shm_name=shm_name,
            )
        self.dispatcher = RuntimeDispatcher(
            use_host_ar=(getattr(self.comm, "name", "") == "hostar"),
            fuse_qsa_hc_prep=bool(cfg.qsa_hc_prep_fused),
        )
        self._head_holder: List = []
        torch.cuda.synchronize()

    @property
    def kind_schedule(self) -> List[str]:
        return ["qsa" if isinstance(l, me.QSALayer) else "gdn" for l in self.layers]

    def _build_chain_params(self):
        out = []
        h, pm, pi = self.inputs
        for layer in self.layers:
            if isinstance(layer, me.GDNLayer):
                out.append((_make_lp_gdn(layer, h, pm, pi, self.M), None, None, None, None))
            else:
                out.append(_make_qsa_params(layer, h, pm, pi, self.M))
            h, pm, pi = layer.hcm.ro, layer.mws.out, layer.hcm.inj
        return out

    def override_inputs(self, hidden: torch.Tensor, prev_mlp: torch.Tensor, prev_inj: torch.Tensor) -> None:
        self.inputs = (
            hidden.to(self.device, dtype=torch.bfloat16).contiguous(),
            prev_mlp.to(self.device, dtype=torch.bfloat16).contiguous(),
            prev_inj.to(self.device, dtype=torch.bfloat16).contiguous(),
        )
        self.params = self._build_chain_params()

    def reset(self) -> None:
        self.buffers.reset_layers(self.layers)

    def launch(self) -> None:
        st = stream_ptr()
        S = self.libs["split"]
        L = self.libs
        ev = self.dispatcher.stages
        for (lp, ha, pp, ip, cp_), layer in zip(self.params, self.layers):
            if isinstance(layer, me.GDNLayer):
                if S.q4_split_gdn_mixer_launch(ctypes.byref(lp), st) != 0:
                    raise RuntimeError(f"{self.label}: gdn mixer launch failed")
                ev.bump("gdn_mixer")
                self.comm.allreduce(layer.gws.out)
                ev.bump("ar")
                if S.q4_split_moe_launch(ctypes.byref(lp), st) != 0:
                    raise RuntimeError(f"{self.label}: gdn moe launch failed")
                ev.bump("moe")
                self.comm.allreduce(layer.mws.out)
                ev.bump("ar")
            else:
                if self.dispatcher.fuse_qsa_hc_prep:
                    rc = L["fused_qsa_hc_prep"].q4_qsa_hc_prep_launch(ctypes.byref(ha), ctypes.byref(pp), st)
                    if rc != 0:
                        raise RuntimeError(f"{self.label}: qsa hc+prep fused launch failed rc={rc}")
                    ev.bump("qsa_hc_prep_fused")
                else:
                    if S.q4_split_hc_launch(ctypes.byref(ha), st) != 0:
                        raise RuntimeError(f"{self.label}: qsa hc launch failed")
                    ev.bump("qsa_hc")
                    if L["qsa_prep"].q4_qsa_prepare_launch(ctypes.byref(pp), st) != 0:
                        raise RuntimeError(f"{self.label}: qsa prepare launch failed")
                    ev.bump("qsa_prep")
                if L["qsa_idx"].q4_qsa_indexer_launch(ctypes.byref(ip), st) != 0:
                    raise RuntimeError(f"{self.label}: qsa indexer launch failed")
                ev.bump("qsa_idx")
                if L["qsa_ct"].q4_qsa_core_tail_launch(ctypes.byref(cp_), st) != 0:
                    raise RuntimeError(f"{self.label}: qsa core_tail launch failed")
                ev.bump("qsa_ct")
                self.comm.allreduce(layer.qws.out)
                ev.bump("ar")
                if S.q4_split_moe_launch(ctypes.byref(lp), st) != 0:
                    raise RuntimeError(f"{self.label}: qsa moe launch failed")
                ev.bump("moe")
                self.comm.allreduce(layer.mws.out)
                ev.bump("ar")

    def outputs(self) -> Dict[str, torch.Tensor]:
        last = self.layers[-1]
        return {
            "hidden": last.hcm.ro.clone(),
            "prev_mlp": last.mws.out.clone(),
            "prev_inj": last.hcm.inj.clone(),
        }

    def static_launch_plan(self) -> Dict:
        kinds = self.kind_schedule
        n_gdn = kinds.count("gdn")
        n_qsa = kinds.count("qsa")
        plan = {
            "layers": len(kinds),
            "gdn_layers": n_gdn,
            "qsa_layers": n_qsa,
            "tp_comm": self.tp_comm,
            "qsa_hc_prep_fused": self.dispatcher.fuse_qsa_hc_prep,
            "kernels_per_step": 2 * n_gdn + (4 if self.dispatcher.fuse_qsa_hc_prep else 5) * n_qsa,
            "allreduce_calls_per_step": 2 * len(kinds),
            "allreduce_elements_per_step": 2 * len(kinds) * self.M * 2048,
        }
        return plan

    def launch_with_head(self, head_weight: torch.Tensor, head_module):
        self.launch()
        res = head_module.head_argmax(self.layers[-1].mws.out, head_weight)
        if res is None:
            raise RuntimeError("head_argmax precondition failed")
        self._head_holder.append(res)
        return res

    def release(self, keep_weights: bool = True) -> None:
        self.params = []
        self.layers = []
        self.buffers = None
        if not keep_weights and self._owns_weights:
            try:
                self.weights.close()
            except Exception:
                pass
        torch.cuda.empty_cache()