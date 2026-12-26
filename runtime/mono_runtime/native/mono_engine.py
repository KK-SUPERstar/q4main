"""mono_engine.py — host orchestrator for the gfx936 Monokernel layer segments.

Runs device-proven persistent kernels for:
  * GDN layer: HC(attn) + GDN(local partial) -> RCCL allreduce ->
               HC(mlp) + MoE+Shared(local partial) -> RCCL allreduce
  * QSA layer: HC(attn) -> qsa_prepare + qsa_indexer + qsa_core_tail(local partial)
               -> RCCL allreduce -> HC(mlp)+MoE+Shared -> RCCL allreduce
All device buffers are persistent per layer; only pointers in ctypes params change.
"""
import ctypes, math, os, torch

# ---- ctypes parameter layouts (must match .hip structs exactly) ----
class HP(ctypes.Structure):
    _fields_=[("residual",ctypes.c_void_p),("prev_block",ctypes.c_void_p),("prev_inj",ctypes.c_void_p),
              ("norm_w",ctypes.c_void_p),("w_down",ctypes.c_void_p),("w_up",ctypes.c_void_p),
              ("residual_out",ctypes.c_void_p),("xn",ctypes.c_void_p),("lora",ctypes.c_void_p),
              ("injection",ctypes.c_void_p),("block_input",ctypes.c_void_p),
              ("sync_cnt",ctypes.c_void_p),("sync_rel",ctypes.c_void_p),
              ("M",ctypes.c_int),("has_prev",ctypes.c_int),("eps",ctypes.c_float),("lora_ld",ctypes.c_int)]
class GP(ctypes.Structure):
    _fields_=[("x",ctypes.c_void_p),("w_qkvz",ctypes.c_void_p),("w_ba",ctypes.c_void_p),
              ("w_conv",ctypes.c_void_p),("b_conv",ctypes.c_void_p),("A_log",ctypes.c_void_p),("dt_bias",ctypes.c_void_p),
              ("conv_state",ctypes.c_void_p),("ssm_state",ctypes.c_void_p),("conv_cand",ctypes.c_void_p),("ssm_cand",ctypes.c_void_p),
              ("norm_w",ctypes.c_void_p),("w_out",ctypes.c_void_p),
              ("qkvz",ctypes.c_void_p),("ba",ctypes.c_void_p),("conv_out",ctypes.c_void_p),
              ("core_out",ctypes.c_void_p),("norm_out",ctypes.c_void_p),("out_partial",ctypes.c_void_p),
              ("sync_cnt",ctypes.c_void_p),("sync_rel",ctypes.c_void_p),
              ("slot",ctypes.c_int),("ssm_stride",ctypes.c_int),("conv_stride",ctypes.c_int),
              ("eps",ctypes.c_float),("scale",ctypes.c_float),("epoch_base",ctypes.c_int),
              ("state_bf16",ctypes.c_int),("M",ctypes.c_int),("accepted",ctypes.c_int),("accepted_dev",ctypes.c_void_p)]
class MP(ctypes.Structure):
    _fields_=[("x",ctypes.c_void_p),("w_router",ctypes.c_void_p),("w13",ctypes.c_void_p),("w2",ctypes.c_void_p),
              ("logits",ctypes.c_void_p),("eid",ctypes.c_void_p),("wt",ctypes.c_void_p),("H",ctypes.c_void_p),("gu",ctypes.c_void_p),
              ("out_partial",ctypes.c_void_p),("sync_cnt",ctypes.c_void_p),("sync_rel",ctypes.c_void_p),("mb_tag",ctypes.c_void_p),
              ("M",ctypes.c_int),("epoch_base",ctypes.c_int),
              ("w13_s",ctypes.c_void_p),("w2_s",ctypes.c_void_p),("wgate_s",ctypes.c_void_p),
              ("Hs",ctypes.c_void_p),("gu_s",ctypes.c_void_p),("sg",ctypes.c_void_p),
              ("w_s_gate",ctypes.c_void_p),("w_s_up",ctypes.c_void_p),("w_s_down",ctypes.c_void_p)]
class LP(ctypes.Structure):
    _fields_=[("hc_attn",HP),("gdn",GP),("hc_mlp",HP),("moe",MP),("M",ctypes.c_int)]
class PC(ctypes.Structure):
    _fields_=[("hdata",ctypes.c_void_p),("hflags",ctypes.c_void_p),("rank",ctypes.c_int),("gen",ctypes.c_int),("enabled",ctypes.c_int)]
class PP(ctypes.Structure):
    _fields_=[("x",ctypes.c_void_p),("w",ctypes.c_void_p),("qn",ctypes.c_void_p),("kn",ctypes.c_void_p),
              ("pos",ctypes.c_void_p),("slot",ctypes.c_void_p),("tmp",ctypes.c_void_p),("qo",ctypes.c_void_p),("go",ctypes.c_void_p),
              ("kc",ctypes.c_void_p),("vc",ctypes.c_void_p),("sc",ctypes.c_void_p),("sr",ctypes.c_void_p),
              ("M",ctypes.c_int),("np",ctypes.c_int),("ps",ctypes.c_int),("eps",ctypes.c_float),("theta",ctypes.c_float),("rd",ctypes.c_int),("kv_stride",ctypes.c_int)]
class IP(ctypes.Structure):
    _fields_=[("x",ctypes.c_void_p),("w",ctypes.c_void_p),("qln",ctypes.c_void_p),("kln",ctypes.c_void_p),
              ("pos",ctypes.c_void_p),("req",ctypes.c_void_p),("seq",ctypes.c_void_p),("qsl",ctypes.c_void_p),("bt",ctypes.c_void_p),
              ("cc",ctypes.c_void_p),("ring",ctypes.c_void_p),("cslot",ctypes.c_void_p),("out",ctypes.c_void_p),
              ("qo",ctypes.c_void_p),("qkt",ctypes.c_void_p),("pool",ctypes.c_void_p),("logits",ctypes.c_void_p),("sk",ctypes.c_void_p),
              ("sc",ctypes.c_void_p),("sr",ctypes.c_void_p),
              ("M",ctypes.c_int),("np",ctypes.c_int),("ps",ctypes.c_int),("ptw",ctypes.c_int),("nreq",ctypes.c_int),
              ("ringn",ctypes.c_int),("cols",ctypes.c_int),("sortn",ctypes.c_int),("eps",ctypes.c_float),("theta",ctypes.c_float)]
class CP(ctypes.Structure):
    _fields_=[("q",ctypes.c_void_p),("k",ctypes.c_void_p),("v",ctypes.c_void_p),("idx",ctypes.c_void_p),
              ("bt",ctypes.c_void_p),("t2r",ctypes.c_void_p),("seq",ctypes.c_void_p),("out",ctypes.c_void_p),
              ("gate",ctypes.c_void_p),("w_o",ctypes.c_void_p),("gated",ctypes.c_void_p),("out_final",ctypes.c_void_p),
              ("part",ctypes.c_void_p),("lse",ctypes.c_void_p),("sc",ctypes.c_void_p),("sr",ctypes.c_void_p),
              ("M",ctypes.c_int),("nh",ctypes.c_int),("qdim",ctypes.c_int),("topk",ctypes.c_int),("np",ctypes.c_int),
              ("ps",ctypes.c_int),("ptw",ctypes.c_int),("nreq",ctypes.c_int),("scale",ctypes.c_float),("sl2",ctypes.c_float),("kv_stride",ctypes.c_int)]

_LIBS = {}
def load_libs():
    if _LIBS: return _LIBS
    L = {}
    split_path = os.environ.get('Q4_MONO_SPLIT_LIB', '/workspace/build/libq4layersplit.so')
    for name, path in [('split', split_path),
                       ('qsa_prep','/workspace/build/libq4qsaprepare.so'),
                       ('qsa_idx','/workspace/build/libq4qsaindex.so'),
                       ('qsa_ct','/workspace/build/libq4qsacoretail.so')]:
        lib = ctypes.CDLL(path); L[name] = lib
    L['split'].q4_split_hc_launch.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
    for nm in ('q4_hc_s0_launch','q4_hc_s2_launch'):
        getattr(L['split'],nm).argtypes=[ctypes.c_void_p,ctypes.c_void_p]
    L['split'].q4_split_gdn_mixer_launch.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
    L['split'].q4_split_moe_launch.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
    for nm in ('q4_split_hc_ar_launch','q4_split_gdn_mixer_ar_launch','q4_split_moe_ar_launch'):
        getattr(L['split'],nm).argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p]
    L['split'].q4_peer_allreduce_launch.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
    L['qsa_prep'].q4_qsa_prepare_launch.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
    L['qsa_idx'].q4_qsa_indexer_launch.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
    L['qsa_ct'].q4_qsa_core_tail_launch.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
    _LIBS.update(L); return L

def stream_ptr():
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

class PeerComm:
    """Two-rank allreduce over shared host pinned memory (GPU glc-coherent across PCIe, ~12us per 6144-bf16).
    Data + flags live in /dev/shm shared page registered with hipHostRegister; host only bumps gen."""
    def __init__(self, rank, maxn=8192, shm_name=None):
        import mmap, torch.distributed as dist
        self.rank=rank; self.gen=0; self.maxn=maxn
        name=shm_name or os.environ.get('Q4_PEER_SHM') or ('q4peer_'+os.environ.get('MASTER_PORT','29500'))
        path='/dev/shm/'+name
        SZ=131072
        fd=os.open(path, os.O_CREAT|os.O_RDWR, 0o666)
        os.ftruncate(fd, SZ)
        self._mm=mmap.mmap(fd, SZ, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ|mmap.PROT_WRITE); os.close(fd)
        self._buf=(ctypes.c_char*SZ).from_buffer(self._mm); self._base=ctypes.addressof(self._buf)
        for i in range(0,SZ,4): ctypes.cast(self._base+i,ctypes.POINTER(ctypes.c_int))[0]=0
        torch.cuda.synchronize()
        if dist.is_initialized(): dist.barrier()
        else:
            bpath='/tmp/q4peer_barrier_'+name+'_r%d'%rank
            open(bpath,'w').write('1')
            other='/tmp/q4peer_barrier_'+name+'_r%d'%(1-rank)
            import time
            for _ in range(600):
                if os.path.exists(other): break
                time.sleep(0.05)
        lib=ctypes.CDLL('/opt/dtk/lib/libamdhip64.so')
        lib.hipHostRegister.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_uint]
        lib.hipHostGetDevicePointer.argtypes=[ctypes.POINTER(ctypes.c_void_p),ctypes.c_void_p,ctypes.c_uint]
        rc=lib.hipHostRegister(ctypes.c_void_p(self._base),SZ,3); assert rc==0,('hipHostRegister',rc)
        self._dptr=ctypes.c_void_p()
        rc=lib.hipHostGetDevicePointer(ctypes.byref(self._dptr),ctypes.c_void_p(self._base),0); assert rc==0,('hipHostGetDevicePointer',rc)
        if dist.is_initialized(): dist.barrier()
        self.pc=PC(hdata=self._dptr.value, hflags=self._dptr.value+65536, rank=rank, gen=0, enabled=1)
    def next_gen(self):
        self.gen+=1; self.pc.gen=self.gen; return self.gen

def bf(dev, shape, scale=1.0, seed=None):
    if seed is not None: torch.manual_seed(seed)
    return (torch.randn(*shape, device=dev) * scale).to(torch.bfloat16).contiguous()

class HCWorkspace:
    def __init__(self, dev, M):
        self.ro=torch.zeros(M,8192,dtype=torch.bfloat16,device=dev)
        self.xn=torch.zeros(M,8192,dtype=torch.bfloat16,device=dev)
        self.lora=torch.zeros(M,256,dtype=torch.bfloat16,device=dev)
        self.inj=torch.zeros(M,4,dtype=torch.bfloat16,device=dev)
        self.bi=torch.zeros(M,2048,dtype=torch.bfloat16,device=dev)
        self.sc=torch.zeros(1,dtype=torch.int32,device=dev)
        self.sr=torch.zeros(1,dtype=torch.int32,device=dev)

class HCWeights:
    def __init__(self, dev, seed=None):
        self.norm=bf(dev,(8192,),0.1,seed); self.norm.add_(1.0); self.norm=self.norm.to(torch.bfloat16).contiguous() if False else self.norm
        # norm should be 1+0.1*randn
        torch.manual_seed(seed if seed is not None else 0)
        self.norm=(1.0+0.1*torch.randn(8192,device=dev)).to(torch.bfloat16).contiguous()
        self.w_down=(torch.randn(272,8192,device=dev)*0.02).to(torch.bfloat16).contiguous()
        self.w_up=(torch.randn(8192,256,device=dev)*0.02).to(torch.bfloat16).contiguous()

class MoEWeights:
    def __init__(self, dev, seed=None):
        torch.manual_seed(seed if seed is not None else 1)
        E,K,I,GN,HID=256,8,256,512,2048
        self.w_router=(torch.randn(E,HID,device=dev)*0.05).to(torch.bfloat16).contiguous()
        self.w13=(torch.randn(E,GN,HID,device=dev)*0.02).to(torch.bfloat16).contiguous()
        self.w2=(torch.randn(E,HID,I,device=dev)*0.02).to(torch.bfloat16).contiguous()
        self.w13_s=(torch.randn(GN,HID,device=dev)*0.02).to(torch.bfloat16).contiguous()
        self.w2_s=(torch.randn(HID,I,device=dev)*0.02).to(torch.bfloat16).contiguous()
        self.wgate_s=(torch.randn(1,HID,device=dev)*0.05).to(torch.bfloat16).contiguous()
        self.w_s_gate=None; self.w_s_up=None; self.w_s_down=None
class MoEWorkspace:
    def __init__(self, dev, M):
        E,K,I,GN,HID=256,8,256,512,2048
        self.logits=torch.zeros(M,E,dtype=torch.float32,device=dev)
        self.eid=torch.zeros(M*K,dtype=torch.int32,device=dev)
        self.wt=torch.zeros(M*K,dtype=torch.float32,device=dev)
        self.H=torch.zeros(M*K,GN,dtype=torch.bfloat16,device=dev)
        self.gu=torch.zeros(M*K,I,dtype=torch.bfloat16,device=dev)
        self.out=torch.zeros(M,HID,dtype=torch.bfloat16,device=dev)  # local partial
        self.Hs=torch.zeros(M,GN,dtype=torch.bfloat16,device=dev)
        self.gus=torch.zeros(M,I,dtype=torch.bfloat16,device=dev)
        self.sg=torch.zeros(M,dtype=torch.float32,device=dev)
        self.mb=torch.zeros(48,dtype=torch.int32,device=dev)
        self.sc=torch.zeros(1,dtype=torch.int32,device=dev)
        self.sr=torch.zeros(1,dtype=torch.int32,device=dev)

class GDNWeights:
    def __init__(self, dev, seed=None):
        torch.manual_seed(seed if seed is not None else 2)
        HID,KEY,VAL,HV,D,QKVZ,QKV,BA=2048,1024,2048,16,128,6144,4096,32
        self.w_qkvz=(torch.randn(QKVZ,HID,device=dev)*0.02).to(torch.bfloat16).contiguous()
        self.w_ba=(torch.randn(BA,HID,device=dev)*0.02).to(torch.bfloat16).contiguous()
        self.w_conv=(torch.randn(QKV,4,device=dev)*0.2).to(torch.bfloat16).contiguous()
        self.b_conv=(torch.randn(QKV,device=dev)*0.1).to(torch.bfloat16).contiguous()
        self.A_log=(torch.randn(HV,device=dev)*0.5).float().contiguous()
        self.dt_bias=(torch.randn(HV,device=dev)*0.3).float().contiguous()
        self.norm_w=(1.0+torch.randn(D,device=dev)*0.1).to(torch.bfloat16).contiguous()
        self.w_out=(torch.randn(HID,VAL,device=dev)*0.02).to(torch.bfloat16).contiguous()
class GDNWorkspace:
    def __init__(self, dev, M):
        HID,QKV,VAL,QKVZ,BA,HV,D=2048,4096,2048,6144,32,16,128
        self.qkvz=torch.zeros(M,QKVZ,dtype=torch.bfloat16,device=dev)
        self.ba=torch.zeros(M,BA,dtype=torch.bfloat16,device=dev)
        self.conv_out=torch.zeros(M,QKV,dtype=torch.bfloat16,device=dev)
        self.core_out=torch.zeros(M,VAL,dtype=torch.bfloat16,device=dev)
        self.norm_out=torch.zeros(M,VAL,dtype=torch.bfloat16,device=dev)
        self.out=torch.zeros(M,HID,dtype=torch.bfloat16,device=dev)  # local partial
        self.conv_state=torch.zeros(1,QKV,3,dtype=torch.float32,device=dev)
        self.ssm_state=torch.zeros(1,HV,D,D,dtype=torch.float32,device=dev)
        self.sc=torch.zeros(1,dtype=torch.int32,device=dev)
        self.sr=torch.zeros(1,dtype=torch.int32,device=dev)

def _fill_hp(p, res, prev_block, prev_inj, hcw, hcwsp):
    p.residual=res.data_ptr() if res is not None else 0
    p.prev_block=prev_block.data_ptr() if prev_block is not None else 0
    p.prev_inj=prev_inj.data_ptr() if prev_inj is not None else 0
    p.norm_w=hcw.norm.data_ptr(); p.w_down=hcw.w_down.data_ptr(); p.w_up=hcw.w_up.data_ptr()
    p.residual_out=hcwsp.ro.data_ptr(); p.xn=hcwsp.xn.data_ptr(); p.lora=hcwsp.lora.data_ptr()
    p.injection=hcwsp.inj.data_ptr(); p.block_input=hcwsp.bi.data_ptr()
    p.sync_cnt=hcwsp.sc.data_ptr(); p.sync_rel=hcwsp.sr.data_ptr()
    p.M=-1; p.has_prev=1 if prev_block is not None else 0; p.eps=1e-6; p.lora_ld=256

class GDNLayer:
    def __init__(self, dev, M, weights, moe_w, hc_attn_w=None, hc_mlp_w=None, moe_ws=None):
        self.dev=dev; self.M=M
        self.wa=hc_attn_w or HCWeights(dev, 10)
        self.wm=hc_mlp_w or HCWeights(dev, 11)
        self.gw=weights; self.mw=moe_w
        self.hca=HCWorkspace(dev,M); self.hcm=HCWorkspace(dev,M)
        self.gws=GDNWorkspace(dev,M); self.mws=moe_ws or MoEWorkspace(dev,M)
        for p in (self.hca,self.hcm,self.gws,self.mws):
            p.sc.zero_(); p.sr.zero_()
        self.lp=LP()
    def _gdn_param(self):
        p=GP(); ws=self.gws; w=self.gw
        p.x=self.hca.bi.data_ptr(); p.w_qkvz=w.w_qkvz.data_ptr(); p.w_ba=w.w_ba.data_ptr()
        p.w_conv=w.w_conv.data_ptr(); p.b_conv=w.b_conv.data_ptr(); p.A_log=w.A_log.data_ptr(); p.dt_bias=w.dt_bias.data_ptr()
        p.conv_state=ws.conv_state.data_ptr(); p.ssm_state=ws.ssm_state.data_ptr(); p.conv_cand=0; p.ssm_cand=0
        p.norm_w=w.norm_w.data_ptr(); p.w_out=w.w_out.data_ptr()
        p.qkvz=ws.qkvz.data_ptr(); p.ba=ws.ba.data_ptr(); p.conv_out=ws.conv_out.data_ptr()
        p.core_out=ws.core_out.data_ptr(); p.norm_out=ws.norm_out.data_ptr(); p.out_partial=ws.out.data_ptr()
        p.sync_cnt=ws.sc.data_ptr(); p.sync_rel=ws.sr.data_ptr()
        p.slot=0; p.ssm_stride=16*128*128; p.conv_stride=4096*3; p.eps=1e-6; p.scale=128**-0.5
        p.epoch_base=0; p.state_bf16=0; p.M=self.M; p.accepted=self.M; p.accepted_dev=0
        st = getattr(self, 'state', None)
        if st is not None:
            st.fill_gdn_param(p)
        return p
    def bind_state(self, state):
        """Bind a RealGDNState (committed/candidate slots) for this layer."""
        if state.M != self.M:
            raise ValueError(f"state M={state.M} != layer M={self.M}")
        self.state = state
        return self
    def _moe_param(self):
        p=MP(); ws=self.mws; w=self.mw
        p.x=self.hcm.bi.data_ptr(); p.w_router=w.w_router.data_ptr(); p.w13=w.w13.data_ptr(); p.w2=w.w2.data_ptr()
        p.logits=ws.logits.data_ptr(); p.eid=ws.eid.data_ptr(); p.wt=ws.wt.data_ptr(); p.H=ws.H.data_ptr(); p.gu=ws.gu.data_ptr()
        p.out_partial=ws.out.data_ptr(); p.sync_cnt=ws.sc.data_ptr(); p.sync_rel=ws.sr.data_ptr(); p.mb_tag=ws.mb.data_ptr()
        p.M=self.M; p.epoch_base=0
        p.w13_s=w.w13_s.data_ptr(); p.w2_s=w.w2_s.data_ptr(); p.wgate_s=w.wgate_s.data_ptr()
        p.Hs=ws.Hs.data_ptr(); p.gu_s=ws.gus.data_ptr(); p.sg=ws.sg.data_ptr()
        for attr, field in (('w_s_gate','w_s_gate'),('w_s_up','w_s_up'),('w_s_down','w_s_down')):
            t = getattr(w, attr, None)
            setattr(p, field, t.data_ptr() if t is not None else 0)
        return p
    def mixer(self, hidden, prev_mlp, prev_inj, ar=None):
        L=load_libs()['split']; st=stream_ptr(); M=self.M
        ha=HP(); _fill_hp(ha, hidden, prev_mlp, prev_inj, self.wa, self.hca); ha.M=M
        hp=HP(); _fill_hp(hp, self.hca.ro, None, None, self.wm, self.hcm); hp.M=M
        self.lp.hc_attn=ha; self.lp.gdn=self._gdn_param(); self.lp.hc_mlp=hp; self.lp.moe=self._moe_param(); self.lp.M=M
        if ar is not None:
            g=ar.next_gen(); rc=L.q4_split_gdn_mixer_ar_launch(ctypes.byref(self.lp), ctypes.byref(ar.pc), g, st)
        else:
            rc=L.q4_split_gdn_mixer_launch(ctypes.byref(self.lp), st)
        if rc!=0: raise RuntimeError(f'gdn mixer rc={rc}')
        return self.hca.ro, self.hca.inj, self.gws.out
    def mlp(self, residual_attn, attn_full, inj_attn, ar=None):
        L=load_libs()['split']; st=stream_ptr(); M=self.M
        hm=HP(); _fill_hp(hm, residual_attn, attn_full, inj_attn, self.wm, self.hcm); hm.M=M
        hp=HP(); _fill_hp(hp, self.hca.ro, None, None, self.wa, self.hca); hp.M=M
        # keep fields for layout; only hc_mlp + moe used by moe launcher
        self.lp.hc_mlp=hm; self.lp.moe=self._moe_param(); self.lp.M=M
        if ar is not None:
            g=ar.next_gen(); rc=L.q4_split_moe_ar_launch(ctypes.byref(self.lp), ctypes.byref(ar.pc), g, st)
        else:
            rc=L.q4_split_moe_launch(ctypes.byref(self.lp), st)
        if rc!=0: raise RuntimeError(f'gdn mlp rc={rc}')
        return self.hcm.ro, self.hcm.inj, self.mws.out

class QSAWeights:
    def __init__(self, dev, seed=None):
        torch.manual_seed(seed if seed is not None else 3)
        self.w_qkv=(torch.randn(4608,2048,device=dev)*0.02).to(torch.bfloat16).contiguous()
        self.q_norm=(torch.randn(256,device=dev)*0.05).to(torch.bfloat16).contiguous()
        self.k_norm=(torch.randn(256,device=dev)*0.05).to(torch.bfloat16).contiguous()
        self.w_qk=(torch.randn(640,2048,device=dev)*0.02).to(torch.bfloat16).contiguous()
        self.qln=(torch.randn(128,device=dev)*0.05).to(torch.bfloat16).contiguous()
        self.kln=(torch.randn(128,device=dev)*0.05).to(torch.bfloat16).contiguous()
        self.w_o=(torch.randn(2048,2048,device=dev)*0.02).to(torch.bfloat16).contiguous()
class QSAWorkspace:
    def __init__(self, dev, M, num_req=1, page_size=16, main_ptw=512, main_pages=520, idx_ptw=128, idx_pages=140, ringn=8):
        HID,NH,HD,IH,INH=2048,8,256,128,4
        self.kv_tmp=torch.zeros(M,4608,dtype=torch.bfloat16,device=dev)
        self.qo=torch.zeros(M,NH,HD,dtype=torch.bfloat16,device=dev)
        self.go=torch.zeros(M,NH,HD,dtype=torch.bfloat16,device=dev)
        self.kc=(torch.randn(main_pages,page_size,HD,device=dev)*0.2).to(torch.bfloat16).contiguous()
        self.vc=(torch.randn(main_pages,page_size,HD,device=dev)*0.2).to(torch.bfloat16).contiguous()
        self.ext_kv=None; self.kv_stride=0
        self.sc=torch.zeros(1,dtype=torch.int32,device=dev); self.sr=torch.zeros(1,dtype=torch.int32,device=dev)
        self.positions=torch.zeros(M,dtype=torch.int32,device=dev); self.slots=torch.zeros(M,dtype=torch.int32,device=dev)
        self.req=torch.zeros(M,dtype=torch.int32,device=dev); self.seq=torch.zeros(num_req,dtype=torch.int32,device=dev)
        self.qsl=torch.zeros(num_req+1,dtype=torch.int32,device=dev)
        self.main_bt=torch.zeros(num_req,main_ptw,dtype=torch.int32,device=dev)
        self.idx_bt=torch.zeros(num_req,idx_ptw,dtype=torch.int32,device=dev)
        self.cc=(torch.randn(idx_pages,page_size,IH,device=dev)*0.2).to(torch.bfloat16).contiguous()
        self.ring=torch.zeros(num_req,ringn,IH,dtype=torch.bfloat16,device=dev)
        self.cslot=torch.full((M,),-1,dtype=torch.int32,device=dev)
        self.idx=torch.zeros(M,2051,dtype=torch.int32,device=dev)
        self.iqo=torch.zeros(M,INH,IH,dtype=torch.bfloat16,device=dev)
        self.qkt=torch.zeros(M,640,dtype=torch.bfloat16,device=dev)
        self.pool=torch.zeros(M,IH,dtype=torch.bfloat16,device=dev)
        self.cols=idx_ptw*page_size; self.sortn=1
        while self.sortn<self.cols: self.sortn*=2
        self.logits=torch.zeros(M,self.cols,dtype=torch.float32,device=dev)
        self.sk=torch.zeros(M,self.sortn,dtype=torch.int64,device=dev)
        self.attn=torch.zeros(M,NH,HD,dtype=torch.bfloat16,device=dev)
        self.gated=torch.zeros(M,NH*HD,dtype=torch.bfloat16,device=dev)
        self.out=torch.zeros(M,2048,dtype=torch.bfloat16,device=dev)
        self.part=torch.zeros(M,240,NH,HD,dtype=torch.float32,device=dev)
        self.lse=torch.zeros(M,240,NH,dtype=torch.float32,device=dev)
        self.isc=torch.zeros(1,dtype=torch.int32,device=dev); self.isr=torch.zeros(1,dtype=torch.int32,device=dev)
        self.psc=torch.zeros(1,dtype=torch.int32,device=dev); self.psr=torch.zeros(1,dtype=torch.int32,device=dev)
        self.csc=torch.zeros(1,dtype=torch.int32,device=dev); self.csr=torch.zeros(1,dtype=torch.int32,device=dev)
        self.num_req=num_req; self.page_size=page_size; self.main_ptw=main_ptw; self.main_pages=main_pages
        self.idx_ptw=idx_ptw; self.idx_pages=idx_pages; self.ringn=ringn


def _qsa_bind_main_cache(self, kv_cache):
    """Bind vLLM QSA main KV cache [blocks, 1, page_size, 512] (K|V interleaved)."""
    if kv_cache.ndim != 4 or kv_cache.shape[1] != 1 or kv_cache.shape[3] != 512:
        raise ValueError(f"expect [blocks,1,page_size,512], got {tuple(kv_cache.shape)}")
    if kv_cache.dtype != torch.bfloat16 or not kv_cache.is_contiguous():
        raise ValueError("QSA main cache must be contiguous bf16")
    self.ext_kv = kv_cache
    self.main_pages = kv_cache.shape[0]
    self.page_size = kv_cache.shape[2]
    self.kv_stride = 512

def _qsa_cache_ptrs(self):
    if self.ext_kv is not None:
        base = self.ext_kv.data_ptr()
        return base, base + 256 * 2, 512
    return self.kc.data_ptr(), self.vc.data_ptr(), 0

QSAWorkspace.bind_main_cache = _qsa_bind_main_cache
QSAWorkspace.cache_ptrs = _qsa_cache_ptrs

class QSALayer:
    def __init__(self, dev, M, weights, moe_w, qws=None, hc_attn_w=None, hc_mlp_w=None, moe_ws=None):
        self.dev=dev; self.M=M; self.qw=weights; self.mw=moe_w
        self.wa=hc_attn_w or HCWeights(dev,20); self.wm=hc_mlp_w or HCWeights(dev,21)
        self.hca=HCWorkspace(dev,M); self.hcm=HCWorkspace(dev,M)
        self.qws=qws or QSAWorkspace(dev,M)
        self.mws=moe_ws or MoEWorkspace(dev,M)
        self.lp=LP()
        self.meta_bound=False; self._meta_refs=None
    def bind_meta(self, positions, slots, comp_slots, seq_lens, token_to_req, query_start_loc, copy=True):
        ws=self.qws
        items=[('positions',positions,M if False else ws.positions.numel()),
               ('slots',slots,ws.slots.numel()),('cslot',comp_slots,ws.cslot.numel()),
               ('seq',seq_lens,ws.seq.numel()),('req',token_to_req,ws.req.numel()),('qsl',query_start_loc,ws.qsl.numel())]
        if copy:
            for name,t,n in items:
                dst=getattr(ws,name)
                if t.dtype!=dst.dtype or t.numel()!=n:
                    raise ValueError(f'meta {name}: expect {dst.shape}/{dst.dtype}, got {tuple(t.shape)}/{t.dtype}')
                dst.copy_(t.reshape(dst.shape))
            self._meta_refs=None
        else:
            # zero-copy adoption: point workspace metadata at the step-level device tensors directly
            for name,t,n in items:
                if not t.is_cuda: raise ValueError(f'meta {name} must be CUDA tensor')
                if t.dtype!=torch.int32: raise ValueError(f'meta {name} must be int32')
                if not t.is_contiguous(): raise ValueError(f'meta {name} must be contiguous')
                if t.numel()!=n: raise ValueError(f'meta {name}: expect numel {n}, got {t.numel()}')
                setattr(ws,name,t.reshape(getattr(ws,name).shape))
            self._meta_refs=tuple(t for _,t,_ in items)
        self.meta_bound=True
    def mixer(self, hidden, prev_mlp, prev_inj, positions=None, slots=None, comp_slots=None, seq_lens=None, token_to_req=None, query_start_loc=None, ar=None, copy_meta=True):
        L=load_libs(); st=stream_ptr(); M=self.M; ws=self.qws; w=self.qw
        # 1) HC(attn)
        ha=HP(); _fill_hp(ha, hidden, prev_mlp, prev_inj, self.wa, self.hca); ha.M=M
        if ar is not None:
            g=ar.next_gen(); rc=L['split'].q4_split_hc_ar_launch(ctypes.byref(ha), ctypes.byref(ar.pc), g, st)
        else:
            rc=L['split'].q4_split_hc_launch(ctypes.byref(ha), st)
        if rc!=0: raise RuntimeError(f'hc launch rc={rc}')
        if positions is not None:
            self.bind_meta(positions, slots, comp_slots, seq_lens, token_to_req, query_start_loc, copy=copy_meta)
            if copy_meta:
                ws=self.qws
        elif not self.meta_bound:
            raise RuntimeError('QSA mixer called without metadata; call bind_meta() first')
        # 2) prepare
        pp=PP(w=q.w_qkv.data_ptr()) if False else PP()
        pp.x=self.hca.bi.data_ptr(); pp.w=w.w_qkv.data_ptr(); pp.qn=w.q_norm.data_ptr(); pp.kn=w.k_norm.data_ptr()
        pp.pos=ws.positions.data_ptr(); pp.slot=ws.slots.data_ptr(); pp.tmp=ws.kv_tmp.data_ptr(); pp.qo=ws.qo.data_ptr(); pp.go=ws.go.data_ptr()
        kptr, vptr, kvs = ws.cache_ptrs()
        pp.kc=kptr; pp.vc=vptr; pp.sc=ws.psc.data_ptr(); pp.sr=ws.psr.data_ptr()
        pp.M=M; pp.np=ws.main_pages; pp.ps=ws.page_size; pp.eps=1e-6; pp.theta=1e7; pp.rd=64; pp.kv_stride=kvs
        rc=L['qsa_prep'].q4_qsa_prepare_launch(ctypes.byref(pp), st)
        if rc!=0: raise RuntimeError(f'qsa prepare rc={rc}')
        # 3) indexer
        ip=IP(); ip.x=self.hca.bi.data_ptr(); ip.w=w.w_qk.data_ptr(); ip.qln=w.qln.data_ptr(); ip.kln=w.kln.data_ptr()
        ip.pos=ws.positions.data_ptr(); ip.req=ws.req.data_ptr(); ip.seq=ws.seq.data_ptr(); ip.qsl=ws.qsl.data_ptr(); ip.bt=ws.idx_bt.data_ptr()
        ip.cc=ws.cc.data_ptr(); ip.ring=ws.ring.data_ptr(); ip.cslot=ws.cslot.data_ptr(); ip.out=ws.idx.data_ptr()
        ip.qo=ws.iqo.data_ptr(); ip.qkt=ws.qkt.data_ptr(); ip.pool=ws.pool.data_ptr(); ip.logits=ws.logits.data_ptr(); ip.sk=ws.sk.data_ptr()
        ip.sc=ws.isc.data_ptr(); ip.sr=ws.isr.data_ptr()
        ip.M=M; ip.np=ws.idx_pages; ip.ps=ws.page_size; ip.ptw=ws.idx_ptw; ip.nreq=ws.num_req; ip.ringn=ws.ringn; ip.cols=ws.cols; ip.sortn=ws.sortn; ip.eps=1e-6; ip.theta=1e7
        rc=L['qsa_idx'].q4_qsa_indexer_launch(ctypes.byref(ip), st)
        if rc!=0: raise RuntimeError(f'qsa indexer rc={rc}')
        # 4) core + tail (local partial o_proj)
        kptr, vptr, kvs = ws.cache_ptrs()
        cp=CP(); cp.q=ws.qo.data_ptr(); cp.k=kptr; cp.v=vptr; cp.idx=ws.idx.data_ptr()
        cp.bt=ws.main_bt.data_ptr(); cp.t2r=ws.req.data_ptr(); cp.seq=ws.seq.data_ptr(); cp.out=ws.attn.data_ptr()
        cp.gate=ws.go.data_ptr(); cp.w_o=w.w_o.data_ptr(); cp.gated=ws.gated.data_ptr(); cp.out_final=ws.out.data_ptr()
        cp.part=ws.part.data_ptr(); cp.lse=ws.lse.data_ptr(); cp.sc=ws.csc.data_ptr(); cp.sr=ws.csr.data_ptr()
        cp.M=M; cp.nh=8; cp.qdim=2048; cp.topk=2051; cp.np=ws.main_pages; cp.ps=ws.page_size; cp.ptw=ws.main_ptw; cp.nreq=ws.num_req
        cp.scale=256**-0.5; cp.sl2=256**-0.5*1.4426950408889634; cp.kv_stride=kvs
        rc=L['qsa_ct'].q4_qsa_core_tail_launch(ctypes.byref(cp), st)
        if rc!=0: raise RuntimeError(f'qsa core_tail rc={rc}')
        return self.hca.ro, self.hca.inj, ws.out
    def mlp(self, residual_attn, attn_full, inj_attn, ar=None):
        L=load_libs()['split']; st=stream_ptr(); M=self.M
        hm=HP(); _fill_hp(hm, residual_attn, attn_full, inj_attn, self.wm, self.hcm); hm.M=M
        pa=HP(); _fill_hp(pa, self.hca.ro, None, None, self.wa, self.hca); pa.M=M
        self.lp.hc_attn=pa; self.lp.hc_mlp=hm
        # dummy gdn param (unused by moe launcher) but struct must be valid size
        gp=GP(); gp.M=M; self.lp.gdn=gp
        mp=MP(); ws=self.mws; w=self.mw
        mp.x=self.hcm.bi.data_ptr(); mp.w_router=w.w_router.data_ptr(); mp.w13=w.w13.data_ptr(); mp.w2=w.w2.data_ptr()
        mp.logits=ws.logits.data_ptr(); mp.eid=ws.eid.data_ptr(); mp.wt=ws.wt.data_ptr(); mp.H=ws.H.data_ptr(); mp.gu=ws.gu.data_ptr()
        mp.out_partial=ws.out.data_ptr(); mp.sync_cnt=ws.sc.data_ptr(); mp.sync_rel=ws.sr.data_ptr(); mp.mb_tag=ws.mb.data_ptr()
        mp.M=M; mp.epoch_base=0; mp.w13_s=w.w13_s.data_ptr(); mp.w2_s=w.w2_s.data_ptr(); mp.wgate_s=w.wgate_s.data_ptr()
        mp.Hs=ws.Hs.data_ptr(); mp.gu_s=ws.gus.data_ptr(); mp.sg=ws.sg.data_ptr()
        for attr in ('w_s_gate','w_s_up','w_s_down'):
            t=getattr(w, attr, None); setattr(mp, attr, t.data_ptr() if t is not None else 0)
        self.lp.moe=mp; self.lp.M=M
        if ar is not None:
            g=ar.next_gen(); rc=L.q4_split_moe_ar_launch(ctypes.byref(self.lp), ctypes.byref(ar.pc), g, st)
        else:
            rc=L.q4_split_moe_launch(ctypes.byref(self.lp), st)
        if rc!=0: raise RuntimeError(f'qsa mlp rc={rc}')
        return self.hcm.ro, self.hcm.inj, self.mws.out

def run_layer(layer, state, allreduce=None, ar=None):
    hidden, prev_mlp, prev_inj = state['hidden'], state['prev_mlp'], state['prev_inj']
    if isinstance(layer, GDNLayer):
        ro, inj, attn = layer.mixer(hidden, prev_mlp, prev_inj, ar=ar)
    else:
        # zero-copy adopt step-level device metadata (shared across layers); fall back to copy only if needed
        if state.get('positions') is not None:
            try:
                layer.bind_meta(state['positions'], state['slots'], state['comp_slots'],
                    state['seq_lens'], state['token_to_req'], state['query_start_loc'], copy=False)
            except ValueError:
                layer.bind_meta(state['positions'], state['slots'], state['comp_slots'],
                    state['seq_lens'], state['token_to_req'], state['query_start_loc'], copy=True)
        ro, inj, attn = layer.mixer(hidden, prev_mlp, prev_inj, ar=ar)
    if allreduce is not None: allreduce(attn)
    ro2, inj2, mlp = layer.mlp(ro, attn, inj, ar=ar)
    if allreduce is not None: allreduce(mlp)
    return {'hidden':ro2, 'prev_mlp':mlp, 'prev_inj':inj2,
            'positions':state['positions'], 'slots':state['slots'], 'comp_slots':state['comp_slots'],
            'seq_lens':state['seq_lens'], 'token_to_req':state['token_to_req'],
            'query_start_loc':state['query_start_loc']}

def run_sequence(layers, hidden, allreduce=None, ar=None, **meta):
    M=hidden.shape[0]; dev=hidden.device
    state={'hidden':hidden, 'prev_mlp':None, 'prev_inj':None,
           'positions':meta.get('positions'), 'slots':meta.get('slots'),
           'comp_slots':meta.get('comp_slots'), 'seq_lens':meta.get('seq_lens'),
           'token_to_req':meta.get('token_to_req'), 'query_start_loc':meta.get('query_start_loc')}
    for layer in layers:
        state=run_layer(layer, state, allreduce=allreduce, ar=ar)
    if ar is not None:
        g=ar.next_gen(); L=load_libs()['split']; M=hidden.shape[0]
        rc=L.q4_peer_allreduce_launch(ctypes.c_void_p(state['prev_mlp'].data_ptr()), ctypes.byref(ar.pc), M*2048, g, stream_ptr())
        if rc!=0: raise RuntimeError(f'peer final allreduce rc={rc}')
    return state
