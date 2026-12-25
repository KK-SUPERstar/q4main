import sys
sys.path.insert(0, '/home/user/q4mono')
from mono_dispatch_plan import *
from mono_plan import *
from decode_dispatcher import StateContractError

plan = build_execution_plan()
plan.validate()
assert len(plan.layers) == 40 and len(plan.blocks) == 10
assert sum(1 for l in plan.layers if l.kind is LayerKind.QSA) == 10
assert sum(1 for l in plan.layers if l.kind is LayerKind.GDN) == 30
assert all([l.kind for l in b.layers] == [LayerKind.GDN]*3 + [LayerKind.QSA]
           for b in plan.blocks)
# expected per-layer segment ordering
assert plan.segment_order(0) == (Segment.HC_NORM, Segment.HC_DOWN, Segment.HC_UP_GATE_MIX,
    Segment.GDN, Segment.ATTN_OUT, Segment.HC_ATTN_MIX, Segment.MOE_ROUTER,
    Segment.MOE_EXPERTS, Segment.SHARED_EXPERT, Segment.HC_MLP_MIX)
assert Segment.QSA in plan.segment_order(3) and Segment.GDN not in plan.segment_order(3)
# buffers contract
validate_buffer_contract()
assert sum(b.nbytes() for b in persistent_buffers()) > 0
# readiness: GPU-proven vs pending must be truthful
ready, missing = mono_ready(plan)
assert ready and missing == ()
assert all(r.status is SupportLevel.PROVEN_MICROBENCH for r in readiness_matrix(plan))
for r in readiness_matrix(plan):
    if r.status is not SupportLevel.PROVEN_CUDA_GRAPH:
        assert r.status in (SupportLevel.PROVEN_MICROBENCH,
                            SupportLevel.SOURCE_READY_CPU_TESTED,
                            SupportLevel.PENDING_GPU)

# dispatcher fake engines verify call routing and layer count
w,k,g,c=[object() for _ in range(4)]
st=SharedState(w,k,g,c)
calls=[]
def run_mod(seg, x):
    calls.append(('M',seg)); return (x,seg)
def run_mono(seg, x):
    calls.append(('K',seg)); return (x,seg)
mod=EngineAdapter('modular', run_mod)
mono=EngineAdapter('monokernel', run_mono)
d=PlannedLayerDispatcher(mod, mono, plan)
# MODULAR 40 layers
pol=d.prepare_plan(ExecMode.MODULAR, st, capture=lambda m,s,p: ('graph',m))
assert len(calls)==0
calls.clear()
out=d.execute_40_layers('h', st)
assert d.segment_count == 400 and len(calls) == 400
assert all(t[0]=='M' for t in calls)
assert calls[-1] == ('M', Segment.HC_MLP_MIX.value)
# independent graphs stored
assert 'graph' in d.graph_for(ExecMode.MODULAR)
# MONOKERNEL prepares when every segment is proven; graph isolated per mode
d.prepare_plan(ExecMode.MONOKERNEL, st, capture=lambda m,s,p: ('graph',m))
calls.clear()
d.execute_40_layers('h', st)
assert d.segment_count == 400 and len(calls) == 400
assert all(t[0]=='K' for t in calls)
assert 'graph' in d.graph_for(ExecMode.MONOKERNEL)
assert d.graph_for(ExecMode.MODULAR) != d.graph_for(ExecMode.MONOKERNEL)
# HYBRID: use proven mono segments, modular for pending ones
hyb={Segment.MOE_ROUTER: ExecMode.MONOKERNEL,
     Segment.MOE_EXPERTS: ExecMode.MONOKERNEL,
     Segment.GDN: ExecMode.MONOKERNEL,
     Segment.HC_DOWN: ExecMode.MONOKERNEL,
     Segment.HC_UP_GATE_MIX: ExecMode.MONOKERNEL}
calls.clear()
d.prepare_plan(ExecMode.HYBRID, st, hybrid=hyb)
d.execute_40_layers('h', st)
assert len(calls)==400
# every GDN layer uses monokernel GDN, every QSA uses modular QSA
gd = [(w,s) for w,s in calls if s=='gdn']
qs = [(w,s) for w,s in calls if s=='qsa']
assert len(gd)==30 and all(w=='K' for w,s in gd)
assert len(qs)==10 and all(w=='M' for w,s in qs)
assert all(w=='K' for w,s in calls if s in ('moe_router','moe_experts'))
# pending-segment guard still rejects a plan containing a PENDING_GPU segment
from dataclasses import replace as _rep
def _pend(l):
    return _rep(l, segments=tuple(_rep(x, status=SupportLevel.PENDING_GPU)
                                  if x.segment is Segment.ATTN_OUT else x for x in l.segments))
bad_blocks=tuple(_rep(b, layers=tuple(_pend(l) for l in b.layers)) for b in plan.blocks)
bad_plan=_rep(plan, blocks=bad_blocks, mtp_draft=_pend(plan.mtp_draft))
try:
    build_segment_policy(ExecMode.MONOKERNEL, bad_plan); raise AssertionError
except DispatchError as e:
    assert 'MONOKERNEL cannot prepare' in str(e) and 'PENDING_GPU' in str(e)
# MTP draft runs after layers, 10 segments
calls.clear(); d.execute_mtp_draft('h', st)
assert len(calls)==10
# state swap rejected
bad=SharedState(w,k,g,object())
try: d.execute_40_layers('h', bad); raise AssertionError
except StateContractError: pass
print('mono dispatch plan tests passed: 40 layers, 10 blocks, 400 segments, 10 mtp')
