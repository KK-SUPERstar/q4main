import sys
sys.path.insert(0,'/home/user/q4mono')
from decode_dispatcher import *
w,k,g,c=[object() for _ in range(4)]
st=SharedState(w,k,g,c)
log=[]
mod=EngineAdapter('modular', lambda s,p: log.append(('mod',s,p)) or p+('M',), run_layer=lambda p: p)
mono=EngineAdapter('monokernel', lambda s,p: log.append(('mono',s,p)) or p+('K',), supports=lambda s: s=='moe')
d=UnifiedDecodeDispatcher(mod,mono,{'moe':SegmentDecision('moe',ExecMode.MONOKERNEL,'mono_moe')})
for mode in (ExecMode.MODULAR, ExecMode.MONOKERNEL if False else ExecMode.HYBRID):
    pass
segs=('hc','gdn','moe')
captures=[]
d.prepare(ExecMode.HYBRID, st, segments=segs, capture=lambda m,s,p: captures.append(m) or object())
out=d.execute_layer((), st, segments=segs)
assert out==('M','M','K'), out
assert d.graph_for(ExecMode.HYBRID) is not None
d.prepare(ExecMode.MODULAR, st, segments=segs, capture=lambda m,s,p: object())
assert d.execute_layer((), st, segments=segs)==('M','M','M')
assert d._graphs[ExecMode.MODULAR] is not d._graphs[ExecMode.HYBRID]
# state swap rejected before any segment executes
bad=SharedState(w,k,g,object())
try:
    d.execute_layer((), bad, segments=segs); raise AssertionError
except StateContractError: pass
# monokernel mode must fail at prepare, never fall back at execute
try:
    d.prepare(ExecMode.MONOKERNEL, st, segments=segs); raise AssertionError
except DispatchError: pass
print('full dispatcher tests passed')
