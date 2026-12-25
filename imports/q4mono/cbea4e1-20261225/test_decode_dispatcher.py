import sys
sys.path.insert(0, '/home/user/q4mono')
from decode_dispatcher import *
w,k,g,c=[object() for _ in range(4)]
st=SharedState(w,k,g,c)
calls=[]
mod=EngineAdapter('modular', lambda s,p: calls.append(('mod',s)) or ('mod',s))
mono=EngineAdapter('monokernel', lambda s,p: calls.append(('mono',s)) or ('mono',s), supports=lambda s: s in ('moe_gate_up','moe_down'))
d=UnifiedDecodeDispatcher(mod, mono, {'moe_gate_up': SegmentDecision('moe_gate_up', ExecMode.MONOKERNEL, 'mono_v1')})
d.prepare(ExecMode.HYBRID, st, segments=('gdn','moe_gate_up'))
assert d.execute_segment('gdn', None, st)==('mod','gdn')
assert d.execute_segment('moe_gate_up', None, st)==('mono','moe_gate_up')
try:
    d.prepare(ExecMode.MONOKERNEL, st, segments=('gdn',)); raise AssertionError
except DispatchError: pass
st2=SharedState(w,k,g,object())
try:
    d.execute_segment('gdn', None, st2); raise AssertionError
except StateContractError: pass
print('dispatcher tests passed')
