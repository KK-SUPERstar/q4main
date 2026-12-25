import sys, torch
sys.path.insert(0, '/workspace/q4mono')
from types import SimpleNamespace as NS
import vllm_weight_alias as va
torch.manual_seed(1)
def lin(o,i,*rest): return NS(weight=torch.nn.Parameter(torch.randn(o,i,dtype=torch.bfloat16)))
def hc():
    m=NS(); m.hc_norm=NS(weight=torch.nn.Parameter(torch.randn(8192,dtype=torch.bfloat16)))
    m.input_mix_weight_down_block_inject=lin(272,8192); m.input_mix_weight_up=lin(8192,256); return m
def layer(kind,i=0):
    L=NS(layer_idx=i, ple=None)
    L.attn_hyper_connection=hc(); L.mlp_hyper_connection=hc()
    se=NS(gate_proj=lin(256,2048), up_proj=lin(256,2048), down_proj=lin(2048,256))
    L.mlp=NS(gate=lin(256,2048), shared_expert_gate=lin(1,2048), shared_expert=se,
             experts=NS(w13_weight=torch.nn.Parameter(torch.randn(256,512,2048,dtype=torch.bfloat16)),
                        w2_weight=torch.nn.Parameter(torch.randn(256,2048,256,dtype=torch.bfloat16))))
    if kind=='gdn':
        a=NS(); a.in_proj_qkvz=lin(6144,2048); a.in_proj_ba=lin(32,2048); a.conv1d=lin(4096,1,4); a.conv1d.weight=torch.nn.Parameter(torch.randn(4096,1,4,dtype=torch.bfloat16))
    else:
        a=NS(); a.qkv_proj=lin(4608,2048); a.o_proj=lin(2048,2048); a.q_norm=NS(weight=torch.nn.Parameter(torch.ones(256,dtype=torch.bfloat16))); a.k_norm=NS(weight=torch.nn.Parameter(torch.ones(256,dtype=torch.bfloat16)))
        a.indexer=NS(index_qk_proj=lin(640,2048), q_layernorm=NS(weight=torch.nn.Parameter(torch.ones(128,dtype=torch.bfloat16))), k_layernorm=NS(weight=torch.nn.Parameter(torch.ones(128,dtype=torch.bfloat16))))
        a.norm=NS(weight=torch.nn.Parameter(torch.ones(128,dtype=torch.bfloat16))); a.out_proj=lin(2048,2048)
    if kind=='gdn':
        a.A_log=torch.nn.Parameter(torch.randn(16,dtype=torch.float32)); a.dt_bias=torch.nn.Parameter(torch.randn(16,dtype=torch.float32)); a.norm=NS(weight=torch.nn.Parameter(torch.ones(128,dtype=torch.bfloat16))); a.out_proj=lin(2048,2048)
        L.linear_attn=a
    else:
        L.linear_attn=None; L.self_attn=a
    return L
# CPU tensors are rejected as non-CUDA (correct: live binding must be same CUDA device)
model=NS(layers={0:layer('gdn',0), 3:layer('qsa',3)})
for idx in (0,3):
    try:
        va.bind_vllm_layer(model, idx, 0, torch.device('cpu'))
        raise AssertionError('expected device check/alias error')
    except va.AliasError as e:
        print('expected reject:', str(e)[:90])
# Unit-test ledger directly with CPU tensors by bypassing device check via fake cuda? test other checks
led=va.AliasLedger(0, torch.device('cpu'), strict_cuda=False)
t=torch.randn(4,8)
led.bind('x', t, t.view(4,8), (4,8))
assert led.records[0]['data_ptr']==t.data_ptr() and led.records[0]['stride']==(8,1)
t2=torch.randn(4,8)
try:
    led.bind('y', t, t2, (4,8)); raise AssertionError
except va.AliasError as e: print('copy rejected:', str(e)[:60])
assert len(led._owners)==1
print('ALIAS_CONTRACT_CPU_PASS')
