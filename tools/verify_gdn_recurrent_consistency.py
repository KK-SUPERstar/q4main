"""Exercise the deployed decode entry, batch invariance and speculative recurrence."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention as GDN
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import is_conv_state_dim_first
from vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating import fused_sigmoid_gating_delta_rule_update as recurrent

OUT=None
def main():
    rows=[]
    for seed in (123,456,789):
        torch.manual_seed(seed)
        dev="cuda";dtype=torch.bfloat16
        initial=torch.randn(8,16,128,128,device=dev,dtype=torch.float32)*.01
        history=torch.randn(8,4096,3,device=dev,dtype=dtype)*.1
        weight=torch.randn(4096,1,4,device=dev,dtype=dtype)*.1
        alog=torch.randn(16,device=dev);bias=torch.randn(16,device=dev)
        left=SimpleNamespace(kv_cache=[history.clone() if is_conv_state_dim_first() else history.transpose(-1,-2).contiguous(),initial.clone()],conv1d=SimpleNamespace(weight=weight,bias=None),activation="silu",A_log=alog,dt_bias=bias,key_dim=2048,value_dim=4096,tp_size=2,head_k_dim=128,head_v_dim=128)
        left.rearrange_mixed_qkv=lambda x:GDN.rearrange_mixed_qkv(left,x)
        right_state=initial.clone();right_history=history.clone()
        idx=torch.tensor([3,6],device=dev,dtype=torch.int32)
        starts=torch.tensor([0,1,5],device=dev,dtype=torch.int32)
        meta=SimpleNamespace(non_spec_state_indices_tensor=idx[:1],non_spec_query_start_loc=starts[:2],num_actual_tokens=1,num_decodes=1)
        has=torch.tensor([True,False],device=dev,dtype=torch.bool)
        for step in range(64):
            x=torch.randn(5,4096,device=dev,dtype=dtype)*.1
            a=torch.randn(5,16,device=dev,dtype=dtype);b=torch.randn_like(a)
            out=torch.empty(1,16,128,device=dev,dtype=dtype)
            GDN._forward_core_decode_non_spec(left,x[:1].clone(),b[:1],a[:1],out,meta)
            conv=causal_conv1d_fn(x.clone().t(),weight[:,0,:],None,right_history,starts,cache_indices=idx,has_initial_state=has,activation="silu",validate_data=False).t()
            q,k,v=left.rearrange_mixed_qkv(conv[:1])
            ref,_=recurrent(alog,a[:1],b[:1],bias,q,k,v,initial_state=right_state,inplace_final_state=True,cu_seqlens=starts[:2],ssm_state_indices=idx[:1],use_qk_l2norm_in_kernel=True)
            assert torch.equal(out,ref.squeeze(0)),("mixed_output",seed,step)
            assert torch.equal(left.kv_cache[1][3],right_state[3]),("mixed_state",seed,step)
            assert torch.equal((left.kv_cache[0] if is_conv_state_dim_first() else left.kv_cache[0].transpose(-1,-2))[3],right_history[3]),("mixed_conv",seed,step)
        assert torch.equal(initial[[0,1,2,4,5,6,7]],left.kv_cache[1][[0,1,2,4,5,6,7]])
        rows.append(dict(seed=seed,mixed_steps=64,output_exact=True,state_fp32_exact=True,conv_exact=True,unrelated_slots_unchanged=True))
        # Same recurrent row at batch 1/4, with slots chosen on device.
        s1=initial.clone();s4=initial.clone()
        ids=torch.tensor([3,1,5,7],device=dev,dtype=torch.int32)
        lengths=torch.arange(5,device=dev,dtype=torch.int32)
        for step in range(64):
            x=torch.randn(4,4096,device=dev,dtype=dtype)*.1
            a=torch.randn(4,16,device=dev,dtype=dtype);b=torch.randn_like(a)
            q,k,v=left.rearrange_mixed_qkv(x)
            o4,_=recurrent(alog,a,b,bias,q,k,v,initial_state=s4,cu_seqlens=lengths,ssm_state_indices=ids,use_qk_l2norm_in_kernel=True)
            q,k,v=left.rearrange_mixed_qkv(x[:1])
            o1,_=recurrent(alog,a[:1],b[:1],bias,q,k,v,initial_state=s1,cu_seqlens=lengths[:2],ssm_state_indices=ids[:1],use_qk_l2norm_in_kernel=True)
            assert torch.equal(o1,o4[:,:1]),("batch_output",seed,step)
            assert torch.equal(s1[3],s4[3]),("batch_state",seed,step)
        rows[-1]["batch_1_vs_4_steps"]=64
        # A two-token speculative call must equal two standalone calls.
        xs=torch.randn(2,4096,device=dev,dtype=dtype)*.1
        a=torch.randn(2,16,device=dev,dtype=dtype);b=torch.randn_like(a)
        serial=initial.clone();spec=initial.clone()
        outputs=[]
        for t in range(2):
            q,k,v=left.rearrange_mixed_qkv(xs[t:t+1])
            out,_=recurrent(alog,a[t:t+1],b[t:t+1],bias,q,k,v,initial_state=serial,cu_seqlens=lengths[:2],ssm_state_indices=ids[:1],use_qk_l2norm_in_kernel=True)
            outputs.append(out)
            if t==0: serial_first=serial.clone()
        q,k,v=left.rearrange_mixed_qkv(xs)
        slots=torch.tensor([[3,4]],device=dev,dtype=torch.int32)
        accepted=torch.ones(1,device=dev,dtype=torch.int32)
        out,_=recurrent(alog,a,b,bias,q,k,v,initial_state=spec,cu_seqlens=torch.tensor([0,2],device=dev,dtype=torch.int32),ssm_state_indices=slots,num_accepted_tokens=accepted,use_qk_l2norm_in_kernel=True)
        assert torch.equal(torch.cat(outputs,dim=1),out),("spec_output",seed)
        assert torch.equal(serial[3],spec[4]),("spec_state",seed)
        rows[-1]["spec_two_tokens_exact"]=True
        for accepted_count,refstate in ((1,serial_first),(2,serial)):
            sx=spec.clone();rx=refstate.clone()
            token=torch.randn(1,4096,device=dev,dtype=dtype)*.1
            aa=torch.randn(1,16,device=dev,dtype=dtype);bb=torch.randn_like(aa)
            q,k,v=left.rearrange_mixed_qkv(token)
            os,_=recurrent(alog,aa,bb,bias,q,k,v,initial_state=sx,cu_seqlens=lengths[:2],ssm_state_indices=slots,num_accepted_tokens=torch.tensor([accepted_count],device=dev,dtype=torch.int32),use_qk_l2norm_in_kernel=True)
            or_,_=recurrent(alog,aa,bb,bias,q,k,v,initial_state=rx,cu_seqlens=lengths[:2],ssm_state_indices=ids[:1],use_qk_l2norm_in_kernel=True)
            assert torch.equal(os,or_),("rollback_output",seed,accepted_count)
            assert torch.equal(sx[3],rx[3]),("rollback_state",seed,accepted_count)
        rows[-1]["accepted_1_and_2_rollback_exact"]=True
        # Replay the actual decode entry while changing only the device slot.
        gx=torch.randn(1,4096,device=dev,dtype=dtype)*.1
        saved=gx.clone()
        aa=torch.randn(1,16,device=dev,dtype=dtype);bb=torch.randn_like(aa)
        go=torch.empty(1,16,128,device=dev,dtype=dtype)
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                GDN._forward_core_decode_non_spec(left,gx,bb,aa,go,meta)
        torch.cuda.current_stream().wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            GDN._forward_core_decode_non_spec(left,gx,bb,aa,go,meta)
        left.kv_cache[1].copy_(initial)
        effective=left.kv_cache[0] if is_conv_state_dim_first() else left.kv_cache[0].transpose(-1,-2)
        effective.copy_(history)
        reference=SimpleNamespace(**left.__dict__)
        reference.kv_cache=[left.kv_cache[0].clone(),initial.clone()]
        reference.rearrange_mixed_qkv=lambda x:GDN.rearrange_mixed_qkv(reference,x)
        expected=torch.empty_like(go)
        for slot in (3,1,5,3):
            idx[:1].fill_(slot);gx.copy_(saved)
            graph.replay()
            GDN._forward_core_decode_non_spec(reference,saved.clone(),bb,aa,expected,meta)
            assert torch.equal(go,expected),("graph_output",seed,slot)
            assert torch.equal(left.kv_cache[1],reference.kv_cache[1]),("graph_state",seed,slot)
            assert torch.equal(left.kv_cache[0],reference.kv_cache[0]),("graph_history",seed,slot)
        rows[-1]["graph_dynamic_slot_replays_exact"]=4
        print(json.dumps(rows[-1]),flush=True)
    if OUT is not None:
        OUT.write_text(json.dumps(rows,indent=2))
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path)
    OUT=parser.parse_args().output
    main()
