"""Check production Linear dispatch across the former 16-row boundary."""
import argparse,ctypes,json,os
from pathlib import Path
from types import SimpleNamespace
import torch
from vllm.models.qwen4_exp.amd.low_latency_gemm import _SplitKGemvLinearMethod,_load_library

def main():
    os.environ["Q4_GEMV_SPLITK_PREFILL"]="1"
    results=[]
    torch.manual_seed(123)
    for n,k in ((2048,2048),(4096,2048),(8192,256)):
        layer=SimpleNamespace(weight=torch.randn(n,k,device="cuda",dtype=torch.bfloat16)*.1)
        method=_SplitKGemvLinearMethod(SimpleNamespace(_gemm_impl=None))
        split=ctypes.c_int();kper=ctypes.c_int()
        assert _load_library().q4_gemv_splitk_plan(k,n,ctypes.byref(split),ctypes.byref(kper))==0
        method._scratch=torch.empty(split.value*16*n,device="cuda",dtype=torch.float32)
        method._enabled=True
        x=torch.randn(129,k,device="cuda",dtype=torch.bfloat16)*.1
        base=torch.cat([method.apply(layer,x[i:i+1]) for i in range(129)])
        checks=[]
        for m in (1,2,4,16,17,19,24,32,64,129):
            y=method.apply(layer,x[:m])
            assert torch.equal(y,base[:m]),(n,k,m)
            checks.append(m)
        torch_gemm=torch.nn.functional.linear(x[:19],layer.weight)
        reference_mismatch=int((torch_gemm!=base[:19]).sum())
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured=method.apply(layer,x[:19])
        for _ in range(3):
            x[:19].normal_()
            graph.replay()
            expect=torch.cat([method.apply(layer,x[i:i+1]) for i in range(19)])
            assert torch.equal(captured,expect),"graph split scratch lifetime"
        row=dict(n=n,k=k,rows_exact=checks,graph_replays_exact=3,former_gemm_bf16_differences=reference_mismatch)
        print(json.dumps(row),flush=True);results.append(row)
    if OUTPUT is not None:
        OUTPUT.write_text(json.dumps(results,indent=2))
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path)
    OUTPUT=parser.parse_args().output
    main()
