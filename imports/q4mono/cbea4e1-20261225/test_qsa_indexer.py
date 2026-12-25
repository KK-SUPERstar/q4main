import ctypes, torch, math
class P(ctypes.Structure):
    _fields_=[('x',ctypes.c_void_p),('w',ctypes.c_void_p),('qln',ctypes.c_void_p),('kln',ctypes.c_void_p),('pos',ctypes.c_void_p),('req',ctypes.c_void_p),('seq',ctypes.c_void_p),('qsl',ctypes.c_void_p),('bt',ctypes.c_void_p),('cc',ctypes.c_void_p),('ring',ctypes.c_void_p),('cslot',ctypes.c_void_p),('out',ctypes.c_void_p),('qo',ctypes.c_void_p),('qkt',ctypes.c_void_p),('pool',ctypes.c_void_p),('logits',ctypes.c_void_p),('sk',ctypes.c_void_p),('sc',ctypes.c_void_p),('sr',ctypes.c_void_p),('M',ctypes.c_int),('np',ctypes.c_int),('ps',ctypes.c_int),('ptw',ctypes.c_int),('nreq',ctypes.c_int),('ringn',ctypes.c_int),('cols',ctypes.c_int),('sortn',ctypes.c_int),('eps',ctypes.c_float),('theta',ctypes.c_float)]
lib=ctypes.CDLL('/workspace/build/libq4qsaindex.so'); lib.q4_qsa_indexer_launch.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
torch.manual_seed(33); dev='cuda:0'
M_max=4; HID=2048; QG=512; QN=640; HD=128; NH=4; RD=64; RING=8; NP=64; PS=16; PTW=64; COLS=PTW*PS; SORTN=1024; OUTW=2051; CR=4; REQS=1
w=(torch.randn(QN,HID)*0.02).to(torch.bfloat16).contiguous().to(dev)
qln=(torch.randn(HD)*0.05).to(torch.bfloat16).contiguous().to(dev)
kln=(torch.randn(HD)*0.05).to(torch.bfloat16).contiguous().to(dev)
# page table: map logical page g//PS -> physical page 3+g//PS
ptw_t=torch.arange(PTW,dtype=torch.int32,device=dev).add(3)[None,:]
bt=ptw_t.contiguous()
ring=torch.zeros(REQS,RING,HD,dtype=torch.bfloat16,device=dev)
cc=(torch.randn(NP,PS,HD)*0.3).to(torch.bfloat16).contiguous().to(dev)
x=torch.zeros(M_max,HID,dtype=torch.bfloat16,device=dev); pos_t=torch.zeros(M_max,dtype=torch.int32,device=dev); req_t=torch.zeros(M_max,dtype=torch.int32,device=dev); cslot_t=torch.full((M_max,),-1,dtype=torch.int32,device=dev)
seq_t=torch.zeros(REQS,dtype=torch.int32,device=dev); qsl_t=torch.zeros(REQS+1,dtype=torch.int32,device=dev)
out_t=torch.zeros(M_max,OUTW,dtype=torch.int32,device=dev); qo_t=torch.zeros(M_max,NH,HD,dtype=torch.bfloat16,device=dev); qkt_t=torch.zeros(M_max,QN,dtype=torch.bfloat16,device=dev); pool_t=torch.zeros(M_max,HD,dtype=torch.bfloat16,device=dev)
logits_t=torch.zeros(M_max,COLS,dtype=torch.float32,device=dev); sk_t=torch.zeros(M_max,SORTN,dtype=torch.int64,device=dev)
sc=torch.zeros(1,dtype=torch.int32,device=dev); sr=torch.zeros(1,dtype=torch.int32,device=dev)
st=lambda: ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
def run_step(xs, positions, comp_slots):
    M=len(xs); x[:M]=torch.stack(xs).to(dev); pos_t[:M]=torch.tensor(positions,dtype=torch.int32,device=dev); req_t[:M]=0; cslot_t[:M]=torch.tensor(comp_slots,dtype=torch.int32,device=dev)
    seq_t[0]=max(positions)+1; qsl_t[0]=0; qsl_t[1]=M
    p=P(x.data_ptr(),w.data_ptr(),qln.data_ptr(),kln.data_ptr(),pos_t.data_ptr(),req_t.data_ptr(),seq_t.data_ptr(),qsl_t.data_ptr(),bt.data_ptr(),cc.data_ptr(),ring.data_ptr(),cslot_t.data_ptr(),out_t.data_ptr(),qo_t.data_ptr(),qkt_t.data_ptr(),pool_t.data_ptr(),logits_t.data_ptr(),sk_t.data_ptr(),sc.data_ptr(),sr.data_ptr(),M,NP,PS,PTW,REQS,RING,COLS,SORTN,1e-6,1e7)
    rc=lib.q4_qsa_indexer_launch(ctypes.byref(p),st()); torch.cuda.synchronize(); assert rc==0,rc
    return out_t[:M].clone(), qo_t[:M].clone(), logits_t[:M].clone(), pool_t[:M].clone(), qkt_t[:M].clone()

# reference state
ring_ref=torch.zeros(REQS,RING,HD,dtype=torch.bfloat16,device=dev)
cc_ref=cc.clone()
def gemma_rms(a,wt): 
    af=a.float(); rr=torch.rsqrt(af.pow(2).mean(-1,keepdim=True)+1e-6); return ((af*rr)*(1+wt.float())).to(torch.bfloat16)
def prope(a,position):
    # a shape [...,HD], RD=64 partial neoX
    theta=1e7; freqs=torch.arange(0,RD,2,device=dev).float()/RD; inv=1.0/(theta**freqs)
    ang=float(position)*inv; c=ang.cos(); s=ang.sin()
    x1=a[...,:RD//2].float(); x2=a[...,RD//2:RD].float()
    rot=torch.cat([x1*c-x2*s, x2*c+x1*s],-1).to(torch.bfloat16)
    return torch.cat([rot, a[...,RD:]],-1).to(torch.bfloat16)
def ref_step(xs, positions, comp_slots):
    M=len(xs); xs_t=torch.stack(xs).to(dev)
    qkv=(xs_t.float()@w.float().T).to(torch.bfloat16)  # [M,640]
    qraw=qkv[:,:QG].view(M,NH,HD); tk=qkv[:,QG:QG+HD]  # raw key [M,128]
    qnorm=gemma_rms(qraw,qln)
    q=torch.stack([prope(qnorm[i],positions[i]) for i in range(M)])
    qstart=0; chunk_start=positions[0]
    pooled_list=[]; crefs=[None]*M
    for m in range(M):
        pos=positions[m]; cs=comp_slots[m]
        if cs>=0 and pos>=CR-1:
            acc=torch.zeros(HD,device=dev)
            for go in range(CR):
                gp=pos-(CR-1-go)
                raw_row=m-(pos-gp)
                if qstart<=raw_row<qstart+M:
                    kv=tk[raw_row].float()
                else:
                    kv=ring_ref[0,(gp%RING)].float()
                acc+=kv
            pooled=(acc/CR).to(torch.bfloat16)
            pn=prope(gemma_rms(pooled,kln),pos-CR+1)
            pg,off=cs//PS,cs%PS; cc_ref[pg,off]=pn
        pooled_list.append(None)
    # store raw ring
    for m in range(M): ring_ref[0,positions[m]%RING]=tk[m]
    # scoring visible
    seq_len=max(positions)+1
    outs=[]
    for m in range(M):
        pos=positions[m]; visible=min((pos+1)//CR,seq_len//CR)
        logits=torch.full((COLS,),-1e30,device=dev)
        for c in range(min(visible,COLS)):
            lpg=c//PS; off=c%PS; pp=int(bt[0,lpg]); kk=cc_ref[pp,off].float()
            sc=0.0
            for h in range(NH): sc+=torch.clamp((q[m,h].float()*kk).sum(),min=0).item()
            logits[c]=sc/math.sqrt(HD)
        bc=min(min((pos+1)//CR,seq_len//CR),512); exp=bc*CR
        tail_start=((pos+1)//CR)*CR; tail_count=(pos+1)-tail_start
        out=[-1]*OUTW
        if bc>0:
            vals,idx=torch.topk(logits[:visible],min(512,visible),largest=True,sorted=True)
            for col in range(exp):
                rank=col//CR; block=int(idx[rank]); tok=block*CR+(col%CR)
                if 0<=block<visible and 0<=tok<seq_len: out[col]=tok
        for col in range(exp,OUTW):
            toff=col-exp; 
            if toff<tail_count and toff<CR-1:
                t=tail_start+toff
                if 0<=t<seq_len: out[col]=t
        outs.append(out)
    return torch.tensor(outs,dtype=torch.int32,device=dev), q, logits, tk

# sequential single-token steps 0..8
for pos in range(9):
    xs=[torch.randn(HID)*0.5]
    cslots=[( (3+pos//4)*PS + pos%PS ) if pos%4==3 else -1]
    ko,kq,klog,kpool,kqkt=run_step(xs,[pos],cslots)
    ro,rq,rlog,rtk=ref_step(xs,[pos],cslots)
    d=(kq.float()-rq.float()).abs().max().item()
    mism=(ko!=ro).sum().item()
    print(f'step {pos}: q_maxdiff={d:.2e} idx_mismatch={mism} first_sel={ko[0,:min(8,(pos+1)//4*4+1)].cpu().tolist()} ref={ro[0,:min(8,(pos+1)//4*4+1)].cpu().tolist()}')
# M=3 step positions 9,10,11
xs=[torch.randn(HID)*0.5 for _ in range(3)]
pos=[9,10,11]; cslots=[-1,-1,(3+11//4)*PS+11%PS]
ko,kq,klog,kpool,kqkt=run_step(xs,pos,cslots)
ro,rq,rlog,rtk=ref_step(xs,pos,cslots)
print('M3 q maxdiff', (kq.float()-rq.float()).abs().max().item(), 'logits maxdiff', (klog.float()-rlog.float()).abs().max().item(), 'pool maxdiff', (kpool.float()-pool_ref.float()).abs().max().item() if False else '')
for m in range(3):
    a=ko[m].cpu(); b=ro[m].cpu(); print(f'M3 row {pos[m]}: mismatch={(a!=b).sum().item()} first={(a[:8]).tolist()} ref={(b[:8]).tolist()} tail={(a[2044:2051]).tolist()} ref_tail={(b[2044:2051]).tolist()}')
# timing M=3 (no per-call sync)
M=3; x[:M]=torch.stack(xs).to(dev); pos_t[:M]=torch.tensor(pos,dtype=torch.int32,device=dev); req_t[:M]=0; cslot_t[:M]=torch.tensor(cslots,dtype=torch.int32,device=dev)
seq_t[0]=12; qsl_t[0]=0; qsl_t[1]=3
pp=P(x.data_ptr(),w.data_ptr(),qln.data_ptr(),kln.data_ptr(),pos_t.data_ptr(),req_t.data_ptr(),seq_t.data_ptr(),qsl_t.data_ptr(),bt.data_ptr(),cc.data_ptr(),ring.data_ptr(),cslot_t.data_ptr(),out_t.data_ptr(),qo_t.data_ptr(),qkt_t.data_ptr(),pool_t.data_ptr(),logits_t.data_ptr(),sk_t.data_ptr(),sc.data_ptr(),sr.data_ptr(),M,NP,PS,PTW,REQS,RING,COLS,SORTN,1e-6,1e7)
e0=torch.cuda.Event(True); e1=torch.cuda.Event(True)
for _ in range(5): lib.q4_qsa_indexer_launch(ctypes.byref(pp),st())
torch.cuda.synchronize(); e0.record()
for _ in range(50): lib.q4_qsa_indexer_launch(ctypes.byref(pp),st())
e1.record(); torch.cuda.synchronize(); print(f'indexer_M3_us={e0.elapsed_time(e1)*1000/50:.2f}')
