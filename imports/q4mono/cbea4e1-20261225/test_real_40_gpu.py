"""Real BF16 40-layer TP2 load + one full decode step (weights from checkpoint)."""
import sys, os, time, json, torch
sys.path.insert(0, '/workspace/q4mono')
import mono_engine as me, real_weights as rw, real_loader as rl
rank = int(os.environ['RANK']); dev = torch.device(f'cuda:{rank}'); M = 3
t0 = time.time(); cp = rw.Checkpoint('/workspace/migrated/model_qwen4_exp')
layers = []
for i in range(40):
    kw = {}
    if i % 4 == 3:
        kw = dict(num_req=1, page_size=16, main_ptw=8, main_pages=16, idx_ptw=8, idx_pages=16, ringn=8)
    layer, packed = rl.build_engine_layer(me, cp, i, rank, dev, M, ws_factory={i: kw})
    layers.append(layer)
    if i % 5 == 0 or i == 39:
        print(f'[r{rank}] loaded {i+1}/40 {packed.kind} t={time.time()-t0:.1f}s mem={torch.cuda.memory_allocated()/2**30:.2f}GiB', flush=True)
for i, l in enumerate(layers):
    if l.real_kind == 'qsa':
        l.qws.main_bt[0] = torch.arange(8, dtype=torch.int32, device=dev)
        l.qws.idx_bt[0] = torch.arange(8, dtype=torch.int32, device=dev)
        l.qws.ring.copy_((torch.randn_like(l.qws.ring.float()) * 0.2).to(torch.bfloat16))
torch.cuda.synchronize()
print(f'[r{rank}] LOAD_ALL_OK t={time.time()-t0:.1f}s mem={torch.cuda.memory_allocated()/2**30:.2f}GiB', flush=True)
if os.environ.get('RUN_STEP', '0') == '1' and os.environ.get('NO_AR','0')=='1':
    torch.manual_seed(306)
    hidden = (torch.randn(M, 8192, device=dev) * 0.5).to(torch.bfloat16).contiguous()
    positions = torch.tensor([125, 126, 127], dtype=torch.int32, device=dev); slots = positions.clone()
    seq_lens = torch.tensor([128], dtype=torch.int32, device=dev); t2r = torch.zeros(M, dtype=torch.int32, device=dev)
    qsl = torch.tensor([0, 3], dtype=torch.int32, device=dev); comp = torch.tensor([-1, -1, 31], dtype=torch.int32, device=dev)
    meta = dict(positions=positions, slots=slots, comp_slots=comp, seq_lens=seq_lens, token_to_req=t2r, query_start_loc=qsl)
    t1=time.time(); out = me.run_sequence(layers, hidden, **meta); torch.cuda.synchronize()
    print(f'[r{rank}] NOAR_STEP_OK us={(time.time()-t1)*1e6:.0f} sum={out["hidden"].float().sum().item():.6f} finite={bool(torch.isfinite(out["hidden"].float()).all())}', flush=True)
    out2 = me.run_sequence(layers, out['hidden'], **meta); torch.cuda.synchronize()
    print(f'[r{rank}] NOAR_STEP2_OK sum={out2["hidden"].float().sum().item():.6f} finite={bool(torch.isfinite(out2["hidden"].float()).all())}', flush=True)
elif os.environ.get('RUN_STEP', '0') == '1' and os.environ.get('MODE','')=='rccl':
    import torch.distributed as dist
    torch.cuda.set_device(rank)
    os.environ.setdefault('MASTER_ADDR','127.0.0.1'); os.environ.setdefault('MASTER_PORT','29613')
    dist.init_process_group('nccl', rank=rank, world_size=2)
    def ar(t): dist.all_reduce(t, op=dist.ReduceOp.SUM)
    torch.manual_seed(306)
    hidden = (torch.randn(M, 8192, device=dev) * 0.5).to(torch.bfloat16).contiguous()
    positions = torch.tensor([125, 126, 127], dtype=torch.int32, device=dev); slots = positions.clone()
    seq_lens = torch.tensor([128], dtype=torch.int32, device=dev); t2r = torch.zeros(M, dtype=torch.int32, device=dev)
    qsl = torch.tensor([0, 3], dtype=torch.int32, device=dev); comp = torch.tensor([-1, -1, 31], dtype=torch.int32, device=dev)
    meta = dict(positions=positions, slots=slots, comp_slots=comp, seq_lens=seq_lens, token_to_req=t2r, query_start_loc=qsl)
    for it in range(2):
        t1=time.time(); out = me.run_sequence(layers, hidden if it==0 else out['hidden'], allreduce=ar, **meta); torch.cuda.synchronize()
        print(f'[r{rank}] RCCL_STEP{it} us={(time.time()-t1)*1e6:.0f} sum={out["hidden"].float().sum().item():.6f} finite={bool(torch.isfinite(out["hidden"].float()).all())}', flush=True)
    g=[torch.empty_like(out['hidden']) for _ in range(2)]; dist.all_gather(g, out['hidden'])
    if rank==0: print('RANK_EQUAL', torch.equal(g[0],g[1]), flush=True)
    dist.destroy_process_group()
elif os.environ.get('RUN_STEP', '0') == '1':
    os.environ['Q4_PEER_SHM']='r40real'
    pc = me.PeerComm(rank)
    torch.manual_seed(306)
    hidden = (torch.randn(M, 8192, device=dev) * 0.5).to(torch.bfloat16).contiguous()
    positions = torch.tensor([125, 126, 127], dtype=torch.int32, device=dev); slots = positions.clone()
    seq_lens = torch.tensor([128], dtype=torch.int32, device=dev); t2r = torch.zeros(M, dtype=torch.int32, device=dev)
    qsl = torch.tensor([0, 3], dtype=torch.int32, device=dev); comp = torch.tensor([-1, -1, 31], dtype=torch.int32, device=dev)
    meta = dict(positions=positions, slots=slots, comp_slots=comp, seq_lens=seq_lens, token_to_req=t2r, query_start_loc=qsl)
    out = me.run_sequence(layers, hidden, ar=pc, **meta); torch.cuda.synchronize()
    print(f'[r{rank}] STEP_OK hidden_sum={out["hidden"].float().sum().item():.6f} finite={bool(torch.isfinite(out["hidden"].float()).all())}', flush=True)
    # second step state persistence
    out2 = me.run_sequence(layers, out['hidden'], ar=pc, **meta); torch.cuda.synchronize()
    print(f'[r{rank}] STEP2_OK sum={out2["hidden"].float().sum().item():.6f} finite={bool(torch.isfinite(out2["hidden"].float()).all())} mem={torch.cuda.memory_allocated()/2**30:.2f}GiB', flush=True)
print(f'[r{rank}] DONE', flush=True)
