import os, torch, torch.distributed as dist
rank=int(os.environ['RANK']); world=2
os.environ.setdefault('MASTER_ADDR','127.0.0.1'); os.environ.setdefault('MASTER_PORT','29577')
dist.init_process_group('nccl', rank=rank, world_size=world)
x=torch.full((4,2048), float(rank+1), dtype=torch.bfloat16, device=f'cuda:{rank}')
dist.all_reduce(x, op=dist.ReduceOp.SUM)
torch.cuda.synchronize()
if rank==0: print('allreduce_ok', x[0,0].item(), x[0,-1].item())
dist.destroy_process_group()
