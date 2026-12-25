"""Real BF16 checkpoint layer 0 (rank0 GDN): kernel vs torch reference."""
import sys, ctypes, torch, time
sys.path.insert(0, '/workspace/q4mono')
import mono_engine as me, real_weights as rw, real_loader as rl, real_state as rs
dev = torch.device('cuda:0'); M = 3
t0 = time.time()
cp = rw.Checkpoint('/workspace/migrated/model_qwen4_exp')
kind, hca, hcm, gw, mw, packed = rl.load_layer_weights(cp, 0, 0, 'cuda:0')
torch.cuda.synchronize(); print(f'loaded layer0 rank0 kind={kind} in {time.time()-t0:.1f}s mem={torch.cuda.memory_allocated()/2**20:.0f}MiB', flush=True)
assert kind == 'gdn'
torch.manual_seed(5)
x = (torch.randn(M, 2048, device=dev) * 0.5).to(torch.bfloat16).contiguous()
init_conv = (torch.randn(1, 4096, 3, device=dev) * 0.05).float()
init_ssm = (torch.randn(1, 16, 128, 128, device=dev) * 0.01).float()
st = rs.RealGDNState.allocate(torch, dev, M=M, candidate=False)
st.conv_live.copy_(init_conv); st.ssm_live.copy_(init_ssm)
layer = me.GDNLayer(dev, M, gw, mw, hca, hcm)
gws = layer.gws
# only GDN segment: build GP with real weights and bound state, call gdn_seg1m lib
lib = ctypes.CDLL('/workspace/build/libq4gdnseg1m.so')
lib.q4gdn_seg1m_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
p = layer._gdn_param(); p.x = x.data_ptr()
p.conv_state = st.conv_live.data_ptr(); p.ssm_state = st.ssm_live.data_ptr()
p.conv_cand = 0; p.ssm_cand = 0; p.accepted_dev = 0; p.slot = 0
rc = lib.q4gdn_seg1m_launch(ctypes.byref(p), me.stream_ptr()); assert rc == 0, rc
torch.cuda.synchronize()
print(f'kernel done in {time.time()-t0:.1f}s', flush=True)
# torch reference from same real weights (bf16 boundary for projections)
gw_c = {k: getattr(gw, k).detach().cpu() for k in ('w_qkvz','w_ba','w_conv','b_conv','A_log','dt_bias','norm_w','w_out')}
x_c = x.cpu().float()
qkvz_ref = (x_c @ gw_c['w_qkvz'].float().T).to(torch.bfloat16)
ba_ref = (x_c @ gw_c['w_ba'].float().T).to(torch.bfloat16)
conv = init_conv[0].cpu(); ssm = init_ssm[0].cpu()
core_max = norm_max = 0.0
for t in range(M):
    o = rs.ref_gdn_step(conv, ssm, qkvz_ref[t], ba_ref[t], gw_c['w_conv'], gw_c['b_conv'],
                        gw_c['A_log'], gw_c['dt_bias'], gw_c['norm_w'], gate=True)
    conv, ssm = o['conv_hist_new'], o['ssm_new']
    kcore = gws.core_out[t].cpu().float(); knorm = gws.norm_out[t].cpu().float()
    dc = (kcore - o['core_out']).abs().max().item(); dn = (knorm - o['normed_out']).abs().max().item()
    core_max = max(core_max, dc); norm_max = max(norm_max, dn)
    qk = gws.qkvz[t].cpu().float(); dq = (qk - qkvz_ref[t].float()).abs().max().item()
    print(f't{t}: core max_abs={dc:.4e} k_rms={kcore.pow(2).mean().sqrt():.3e} ref_rms={o["core_out"].pow(2).mean().sqrt():.3e} | norm max_abs={dn:.4e} k_rms={knorm.pow(2).mean().sqrt():.3e} ref_rms={o["normed_out"].pow(2).mean().sqrt():.3e} qkvz_diff={dq:.4e}', flush=True)
ds = (st.ssm_live[0].cpu() - ssm).abs().max().item(); dc2 = (st.conv_live[0].cpu() - conv).abs().max().item()
print(f'state: ssm max_abs={ds:.4e} ref_rms={ssm.pow(2).mean().sqrt():.3e} conv max_abs={dc2:.4e}', flush=True)
assert torch.isfinite(torch.tensor([core_max, norm_max, ds, dc2])).all()
assert norm_max < 5e-2 and ds < 5e-3
print('REAL_GDN_GPU_PASS', flush=True)
