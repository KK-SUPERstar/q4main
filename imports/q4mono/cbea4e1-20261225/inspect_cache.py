import glob,os,json,re
for d in sorted(glob.glob('/root/.triton/cache/*')):
    f=os.path.join(d,'fused_moe_kernel.ttir')
    if not os.path.exists(f): continue
    s=open(f).read(); js=json.load(open(os.path.join(d,'fused_moe_kernel.json')))
    md=os.path.getmtime(f)
    dots=s.count('tt.dot '); exps=s.count('math.exp'); 
    # find constants like 16,64,128 from ttir shapes / attrs
    print(os.path.basename(d), 'warps',js.get('num_warps'),'stages',js.get('num_stages'),'dots',dots,'exp',exps,'ttir_bytes',len(s),'ttgir_bytes',os.path.getsize(os.path.join(d,'fused_moe_kernel.ttgir')), 'size',os.path.getsize(os.path.join(d,'fused_moe_kernel.hsaco')), 'mtime',__import__('time').strftime('%m-%d %H:%M',__import__('time').localtime(md)))
