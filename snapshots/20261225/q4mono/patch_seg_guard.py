from pathlib import Path
p=Path('/public/home/libaibai2/q4-release-dist/q4-release/app/production_overlay/vllm/models/qwen4_exp/amd/model.py')
s=p.read_text()
old='''            import q4_mono_hybrid as _q4mh
            self._q4_mono_hc = _q4mh.get_runtime().get_hc(self, attn_hc, mlp_hc, hidden_states)
'''
new='''            import q4_mono_hybrid as _q4mh
            if not _q4mh.seg_enabled("hc"):
                return None
            self._q4_mono_hc = _q4mh.get_runtime().get_hc(self, attn_hc, mlp_hc, hidden_states)
'''
if old in s and 'seg_enabled("hc")' not in s:
    s=s.replace(old,new); p.write_text(s); print('SEG_PATCHED')
else: print('SEG_ALREADY_OR_MISS', 'seg_enabled("hc")' in s)
