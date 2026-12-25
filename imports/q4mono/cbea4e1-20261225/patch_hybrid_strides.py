from pathlib import Path
p=Path('/workspace/q4mono/q4_mono_hybrid.py')
s=p.read_text()
old="""    def _run(self, kind, hidden, prev_block, prev_inj):
        if hidden.shape[0] > self.max_m:
            return None
"""
new="""    def _run(self, kind, hidden, prev_block, prev_inj):
        if hidden.shape[0] > self.max_m:
            return None
        if (not hidden.is_contiguous()) or (prev_block is not None and not prev_block.is_contiguous()) or (prev_inj is not None and not prev_inj.is_contiguous()):
            with open(f"/workspace/q4mono/hybrid_strides_dev{hidden.device.index}.log", "a") as _f:
                _f.write(f"L{self.layer_idx} {kind} M{hidden.shape[0]} strides h={hidden.stride()} pb={prev_block.stride() if prev_block is not None else None} pi={prev_inj.stride() if prev_inj is not None else None}\\n")
            hidden = hidden.contiguous()
            prev_block = prev_block.contiguous() if prev_block is not None else None
            prev_inj = prev_inj.contiguous() if prev_inj is not None else None
"""
assert s.count(old)==1
p.write_text(s.replace(old,new))
print('PATCHED')
