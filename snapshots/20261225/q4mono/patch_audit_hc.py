from pathlib import Path
p=Path('/public/home/libaibai2/q4-release-dist/q4-release/app/production_overlay/vllm/models/qwen4_exp/amd/model.py')
s=p.read_text()
if 'Q4_MONO_AUDIT_HC' not in s:
    old="""            _q4out = _q4h.attn_combine_mix(hidden_states, prev_block_output, prev_injection) if _q4h is not None else None
            if _q4out is None:
                hidden_states, block_input, injection = attn_hc.combine_and_mix(
                    hidden_states, prev_block_output, prev_injection
                )
            else:
                hidden_states, block_input, injection = _q4out
"""
    new="""            _q4out = _q4h.attn_combine_mix(hidden_states, prev_block_output, prev_injection) if _q4h is not None else None
            if _q4out is None:
                hidden_states, block_input, injection = attn_hc.combine_and_mix(
                    hidden_states, prev_block_output, prev_injection
                )
            else:
                if __import__("os").environ.get("Q4_MONO_AUDIT_HC") == "1":
                    _ref = attn_hc.combine_and_mix(hidden_states, prev_block_output, prev_injection)
                    _d = [(a.float()-b.float()).abs().max().item() for a,b in zip(_q4out, _ref)]
                    with open(f"/workspace/q4mono/hybrid_audit_dev{hidden_states.device.index}.log", "a") as _f:
                        _f.write(f"attn L{self.layer_idx} M{hidden_states.shape[0]} diffs {_d} shapes {[tuple(x.shape) for x in _ref]} vs {[tuple(x.shape) for x in _q4out]}\\n")
                    hidden_states, block_input, injection = _ref
                else:
                    hidden_states, block_input, injection = _q4out
"""
    assert s.count(old)==1; s=s.replace(old,new)
    old="""        _q4out = _q4h.mlp_combine_mix(hidden_states, attn_out, injection) if _q4h is not None else None
        if _q4out is None:
            hidden_states, block_input, injection = mlp_hc.combine_and_mix(
                hidden_states, attn_out, injection
            )
        else:
            hidden_states, block_input, injection = _q4out
"""
    new="""        _q4out = _q4h.mlp_combine_mix(hidden_states, attn_out, injection) if _q4h is not None else None
        if _q4out is None:
            hidden_states, block_input, injection = mlp_hc.combine_and_mix(
                hidden_states, attn_out, injection
            )
        else:
            if __import__("os").environ.get("Q4_MONO_AUDIT_HC") == "1":
                _ref = mlp_hc.combine_and_mix(hidden_states, attn_out, injection)
                _d = [(a.float()-b.float()).abs().max().item() for a,b in zip(_q4out, _ref)]
                with open(f"/workspace/q4mono/hybrid_audit_dev{hidden_states.device.index}.log", "a") as _f:
                    _f.write(f"mlp L{self.layer_idx} M{hidden_states.shape[0]} diffs {_d} shapes {[tuple(x.shape) for x in _ref]} vs {[tuple(x.shape) for x in _q4out]}\\n")
                hidden_states, block_input, injection = _ref
            else:
                hidden_states, block_input, injection = _q4out
"""
    assert s.count(old)==1; s=s.replace(old,new)
    p.write_text(s); print('AUDIT_PATCHED')
else: print('AUDIT_ALREADY')
sp=Path('/public/home/libaibai2/q4-release-dist/q4-release/app/tools/q4acc/serve_single100.sh')
t=sp.read_text()
old='--compilation-config "{\\"cudagraph_mode\\":\\"FULL_DECODE_ONLY\\",\\"cudagraph_capture_sizes\\":[$sizes]}"'
new='--compilation-config "{\\"cudagraph_mode\\":\\"${Q4_CUDAGRAPH_MODE:-FULL_DECODE_ONLY}\\",\\"cudagraph_capture_sizes\\":[$sizes]}"'
if old in t:
    sp.write_text(t.replace(old,new)); print('SERVE_PATCHED')
else: print('SERVE_ALREADY', 'Q4_CUDAGRAPH_MODE' in t)
