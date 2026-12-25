from pathlib import Path
p = Path('/public/home/libaibai2/q4-release-dist/q4-release/app/production_overlay/vllm/models/qwen4_exp/amd/model.py')
s = p.read_text()
if '_q4_mono_hybrid_get' not in s:
    old = """        self.mlp_hyper_connection = GatedResidual(
            hc_config,
            prefix=maybe_prefix(prefix, "mlp_hyper_connection"),
        )
"""
    new = old + """        self._q4_mono_hc = None

    def _q4_hc(self, attn_hc, mlp_hc, hidden_states):
        import os as _q4os
        if _q4os.environ.get("Q4_MONO_MODE", "modular").strip().lower() != "hybrid":
            return None
        if self._q4_mono_hc is None:
            import sys as _q4sys
            if "/workspace/q4mono" not in _q4sys.path:
                _q4sys.path.insert(0, "/workspace/q4mono")
            import q4_mono_hybrid as _q4mh
            self._q4_mono_hc = _q4mh.get_runtime().get_hc(self, attn_hc, mlp_hc, hidden_states)
        return self._q4_mono_hc
"""
    assert s.count(old) == 1
    s = s.replace(old, new)
    old = """        # Fuse a pending combine with this HC module's mix when possible.
        if prev_block_output is not None and prev_injection is not None:
            hidden_states, block_input, injection = attn_hc.combine_and_mix(
                hidden_states, prev_block_output, prev_injection
            )
        else:
            hidden_states, block_input, injection = attn_hc.mix(hidden_states)
"""
    new = """        # Fuse a pending combine with this HC module's mix when possible.
        if prev_block_output is not None and prev_injection is not None:
            _q4h = self._q4_hc(attn_hc, self.mlp_hyper_connection, hidden_states)
            _q4out = _q4h.attn_combine_mix(hidden_states, prev_block_output, prev_injection) if _q4h is not None else None
            if _q4out is None:
                hidden_states, block_input, injection = attn_hc.combine_and_mix(
                    hidden_states, prev_block_output, prev_injection
                )
            else:
                hidden_states, block_input, injection = _q4out
        else:
            hidden_states, block_input, injection = attn_hc.mix(hidden_states)
"""
    assert s.count(old) == 1
    s = s.replace(old, new)
    old = """        mlp_hc = self.mlp_hyper_connection
        hidden_states, block_input, injection = mlp_hc.combine_and_mix(
            hidden_states, attn_out, injection
        )
"""
    new = """        mlp_hc = self.mlp_hyper_connection
        _q4h = self._q4_hc(self.attn_hyper_connection, mlp_hc, hidden_states)
        _q4out = _q4h.mlp_combine_mix(hidden_states, attn_out, injection) if _q4h is not None else None
        if _q4out is None:
            hidden_states, block_input, injection = mlp_hc.combine_and_mix(
                hidden_states, attn_out, injection
            )
        else:
            hidden_states, block_input, injection = _q4out
"""
    assert s.count(old) == 1
    s = s.replace(old, new)
    p.write_text(s)
    print('PATCHED', p)
else:
    print('ALREADY_PATCHED', p)
