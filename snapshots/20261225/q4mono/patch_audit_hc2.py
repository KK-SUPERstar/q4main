from pathlib import Path
p=Path('/public/home/libaibai2/q4-release-dist/q4-release/app/production_overlay/vllm/models/qwen4_exp/amd/model.py')
s=p.read_text()
def dbg(kind, hcvar, args, ind):
    sp=' '*ind
    return f'''
{sp}if any(x != 0.0 for x in _d):
{sp}    try:
{sp}        from vllm.models.qwen4_exp.amd.ops.hc import hc_combine_norm as _hcn
{sp}        from vllm.models.qwen4_exp.amd.ops import hc_fused as _hf
{sp}        _ro2, _xn2 = _hcn({args}, {hcvar}.hc_norm.weight, 1e-6, 4)
{sp}        _mod = {hcvar}.input_mix_weight_down_block_inject
{sp}        _down_mod = _mod(_xn2)
{sp}        _down_f = __import__("torch").nn.functional.linear(_xn2, _mod.weight)
{sp}        _bi_mod = _hf.hc_up_gate_mix_silu_fast(_down_mod[:, :256], {hcvar}.input_mix_weight_up.weight, _xn2, 4)
{sp}        _modmax = float((_down_mod.float() - _down_f.float()).abs().max().item())
{sp}        _bimax = float((_bi_mod.float() - _ref[1].float()).abs().max().item()) if _bi_mod is not None else -1.0
{sp}        _bimax_q = float((_bi_mod.float() - _q4out[1].float()).abs().max().item()) if _bi_mod is not None else -1.0
{sp}        with open("/workspace/q4mono/hc_path_debug.log", "a") as _g:
{sp}            _g.write(f"{kind} L{{self.layer_idx}} M{{hidden_states.shape[0]}} mod_vs_f={{_modmax}} bi_mod_vs_ref={{_bimax}} bi_mod_vs_hyb={{_bimax_q}} sup={{{hcvar}._hc_supported}} fast_none={{_hf.hc_up_gate_mix_silu_fast is None}}\\n")
{sp}    except Exception as _e:
{sp}        with open("/workspace/q4mono/hc_path_debug.log", "a") as _g:
{sp}            _g.write(f"{kind} DBG_ERR {{type(_e).__name__}}:{{_e}}\\n")
'''
old_a='''                    _d = [(a.float()-b.float()).abs().max().item() for a,b in zip(_q4out, _ref)]
                    with open(f"/workspace/q4mono/hybrid_audit_dev{hidden_states.device.index}.log", "a") as _f:
                        _f.write(f"attn L{self.layer_idx}'''
new_a=old_a.replace('                    with open', dbg('attn','attn_hc','hidden_states, prev_block_output, prev_injection',20)+'                    with open')
assert old_a in s; s=s.replace(old_a,new_a,1)
old_m='''                _d = [(a.float()-b.float()).abs().max().item() for a,b in zip(_q4out, _ref)]
                with open(f"/workspace/q4mono/hybrid_audit_dev{hidden_states.device.index}.log", "a") as _f:
                    _f.write(f"mlp L{self.layer_idx}'''
new_m=old_m.replace('                with open', dbg('mlp','mlp_hc','hidden_states, attn_out, injection',16)+'                with open')
assert old_m in s; s=s.replace(old_m,new_m,1)
p.write_text(s); print('PATCH2 ok')
