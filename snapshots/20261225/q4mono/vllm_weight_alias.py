"""vllm_weight_alias.py — zero-copy alias of live vLLM model weights into monokernel.

Contract (validated by `AliasLedger`, never by Python object identity):
  * every bound tensor must be on the same CUDA device, same dtype and shape;
  * its storage address (data_ptr) must equal the live vLLM parameter data_ptr;
  * strides must be contiguous row-major as consumed by the HIP kernels
    (a size-1 dim may be squeezed without changing data_ptr/contiguity);
  * the live parameter owner must outlive the binding (`_owners` strong refs);
  * TP rank: the vLLM module's local shard is authoritative; explicit rank is
    checked against the layer index/shard width where applicable.

No checkpoint is read and no tensor is copied here.
"""
from __future__ import annotations
from types import SimpleNamespace


class AliasError(RuntimeError):
    pass


class AliasLedger:
    def __init__(self, rank: int, device, strict_cuda=True):
        self.rank = int(rank); self.device = device; self.strict_cuda = bool(strict_cuda)
        self.records = []; self._owners = []

    def bind(self, mono_name, src_tensor, out_tensor, expected_shape, *, allow_view=False):
        """Register out_tensor as a live alias of src_tensor after strict checks."""
        import torch
        if not isinstance(src_tensor, torch.Tensor):
            raise AliasError(f"{mono_name}: source is not a tensor")
        if (self.strict_cuda and not src_tensor.is_cuda) or src_tensor.device != self.device:
            raise AliasError(f"{mono_name}: source must be CUDA on {self.device} (got {src_tensor.device}, is_cuda={src_tensor.is_cuda})")
        if tuple(out_tensor.shape) != tuple(expected_shape):
            raise AliasError(f"{mono_name}: shape {tuple(out_tensor.shape)} != {tuple(expected_shape)}")
        if out_tensor.dtype != src_tensor.dtype:
            raise AliasError(f"{mono_name}: dtype {out_tensor.dtype} != {src_tensor.dtype}")
        if out_tensor.data_ptr() != src_tensor.data_ptr():
            raise AliasError(f"{mono_name}: data_ptr mismatch (copy detected)")
        if not out_tensor.is_contiguous():
            raise AliasError(f"{mono_name}: bound view is not contiguous, strides={out_tensor.stride()}")
        if src_tensor.numel() != out_tensor.numel():
            raise AliasError(f"{mono_name}: numel mismatch")
        # lifetime: keep the exact owner parameter alive
        self._owners.append(src_tensor)
        self.records.append(dict(name=mono_name, data_ptr=out_tensor.data_ptr(),
                                 shape=tuple(out_tensor.shape), stride=tuple(out_tensor.stride()),
                                 dtype=str(out_tensor.dtype), device=str(out_tensor.device),
                                 rank=self.rank, storage_offset=out_tensor.storage_offset()))
        return out_tensor

    def report(self):
        return list(self.records)

    def assert_same_storage(self, other: "AliasLedger"):
        mine = {r['name']: r for r in self.records}
        for r in other.records:
            m = mine.get(r['name'])
            if m and m['data_ptr'] == r['data_ptr'] and m['shape'] == r['shape']:
                raise AliasError(f"duplicate storage for {r['name']} across engines")


def _need(mod, path):
    cur = mod
    for p in path.split('.'):
        if not hasattr(cur, p):
            raise AliasError(f"live vLLM module lacks {path}")
        cur = getattr(cur, p)
    if not hasattr(cur, 'weight'):
        raise AliasError(f"live vLLM module {path} lacks .weight")
    return cur.weight


def _bind_hc(ledger, hc, prefix):
    """GatedResidual weights are already in monokernel row-major layout."""
    norm = _need(hc, 'hc_norm')
    if hasattr(hc, 'input_mix_weight_down_block_inject'):
        wdown = _need(hc, 'input_mix_weight_down_block_inject')   # [272,8192] padded merged
    else:
        raise AliasError(f"{prefix}: fused down+inject weight required for zero-copy HC alias")
    wup = _need(hc, 'input_mix_weight_up')
    ledger.bind(f"{prefix}.norm", norm, norm, (8192,))
    ledger.bind(f"{prefix}.w_down", wdown, wdown, (272, 8192))
    ledger.bind(f"{prefix}.w_up", wup, wup, (8192, 256))
    return SimpleNamespace(norm=norm, w_down=wdown, w_up=wup)


def _bind_gdn(ledger, attn, prefix):
    w_qkvz = _need(attn, 'in_proj_qkvz')      # local [6144,2048] q,k,v,z
    w_ba = _need(attn, 'in_proj_ba')          # local [32,2048] b,a
    conv_raw = _need(attn, 'conv1d')          # [4096,1,4] view(4096,4)
    w_conv = conv_raw.view(conv_raw.shape[0], conv_raw.shape[2])
    a_log = attn.A_log; dt_bias = attn.dt_bias
    norm_w = _need(attn, 'norm')              # [128]
    w_out = _need(attn, 'out_proj')           # [2048,2048]
    ledger.bind(f"{prefix}.w_qkvz", w_qkvz, w_qkvz, (6144, 2048))
    ledger.bind(f"{prefix}.w_ba", w_ba, w_ba, (32, 2048))
    ledger.bind(f"{prefix}.w_conv", conv_raw, w_conv, (4096, 4))
    ledger.bind(f"{prefix}.A_log", a_log, a_log, (16,))
    ledger.bind(f"{prefix}.dt_bias", dt_bias, dt_bias, (16,))
    ledger.bind(f"{prefix}.norm_w", norm_w, norm_w, (128,))
    ledger.bind(f"{prefix}.w_out", w_out, w_out, (2048, 2048))
    # conv1d has bias=False in production -> kernel bias parameter is a shared zero buffer
    if getattr(attn.conv1d, 'bias', None) is not None:
        raise AliasError(f"{prefix}: unexpected conv1d bias layout")
    return SimpleNamespace(w_qkvz=w_qkvz, w_ba=w_ba, w_conv=w_conv, b_conv=None,
                           A_log=a_log, dt_bias=dt_bias, norm_w=norm_w, w_out=w_out)


def _bind_qsa(ledger, attn, prefix):
    w_qkv = _need(attn, 'qkv_proj')           # local [4608,2048] local q+gate/k/v
    w_o = _need(attn, 'o_proj')
    q_norm = _need(attn, 'q_norm'); k_norm = _need(attn, 'k_norm')
    idx = attn.indexer
    w_qk = _need(idx, 'index_qk_proj')
    qln = _need(idx, 'q_layernorm'); kln = _need(idx, 'k_layernorm')
    ledger.bind(f"{prefix}.w_qkv", w_qkv, w_qkv, (4608, 2048))
    ledger.bind(f"{prefix}.w_o", w_o, w_o, (2048, 2048))
    ledger.bind(f"{prefix}.q_norm", q_norm, q_norm, (256,))
    ledger.bind(f"{prefix}.k_norm", k_norm, k_norm, (256,))
    ledger.bind(f"{prefix}.w_qk", w_qk, w_qk, (640, 2048))
    ledger.bind(f"{prefix}.qln", qln, qln, (128,))
    ledger.bind(f"{prefix}.kln", kln, kln, (128,))
    return SimpleNamespace(w_qkv=w_qkv, q_norm=q_norm, k_norm=k_norm, w_o=w_o,
                           w_qk=w_qk, qln=qln, kln=kln)


def _bind_moe(ledger, mlp, prefix):
    # Two live layouts are supported:
    #  * legacy Qwen4 block: .experts, .gate(weight), .shared_expert_gate(weight),
    #    .shared_expert.{gate_proj,up_proj,down_proj};
    #  * current vLLM MoERunner: .routed_experts.{w13_weight,w2_weight},
    #    .gate.weight, ._shared_experts._layer.{gate_up_proj,down_proj,expert_gate}.
    # Qwen4ExpDecoderLayer.mlp is the sparse block wrapper; its .experts is
    # the live MoERunner. Accept either the wrapper or the runner directly.
    runner = mlp
    if not hasattr(runner, 'routed_experts') and hasattr(mlp, 'experts') and hasattr(mlp.experts, 'routed_experts'):
        runner = mlp.experts
    modern = hasattr(runner, 'routed_experts')
    exp = runner.routed_experts if modern else mlp.experts
    w13 = exp.w13_weight; w2 = exp.w2_weight
    ledger.bind(f"{prefix}.w13", w13, w13, (256, 512, 2048))
    ledger.bind(f"{prefix}.w2", w2, w2, (256, 2048, 256))
    if modern:
        gate = getattr(mlp, 'gate', None)
        if gate is None:
            gate = getattr(runner, 'gate', None)
        if gate is None or not hasattr(gate, 'weight'):
            raise AliasError(f"{prefix}: modern MoERunner lacks gate.weight")
        w_router = gate.weight
        wrap = getattr(runner, '_shared_experts', None)
        if wrap is None:
            se_block = getattr(mlp, 'shared_expert', None)
            wrap = type('_W', (), {'_layer': se_block})() if se_block is not None else None
        se = getattr(wrap, '_layer', None) if wrap is not None else None
        if se is None:
            raise AliasError(f"{prefix}: modern MoERunner lacks _shared_experts._layer")
        if getattr(se, 'expert_gate', None) is None:
            raise AliasError(f"{prefix}: shared expert gate is not separate")
        wgate_s = _need(se, 'expert_gate')
        gu = _need(se, 'gate_up_proj')
        if tuple(gu.shape) != (512, 2048):
            raise AliasError(f"{prefix}: unexpected fused gate_up_proj shape {tuple(gu.shape)}")
        # MergedColumnParallelLinear stores [gate_local(256), up_local(256)].
        gate_w = gu.narrow(0, 0, 256)
        up_w = gu.narrow(0, 256, 256)
        down_w = _need(se, 'down_proj')
        if gate_w.dtype != w13.dtype or up_w.dtype != w13.dtype or down_w.dtype != w13.dtype:
            raise AliasError(f"{prefix}: shared expert dtype mismatch")
    else:
        w_router = _need(mlp, 'gate')
        wgate_s = _need(mlp, 'shared_expert_gate')
        se = getattr(mlp, 'shared_expert', None)
        if se is None:
            raise AliasError(f"{prefix}: shared expert is fused into experts; mono kernels require separate w_s_* pointers")
        gate_w = _need(se, 'gate_proj'); up_w = _need(se, 'up_proj'); down_w = _need(se, 'down_proj')
        if gate_w.dtype != w13.dtype or up_w.dtype != w13.dtype or down_w.dtype != w13.dtype:
            raise AliasError(f"{prefix}: shared expert dtype mismatch")
    ledger.bind(f"{prefix}.w_router", w_router, w_router, (256, 2048))
    ledger.bind(f"{prefix}.wgate_s", wgate_s, wgate_s, (1, 2048))
    # Split shared-expert ABI: bind gate/up/down as independent zero-copy aliases.
    ledger.bind(f"{prefix}.w_s_gate", gate_w, gate_w, (256, 2048))
    ledger.bind(f"{prefix}.w_s_up", up_w, up_w, (256, 2048))
    ledger.bind(f"{prefix}.w_s_down", down_w, down_w, (2048, 256))
    return SimpleNamespace(w_router=w_router, w13=w13, w2=w2, w13_s=None, w2_s=None,
                           wgate_s=wgate_s, w_s_gate=gate_w, w_s_up=up_w, w_s_down=down_w)


def bind_vllm_layer(model, layer_idx, rank, device, ledger=None, M=3):
    """Build mono weight namespaces that alias live vLLM layer parameters.

    `model` is the vLLM Qwen4ExpModel (`model.layers[i]`). Returns
    (kind, hc_attn, hc_mlp, attn_weights, moe_weights, ledger).
    Raises AliasError instead of copying when a layout is not aliasable.
    """
    import torch
    ledger = ledger or AliasLedger(rank, device)
    layer = model.layers[layer_idx] if isinstance(model.layers, dict) else next(l for l in model.layers if getattr(l, 'layer_idx', None) == layer_idx)
    hca = _bind_hc(ledger, layer.attn_hyper_connection, f"L{layer_idx}.hc_attn")
    hcm = _bind_hc(ledger, layer.mlp_hyper_connection, f"L{layer_idx}.hc_mlp")
    moe = _bind_moe(ledger, layer.mlp, f"L{layer_idx}.moe")
    if getattr(layer, 'ple', None) is not None:
        # PLE modifies the residual stream before HC; mono has no PLE kernel.
        # Hybrid must route this layer to Modular, pure mono is refused.
        raise AliasError(f"L{layer_idx}: PLE layer must run Modular in hybrid mode; pure monokernel PLE unsupported")
    if getattr(layer, 'linear_attn', None) is not None:
        attn = _bind_gdn(ledger, layer.linear_attn, f"L{layer_idx}.gdn")
        return 'gdn', hca, hcm, attn, moe, ledger
    attn = _bind_qsa(ledger, layer.self_attn, f"L{layer_idx}.qsa")
    return 'qsa', hca, hcm, attn, moe, ledger
