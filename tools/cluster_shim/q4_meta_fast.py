"""Q4 P0 host metadata fast path for FULL-graph single-request MTP verify (M=3).

With BF16 TP2, FULL cudagraphs, MTP K=2 and a single request, target verify
always has num_reqs=1 and num_tokens=3.  The generic MambaHybridModelState
path still runs six Python attention-group builders per step, re-groups
metadata, allocates small CPU tensors and launches redundant copies even
though FULL-graph replay only consumes each builder's persistent GPU buffers.

This patch keeps the exact same persistent buffer writes for the three GDN
groups and the PLE group (reusing q4_attn_fast's init flags / buffer layout),
fuses the aligned state-index computation with the builder buffer updates into
one Triton launch, and builds QSA metadata directly into the persistent QSA
buffers with cached views/constants instead of per-step Python tensor splits.
Any unexpected shape, class, capture context or exception falls back to the
original prepare_attn untouched.

Runtime switches:
  Q4_META_FAST=0                  disable (default enabled)
  Q4_META_FAST_TOGGLE=<path>      if <path> exists, disable (for A/B in one run)
  Q4_META_FAST_DBG=1              log fast/fallback decisions (bounded count)
  Q4_META_FUSED=0                 disable fused aligned-state kernel (use copies)
  Q4_META_QSA=0                   disable QSA direct metadata fast path
"""
import os
import sys
import traceback

_ENABLED = os.environ.get("Q4_META_FAST", "1") != "0"
_TOGGLE = os.environ.get("Q4_META_FAST_TOGGLE", "")
_DBG = os.environ.get("Q4_META_FAST_DBG", "0") == "1"
_FUSED_ENABLED = os.environ.get("Q4_META_FUSED", "1") != "0"
_QSA_ENABLED = os.environ.get("Q4_META_QSA", "1") != "0"
_FUSED_TOGGLE = os.environ.get("Q4_META_FUSED_TOGGLE", "")
_QSA_TOGGLE = os.environ.get("Q4_META_QSA_TOGGLE", "")
_MAMBA_NAME = "vllm.v1.worker.gpu.model_states.mamba_hybrid"
_QSA_NAME = "vllm.models.qwen4_exp.common.qsa_cache"

_LOG_N = [0]
_FAST_N = [0]
_FALLBACK_N = [0]
_C = {}
_VIEWS = {}
_FUSED = {}
_QSA = {}
_FUSED_KERNEL = [None]


def _log(msg, limit=30):
    if _LOG_N[0] >= limit and not _DBG:
        return
    _LOG_N[0] += 1
    try:
        sys.stderr.write("[q4metafast] " + msg + "\n")
        sys.stderr.flush()
    except Exception:
        pass


def _disabled():
    if not _ENABLED:
        return True
    if _TOGGLE:
        try:
            if os.path.exists(_TOGGLE):
                return True
        except Exception:
            pass
    return False


def _fused_on():
    if not _FUSED_ENABLED:
        return False
    if _FUSED_TOGGLE:
        try:
            if os.path.exists(_FUSED_TOGGLE):
                return False
        except Exception:
            pass
    return True


def _qsa_on():
    if not _QSA_ENABLED:
        return False
    if _QSA_TOGGLE:
        try:
            if os.path.exists(_QSA_TOGGLE):
                return False
        except Exception:
            pass
    return True


def _capturing():
    try:
        import torch
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return True


def _get_classes(mod):
    if not _C:
        from vllm.v1.attention.backend import CommonAttentionMetadata
        from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
        from vllm.v1.attention.backends.short_conv_attn import (
            PleShortConvAttentionMetadata,
        )
        _C["CommonAttentionMetadata"] = CommonAttentionMetadata
        _C["GDNAttentionMetadata"] = GDNAttentionMetadata
        _C["PleShortConvAttentionMetadata"] = PleShortConvAttentionMetadata
        _C["MambaHybridAttnMetadata"] = mod.MambaHybridAttnMetadata
    return _C


def _eligible(self, input_batch, cudagraph_mode, attn_groups, kv_cache_config,
              for_capture, ubatch_idx, model_specific_attn_metadata, mod):
    if for_capture or ubatch_idx != 0 or model_specific_attn_metadata is not None:
        return "capture/ubatch/model_specific"
    if cudagraph_mode != mod.CUDAGraphMode.FULL:
        return "not_full_cudagraph"
    if getattr(self, "recoverssm", None) is not None:
        return "recoverssm"
    if not getattr(self, "_align_mode", False):
        return "align_off"
    if getattr(self, "_mamba_ctx", None) is None:
        return "no_mamba_ctx"
    if int(self.vllm_config.num_speculative_tokens) != 2:
        return "num_spec!=2"
    if input_batch.num_reqs != 1 or input_batch.num_reqs_after_padding != 1:
        return "num_reqs!=1"
    if input_batch.num_tokens != 3 or input_batch.num_tokens_after_padding != 3:
        return "num_tokens!=3"
    ns = input_batch.num_scheduled_tokens
    if ns is not None and int(ns[0]) != 3:
        return "scheduled!=3"
    qsl_np = input_batch.query_start_loc_np
    if len(qsl_np) < 2 or int(qsl_np[0]) != 0 or int(qsl_np[1]) != 3:
        return "qsl!=03"
    nd = input_batch.num_draft_tokens_per_req
    if nd is None or int(nd[0]) != 2:
        return "draft_per_req!=2"
    if bool(input_batch.is_prefilling_np[0]):
        return "prefilling"
    if (input_batch.prefill_runs_as_decode_np is not None
            and bool(input_batch.prefill_runs_as_decode_np[0])):
        return "prefill_as_decode"
    if input_batch.dcp_local_seq_lens is not None:
        return "dcp"
    if _capturing():
        return "capturing"
    seen_gdn = False
    seen_ple = False
    num_groups = len(kv_cache_config.kv_cache_groups)
    for i in range(num_groups):
        if i >= len(attn_groups) or not attn_groups[i]:
            continue
        for g in attn_groups[i]:
            b = g.get_metadata_builder(0)
            cn = type(b).__name__
            if cn == "GDNAttentionMetadataBuilder":
                if not (getattr(b, "use_full_cuda_graph", False)
                        and getattr(b, "use_spec_decode", False)
                        and getattr(b, "num_spec", None) == 2
                        and hasattr(b, "mamba_aligned_state_indices")
                        and getattr(b, "spec_state_indices_tensor", None) is not None):
                    return "gdn_builder_mismatch"
                seen_gdn = True
            elif cn == "PleShortConvAttentionMetadataBuilder":
                if not (getattr(b, "use_full_cuda_graph", False)
                        and getattr(b, "use_spec_decode", False)
                        and getattr(b, "num_spec", None) == 2
                        and hasattr(b, "mamba_aligned_state_indices")
                        and getattr(b, "spec_state_indices_tensor", None) is not None):
                    return "ple_builder_mismatch"
                seen_ple = True
            elif cn == "QSAMetadataBuilder":
                if not (isinstance(getattr(b, "reorder_batch_threshold", None), int)
                        and b.reorder_batch_threshold >= 1
                        and getattr(b, "token_to_req_buffer", None) is not None
                        and b.token_to_req_buffer.numel() >= 3
                        and b.slot_mapping_buffer.numel() >= 3
                        and b.logical_positions_buffer.numel() >= 3
                        and b.visible_blocks_buffer.numel() >= 3):
                    return "qsa_builder_mismatch"
                continue
            elif cn == "Qwen4ExpQSAMetadataBuilder":
                continue
            else:
                return "unknown_builder:" + cn
    if not seen_gdn:
        return "no_gdn"
    if not seen_ple:
        return "no_ple"
    return None


def _ensure_gdn_const(b, qsl, tok):
    v = _VIEWS.get(id(b))
    if v is not None and getattr(b, "_q4_fast_init_done", False):
        return v
    import torch
    if not getattr(b, "_q4_fast_init_done", False):
        b.spec_query_start_loc[:2].copy_(qsl)
        b.spec_token_indx[:3].copy_(tok)
        b.spec_sequence_masks[:1].fill_(True)
        b._q4_fast_masks_cpu = torch.ones(1, dtype=torch.bool)
        b._q4_fast_init_done = True
    v = (
        b.spec_query_start_loc[:2],
        b.spec_state_indices_tensor[:1],
        b.spec_sequence_masks[:1],
        b._q4_fast_masks_cpu,
        b.spec_token_indx[:3],
        b.non_spec_token_indx[:0],
        b.num_accepted_tokens[:1],
    )
    _VIEWS[id(b)] = v
    return v


def _ensure_ple_const(b, qsl, dev):
    v = _VIEWS.get(id(b))
    if v is not None and getattr(b, "_q4_ple_init_done", False):
        return v
    import torch
    if not getattr(b, "_q4_ple_init_done", False):
        b.spec_sequence_masks[:1].fill_(True)
        b.spec_query_start_loc[:2].copy_(qsl)
        b._q4_ple_masks_cpu = torch.ones(1, dtype=torch.bool)
        b._q4_ple_init_done = True
    v = (
        b.spec_query_start_loc[:2],
        b.spec_state_indices_tensor[:1],
        b.spec_sequence_masks[:1],
        b._q4_ple_masks_cpu,
        b.num_accepted_tokens[:1],
        torch.empty(0, dtype=torch.int32, device=dev),
    )
    _VIEWS[id(b)] = v
    return v


def _init_self(self):
    import torch
    if getattr(self, "_q4_meta_fast_init", False):
        return
    dev = self.device
    self._q4_meta_fast_is_prefilling = torch.zeros(1, dtype=torch.bool)
    self._q4_meta_fast_nddt = torch.tensor([2], dtype=torch.int32)
    self._q4_meta_fast_qsl = torch.tensor([0, 3], dtype=torch.int32, device=dev)
    self._q4_meta_fast_tok = torch.arange(3, dtype=torch.int32, device=dev)
    self._q4_meta_fast_init = True


def _get_fused_kernel():
    k = _FUSED_KERNEL[0]
    if k is not None:
        return k
    import triton
    import triton.language as tl

    @triton.jit
    def _q4_meta_fused_state_kernel(
        block_table_ptrs_ptr,
        seq_lens_ptr,
        seq_lens_stride,
        out_state_ptrs_ptr,
        out_group_ptr,
        out_n_ptr,
        out_acc_ptrs_ptr,
        num_accepted_ptr,
        idx_mapping_ptr,
        block_table_stride_req,
        CACHE_BLOCK_SIZE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        i = tl.program_id(0)
        seq = tl.load(seq_lens_ptr)
        first = tl.maximum((seq - 1) // CACHE_BLOCK_SIZE, 0)
        g = tl.load(out_group_ptr + i)
        base = tl.load(block_table_ptrs_ptr + g).to(tl.pointer_type(tl.int32))
        n = tl.load(out_n_ptr + i)
        offs = tl.arange(0, BLOCK)
        mask = offs < n
        vals = tl.load(base + first + offs, mask=mask)
        dst = tl.load(out_state_ptrs_ptr + i).to(tl.pointer_type(tl.int32))
        tl.store(dst + offs, vals, mask=mask)
        req = tl.load(idx_mapping_ptr)
        acc = tl.load(num_accepted_ptr + req)
        adst = tl.load(out_acc_ptrs_ptr + i).to(tl.pointer_type(tl.int32))
        tl.store(adst, acc)

    _FUSED_KERNEL[0] = _q4_meta_fused_state_kernel
    return _q4_meta_fused_state_kernel


def _ensure_fused(self, ctx, entries):
    """entries: list of (mamba_group_idx, builder, n_elems)."""
    import torch
    key = tuple((id(b), g, n) for g, b, n in entries)
    dev = self.device
    cached = _FUSED.get(id(self))
    if cached is not None and cached[0] == key:
        return cached[1]
    state_ptrs = []
    acc_ptrs = []
    groups = []
    ns = []
    for g, b, n in entries:
        state_ptrs.append(int(b.spec_state_indices_tensor.data_ptr()))
        acc_ptrs.append(int(b.num_accepted_tokens.data_ptr()))
        groups.append(int(g))
        ns.append(int(n))
    state_ptrs_t = torch.tensor(state_ptrs, dtype=torch.int64, device=dev)
    acc_ptrs_t = torch.tensor(acc_ptrs, dtype=torch.int64, device=dev)
    group_t = torch.tensor(groups, dtype=torch.int32, device=dev)
    n_t = torch.tensor(ns, dtype=torch.int32, device=dev)
    if getattr(ctx, "aligned_state_indices", None) is not None:
        for g, b, _ in entries:
            if getattr(b, "mamba_aligned_state_indices", None) is None:
                b.mamba_aligned_state_indices = ctx.aligned_state_indices[g]
    arg = (state_ptrs_t, acc_ptrs_t, group_t, n_t, len(entries))
    _FUSED[id(self)] = (key, arg)
    return arg


def _run_fused(ctx, fused_arg, seq_lens, num_accepted_gpu, idx_mapping):
    import torch
    state_ptrs_t, acc_ptrs_t, group_t, n_t, num_out = fused_arg
    kernel = _get_fused_kernel()
    kernel[(num_out,)](
        ctx.aligned_index_block_table_ptrs,
        seq_lens,
        seq_lens.stride(0),
        state_ptrs_t,
        group_t,
        n_t,
        acc_ptrs_t,
        num_accepted_gpu,
        idx_mapping,
        ctx.block_table_stride_req,
        CACHE_BLOCK_SIZE=ctx.block_size,
        BLOCK=4,
        num_warps=1,
    )


def _qsa_fixture(builder, qsa_mod):
    import math
    v = _QSA.get(id(builder))
    if v is not None and v.get("builder") is builder and v.get("mod") is qsa_mod:
        return v
    build_k_work = (not builder.is_circular_buffer) and builder.compress_ratio != 1
    max_num_work = 0
    k_work_arg = None
    if build_k_work:
        max_num_work = (3 + (builder.compress_ratio - 1)) // builder.compress_ratio
        k_work_view = builder.k_work_metadata_buffer[:max_num_work]
        k_work_arg = k_work_view
        max_num_work = k_work_view.shape[0]
        k_meta = k_work_view
        capacity = builder.request_capacity
        req_scan = 1 << int(math.ceil(math.log2(capacity)))
    else:
        k_meta = builder.k_work_metadata_buffer
        req_scan = 1
    circular_size = builder.kv_cache_spec.block_size if builder.is_circular_buffer else 0
    use_common_slot = (circular_size == 0 and builder.compress_ratio == 1)
    rt = int(builder.reorder_batch_threshold)
    if rt >= 3:
        dec, pref, dtok, ptok, dql = 1, 0, 3, 0, 3
    else:
        dec, pref, dtok, ptok, dql = 0, 1, 0, 3, 0
    fixture = {
        "builder": builder,
        "dec": dec,
        "pref": pref,
        "dtok": dtok,
        "ptok": ptok,
        "dql": dql,
        "mod": qsa_mod,
        "token_to_req": builder.token_to_req_buffer[:3],
        "logical_positions": builder.logical_positions_buffer[:3],
        "visible_blocks": builder.visible_blocks_buffer[:3],
        "slot_buffer": builder.slot_mapping_buffer[:3],
        "k_work_arg": k_work_arg,
        "k_meta": k_meta,
        "max_num_work": max_num_work,
        "build_k_work": build_k_work,
        "req_scan": req_scan,
        "circular_size": circular_size,
        "use_common_slot": use_common_slot,
        "launch_pdl": bool(qsa_mod._metadata_launch_pdl()),
    }
    _QSA[id(builder)] = fixture
    return fixture


def _qsa_fast_build(builder, common, qsa_mod, C):
    f = _qsa_fixture(builder, qsa_mod)
    bt = common.block_table_tensor
    qsa_mod._build_qsa_metadata_kernel[(1,)](
        common.query_start_loc,
        common.seq_lens,
        common.slot_mapping,
        bt,
        f["token_to_req"],
        f["logical_positions"],
        f["visible_blocks"],
        f["slot_buffer"],
        f["k_work_arg"],
        bt.stride(0),
        bt.stride(1),
        1,
        3,
        3,
        f["max_num_work"],
        0,
        0,
        builder.storage_block_size,
        builder.compress_ratio,
        f["circular_size"],
        bt.shape[1],
        launch_pdl=f["launch_pdl"],
        TOKEN_BLOCK_SIZE=128,
        REQUEST_SCAN_SIZE=f["req_scan"],
        WORK_BLOCK_SIZE=256,
        num_warps=4,
    )
    slot_mapping = (
        common.slot_mapping[:3] if f["use_common_slot"] else f["slot_buffer"]
    )
    return C["QSAForwardMetadata"](
        block_table=bt,
        slot_mapping=slot_mapping,
        seq_lens=common.seq_lens,
        query_start_loc=common.query_start_loc,
        token_to_req=f["token_to_req"],
        logical_positions=f["logical_positions"],
        visible_blocks=f["visible_blocks"],
        k_work_metadata=f["k_meta"],
        num_actual_tokens=3,
        num_decodes=f["dec"],
        num_decode_tokens=f["dtok"],
        num_prefills=f["pref"],
        num_prefill_tokens=f["ptok"],
        max_query_len=3,
        decode_query_len=f["dql"],
        max_seq_len=common.max_seq_len,
        storage_block_size=builder.storage_block_size,
        compress_ratio=builder.compress_ratio,
    )


def _get_qsa_classes():
    C = _C
    if "QSAForwardMetadata" not in C:
        qsa_mod = sys.modules.get(_QSA_NAME)
        if qsa_mod is None:
            return C, None
        C["QSAForwardMetadata"] = qsa_mod.QSAForwardMetadata
        C["qsa_mod"] = qsa_mod
    return C, C.get("qsa_mod")


def _fast_prepare(self, input_batch, cudagraph_mode, block_tables, slot_mappings,
                  attn_groups, kv_cache_config, mod):
    import torch
    C = _get_classes(mod)
    qsa_on = _qsa_on()
    C, qsa_mod = _get_qsa_classes() if qsa_on else (C, None)
    _init_self(self)
    num_reqs = 1
    num_tokens = 3
    query_start_loc_cpu = torch.from_numpy(input_batch.query_start_loc_np)
    max_query_len = 3
    seq_lens_cpu_upper_bound = input_batch.seq_lens_cpu_upper_bound
    max_seq_len = int(seq_lens_cpu_upper_bound[0].item())
    is_prefilling = self._q4_meta_fast_is_prefilling
    idx_np = input_batch.idx_mapping_np
    if idx_np is not None and len(idx_np) > 0 and int(idx_np[0]) == 0:
        num_accepted_tokens = self.num_accepted_tokens_gpu[:1]
    else:
        num_accepted_tokens = self.num_accepted_tokens_gpu.index_select(
            0, input_batch.idx_mapping
        )
    num_decode_draft_tokens_cpu = self._q4_meta_fast_nddt

    mamba_group_ids, _ = self._get_mamba_group_info(kv_cache_config)
    mamba_group_index = {int(g): j for j, g in enumerate(mamba_group_ids)}
    ctx = self._mamba_ctx
    use_fused = _fused_on() and getattr(ctx, "is_initialized", False)
    entries = []
    if use_fused:
        for i in range(len(kv_cache_config.kv_cache_groups)):
            if i >= len(attn_groups) or not attn_groups[i]:
                continue
            gi = mamba_group_index.get(int(i))
            if gi is None:
                continue
            for attn_group in attn_groups[i]:
                b = attn_group.get_metadata_builder(0)
                cn = type(b).__name__
                if cn == "GDNAttentionMetadataBuilder":
                    entries.append((gi, b, 3))
                elif cn == "PleShortConvAttentionMetadataBuilder":
                    entries.append((gi, b, 1))
        if entries:
            fused_arg = _ensure_fused(self, ctx, entries)
            _run_fused(ctx, fused_arg, input_batch.seq_lens,
                       self.num_accepted_tokens_gpu, input_batch.idx_mapping)
        else:
            use_fused = False
    if not use_fused:
        all_group_indices = ctx.compute_aligned_state_indices(
            input_batch.seq_lens, num_reqs
        )
        for group_idx, group_id in enumerate(mamba_group_ids):
            for group in attn_groups[group_id]:
                builder = group.get_metadata_builder(0)
                if hasattr(builder, "mamba_aligned_state_indices"):
                    builder.mamba_aligned_state_indices = all_group_indices[group_idx]

    mamba_meta = C["MambaHybridAttnMetadata"](
        is_prefilling=is_prefilling,
        num_accepted_tokens=num_accepted_tokens,
        num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
    )
    attn_metadata = {}
    token_to_req_indices = None
    seq_lens = input_batch.seq_lens[:num_reqs]
    seq_lens_cpu_upper_bound = seq_lens_cpu_upper_bound[:num_reqs]
    qsl_gpu = self._q4_meta_fast_qsl
    tok_gpu = self._q4_meta_fast_tok
    num_groups = len(kv_cache_config.kv_cache_groups)
    for i in range(num_groups):
        if i >= len(attn_groups) or not attn_groups[i]:
            continue
        block_table = block_tables[i]
        slot_mapping = slot_mappings[i]
        common_extra = mamba_meta.get_extra_common_attn_kwargs(i, num_reqs)
        group_is_prefilling = common_extra.pop("is_prefilling", None)
        common = C["CommonAttentionMetadata"](
            query_start_loc=input_batch.query_start_loc,
            query_start_loc_cpu=query_start_loc_cpu,
            seq_lens=seq_lens,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            max_seq_len=max_seq_len,
            num_reqs=num_reqs,
            num_actual_tokens=num_tokens,
            max_query_len=max_query_len,
            block_table_tensor=block_table,
            slot_mapping=slot_mapping,
            causal=True,
            dcp_local_seq_lens=None,
            dcp_local_seq_lens_cpu_upper_bound=None,
            positions=input_batch.positions,
            is_prefilling=group_is_prefilling,
            mm_req_doc_ranges=None,
            rswa_prefix_lens=input_batch.prompt_lens,
            req_idx=None,
            _token_to_req_indices_cache=token_to_req_indices,
            **common_extra,
        )
        for attn_group in attn_groups[i]:
            builder = attn_group.get_metadata_builder(0)
            cn = type(builder).__name__
            if cn == "GDNAttentionMetadataBuilder":
                v = _ensure_gdn_const(builder, qsl_gpu, tok_gpu)
                (sql_v, ssi_v, ssm_v, masks_cpu, tok_i_v, non_spec_v, nat_v) = v
                if not use_fused:
                    aligned = builder.mamba_aligned_state_indices
                    ssi_v.copy_(aligned[:1, :3], non_blocking=True)
                    nat_v.copy_(num_accepted_tokens[:1], non_blocking=True)
                metadata = C["GDNAttentionMetadata"](
                    num_prefills=0,
                    num_prefill_tokens=0,
                    num_decodes=0,
                    num_decode_tokens=0,
                    num_spec_decodes=1,
                    num_spec_decode_tokens=3,
                    num_actual_tokens=num_tokens,
                    spec_query_start_loc=sql_v,
                    spec_state_indices_tensor=ssi_v,
                    spec_sequence_masks=ssm_v,
                    spec_sequence_masks_cpu=masks_cpu,
                    spec_token_indx=tok_i_v,
                    non_spec_token_indx=non_spec_v,
                    num_accepted_tokens=nat_v,
                    uniform_spec_sequence_length=3,
                )
            elif cn == "PleShortConvAttentionMetadataBuilder":
                v = _ensure_ple_const(builder, qsl_gpu, self.device)
                (sql_v, ssi_v, ssm_v, masks_cpu, nat_v, empty_state_v) = v
                if not use_fused:
                    aligned = builder.mamba_aligned_state_indices
                    ssi_v.copy_(aligned[:1, 0], non_blocking=True)
                    nat_v.copy_(num_accepted_tokens[:1], non_blocking=True)
                metadata = C["PleShortConvAttentionMetadata"](
                    num_prefills=0,
                    num_prefill_tokens=0,
                    num_decodes=0,
                    num_decode_tokens=0,
                    num_reqs=1,
                    num_spec_decodes=1,
                    num_spec_decode_tokens=3,
                    num_actual_tokens=num_tokens,
                    spec_query_len=3,
                    max_prefill_query_len=0,
                    query_start_loc=common.query_start_loc,
                    state_indices_tensor=empty_state_v,
                    has_initial_states_p=None,
                    has_initial_states_d=None,
                    non_spec_query_start_loc=None,
                    spec_query_start_loc=sql_v,
                    spec_state_indices_tensor=ssi_v,
                    spec_sequence_masks=ssm_v,
                    spec_token_indx=None,
                    non_spec_token_indx=None,
                    num_accepted_tokens=nat_v,
                    num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
                    query_start_loc_p=None,
                    query_start_loc_d=None,
                    state_indices_tensor_p=None,
                    state_indices_tensor_d=None,
                    seq_lens=common.seq_lens,
                )
            elif (cn == "QSAMetadataBuilder" and qsa_on
                  and qsa_mod is not None and "QSAForwardMetadata" in C):
                metadata = _qsa_fast_build(builder, common, qsa_mod, C)
            else:
                extra_kwargs = mamba_meta.get_extra_attn_kwargs(builder, num_reqs)
                metadata = attn_group.build_metadata(
                    common, 0, **extra_kwargs
                )
            for layer_name in attn_group.layer_names:
                attn_metadata[layer_name] = metadata
        token_to_req_indices = common._token_to_req_indices_cache
    _FAST_N[0] += 1
    if _DBG and (_FAST_N[0] <= 5 or _FAST_N[0] % 500 == 0):
        _log("fast prepare_attn #%d fused=%s" % (_FAST_N[0], use_fused))
    return attn_metadata


def _make_wrapper(orig, mod):
    def prepare_attn(self, input_batch, cudagraph_mode, block_tables, slot_mappings,
                     attn_groups, kv_cache_config, for_capture=False,
                     ubatch_idx=0, model_specific_attn_metadata=None):
        if not _disabled():
            reason = None
            try:
                reason = _eligible(self, input_batch, cudagraph_mode, attn_groups,
                                   kv_cache_config, for_capture, ubatch_idx,
                                   model_specific_attn_metadata, mod)
                if reason is None:
                    return _fast_prepare(self, input_batch, cudagraph_mode,
                                         block_tables, slot_mappings, attn_groups,
                                         kv_cache_config, mod)
            except Exception:
                if _FALLBACK_N[0] < 10:
                    _FALLBACK_N[0] += 1
                    _log("fast prepare_attn failed, falling back\n"
                         + traceback.format_exc())
            if reason is not None and _DBG and _FALLBACK_N[0] < 10:
                _FALLBACK_N[0] += 1
                _log("fallback reason=%s" % reason)
        return orig(self, input_batch, cudagraph_mode, block_tables, slot_mappings,
                    attn_groups, kv_cache_config, for_capture, ubatch_idx,
                    model_specific_attn_metadata)
    return prepare_attn


def _patch(module):
    cls = getattr(module, "MambaHybridModelState", None)
    if cls is None or getattr(cls, "_q4_meta_fast_patched", False):
        return
    orig = cls.prepare_attn
    cls.prepare_attn = _make_wrapper(orig, module)
    cls._q4_meta_fast_patched = True
    _log("patched MambaHybridModelState.prepare_attn")


class _PostImportPatcher:
    def find_spec(self, fullname, path=None, target=None):
        if fullname != _MAMBA_NAME:
            return None
        spec = None
        for f in sys.meta_path:
            if f is self:
                continue
            try:
                spec = f.find_spec(fullname, path, target)
            except Exception:
                spec = None
            if spec is not None:
                break
        if spec is None or spec.loader is None:
            return None
        loader = spec.loader
        orig_exec = loader.exec_module

        def exec_module(module):
            orig_exec(module)
            try:
                _patch(module)
            except Exception:
                _log("patch failed\n" + traceback.format_exc())

        try:
            loader.exec_module = exec_module
        except Exception:
            return spec
        return spec


_INSTALLED = False


def install():
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True
    mod = sys.modules.get(_MAMBA_NAME)
    if mod is not None:
        _patch(mod)
    qsa_mod = sys.modules.get(_QSA_NAME)
    if qsa_mod is not None and hasattr(qsa_mod, "QSAForwardMetadata"):
        _C["QSAForwardMetadata"] = qsa_mod.QSAForwardMetadata
        _C["qsa_mod"] = qsa_mod
    sys.meta_path.insert(0, _PostImportPatcher())
    _log("installed enabled=%s toggle=%r fused=%s qsa=%s" % (
        _ENABLED, _TOGGLE, _fused_on(), _qsa_on()))
