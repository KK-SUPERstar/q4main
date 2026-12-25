"""Q4 host-side fast paths (opt-in via Q4_HOST_FAST=1 / Q4_EMB_FULL=1).

Both paths are numerically identical to the generic code:

1) Qwen4ExpModelState.prepare_inputs: per decode step the generic code issues
   ~10 tiny torch ops (fill_/to/index/ge/clamp_min/new_full/where/copy_ + the
   ple_query_start_loc copy_), each costing ~0.25-0.7 ms of host launch time on
   Hygon.  This replaces the whole n-gram context build + query_start_loc copy
   with ONE small triton kernel writing the same persistent buffers.

2) Q4_EMB_FULL=1: the target VocabParallelEmbedding (TP-sharded vocab) does a
   mask + embedding + masked_fill + TP all-reduce per step for 3 token ids.
   We all-gather the full embedding table once and do a single local
   F.embedding lookup (exact same bf16 rows; no collective, no masking).

Any unexpected shape / dtype / capture context falls back to the original.

Enabled only when env Q4_HOST_FAST=1 (default "1" here; set 0 to disable).
Q4_EMB_FULL defaults to "0" (enable explicitly).
"""
import os
import sys
import traceback

_EMB_FULL = os.environ.get("Q4_EMB_FULL", "0") == "1"
_HOST_FAST = os.environ.get("Q4_HOST_FAST", "1") == "1"

_K = {}


def _log(msg):
    try:
        sys.stderr.write("[q4hostfast] " + msg + "\n")
        sys.stderr.flush()
    except Exception:
        pass


def _capturing():
    try:
        import torch
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return True


def _get_kernel():
    k = _K.get("prep")
    if k is not None:
        return k
    import triton
    import triton.language as tl

    @triton.jit
    def _q4_prep_inputs_kernel(
        ctx_ptr, qsl_out_ptr, qsl_in_ptr,
        end_ptr, idx_ptr, tok_ptr,
        n_reqs, n_reqs_padded, eos, tok_stride, idx_stride,
        CTX: tl.constexpr,
    ):
        row = tl.arange(0, 8)
        col = tl.arange(0, 8)
        mrow = row < n_reqs_padded
        mcol = col < CTX
        rvalid = row < n_reqs
        req = tl.load(idx_ptr + row * idx_stride, mask=rvalid, other=0).to(tl.int64)
        end = tl.load(end_ptr + req, mask=rvalid, other=0).to(tl.int32)
        tidx = end[:, None] + (col[None, :] - CTX)
        mo = rvalid[:, None] & mrow[:, None] & mcol[None, :]
        ok = mo & (tidx >= 0)
        safe = tl.where(tidx >= 0, tidx, 0)
        vals = tl.load(tok_ptr + req[:, None] * tok_stride + safe, mask=ok, other=0)
        vals = tl.where(ok, vals, eos).to(tl.int32)
        tl.store(
            ctx_ptr + row[:, None] * CTX + col[None, :],
            vals,
            mask=mrow[:, None] & mcol[None, :],
        )
        i = tl.arange(0, 16)
        mq = i < (n_reqs_padded + 1)
        q = tl.load(qsl_in_ptr + i, mask=mq, other=0)
        tl.store(qsl_out_ptr + i, q.to(tl.int32), mask=mq)

    _K["prep"] = _q4_prep_inputs_kernel
    return _q4_prep_inputs_kernel


def _can_fast(self, input_batch, req_states):
    import torch
    if not getattr(self, "uses_ngram_embedding", False):
        return False
    if _capturing():
        return False
    npr = int(input_batch.num_reqs)
    npp = int(input_batch.num_reqs_after_padding)
    if npp < 0 or npp > 8 or npr > npp:
        return False
    ctx_len = int(self.ngram_context_len)
    if ctx_len <= 0 or ctx_len > 8:
        return False
    ctx = self.ngram_context
    if ctx.dtype != torch.int32 or ctx.stride(1) != 1 or ctx.stride(0) != ctx_len:
        return False
    if ctx.shape[0] < npp:
        return False
    qsl_out = self.ple_query_start_loc
    qsl_in = input_batch.query_start_loc
    if qsl_out.dtype != torch.int32 or qsl_in.dtype != torch.int32:
        return False
    if qsl_out.numel() < npp + 1 or qsl_in.numel() < npp + 1:
        return False
    if qsl_in.stride(0) != 1:
        return False
    if qsl_out.stride(0) != 1:
        return False
    idx = input_batch.idx_mapping
    if idx.numel() < npr or idx.stride(0) != 1:
        return False
    end = req_states.num_computed_tokens.gpu
    tok = req_states.all_token_ids.gpu
    if end.stride(0) != 1 or tok.stride(1) != 1:
        return False
    if not (tok.dtype == torch.int32 and end.dtype in (torch.int32, torch.int64)):
        return False
    if not (idx.dtype in (torch.int32, torch.int64)):
        return False
    if self.ngram_context.device != ctx.device:
        return False
    return True


def _patch_model_state(mod):
    cls = mod.Qwen4ExpModelState
    if getattr(cls, "_q4_host_fast_patched", False):
        return
    orig_pe = cls.prepare_inputs
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    def prepare_inputs(self, input_batch, req_states):
        if _HOST_FAST:
            try:
                if _can_fast(self, input_batch, req_states):
                    import torch
                    npr = int(input_batch.num_reqs)
                    npp = int(input_batch.num_reqs_after_padding)
                    ctx_len = int(self.ngram_context_len)
                    ctx = self.ngram_context[:npp]
                    qsl_out = self.ple_query_start_loc[: npp + 1]
                    qsl_in = input_batch.query_start_loc
                    idx = input_batch.idx_mapping
                    end = req_states.num_computed_tokens.gpu
                    tok = req_states.all_token_ids.gpu
                    k = _get_kernel()
                    k[(1,)](
                        ctx, qsl_out, qsl_in, end, idx, tok,
                        npr, npp, int(self.ngram_eos_token_id),
                        int(tok.stride(0)), int(idx.stride(0)),
                        CTX=ctx_len, num_warps=1,
                    )
                    model_inputs = DefaultModelState.prepare_inputs(self, input_batch, req_states)
                    model_inputs.update(query_start_loc=qsl_out, ngram_context=ctx)
                    return model_inputs
            except Exception:
                _log("prepare_inputs fast path failed; fallback\n" + traceback.format_exc())
        return orig_pe(self, input_batch, req_states)

    cls.prepare_inputs = prepare_inputs
    cls._q4_host_fast_patched = True
    _log("Qwen4ExpModelState.prepare_inputs fast path patched")


_EMB_PENDING = []   # weakrefs to VocabParallelEmbedding instances awaiting check
_FULL_TABLES = {}   # dedupe key -> full (gathered) embedding table


def _emb_eligible(emb):
    import torch
    si = getattr(emb, "shard_indices", None)
    if si is None:
        return False
    if getattr(emb, "tp_size", None) != 2 or getattr(emb, "num_added_embeddings", 0) != 0:
        return False
    padded = getattr(emb, "num_embeddings_padded", None)
    if padded is None or padded % 2 != 0:
        return False
    if si.num_org_elements != si.num_org_elements_padded:
        return False
    if si.num_org_elements != padded // 2:
        return False
    if si.org_vocab_start_index != emb.tp_rank * si.num_org_elements:
        return False
    w = getattr(emb, "weight", None)
    if w is None or w.ndim != 2 or w.shape[0] != si.num_org_elements:
        return False
    if w.dtype != torch.bfloat16:
        return False
    return True


def _prepare_emb_tables():
    """Build full-table lookups for every registered eligible embedding.

    Must be called in eager (non-capturing) context: uses all_gather, which is
    a collective and must be issued in the same order on both TP ranks.
    """
    import torch
    from vllm.distributed import tensor_model_parallel_all_gather
    while _EMB_PENDING:
        ref = _EMB_PENDING.pop(0)
        emb = ref() if callable(ref) else ref
        if emb is None or getattr(emb, "_q4_emb_checked", False):
            continue
        emb._q4_emb_checked = True
        try:
            if not _emb_eligible(emb):
                _log("embed instance not eligible (rows=%s)" % getattr(emb, "num_embeddings_padded", "?"))
                continue
            w = emb.weight
            key = (w.data_ptr(), tuple(w.shape), str(w.dtype))
            full = _FULL_TABLES.get(key)
            if full is None:
                with torch.no_grad():
                    full = tensor_model_parallel_all_gather(w.contiguous(), dim=0).contiguous()
                if full.shape[0] != emb.num_embeddings_padded or full.dtype != w.dtype:
                    raise RuntimeError("unexpected gathered table %s %s" % (tuple(full.shape), full.dtype))
                _FULL_TABLES[key] = full
                _log("built full embed table %s (%s) ptr=%s" % (tuple(full.shape), full.dtype, hex(w.data_ptr())))
            else:
                _log("reused full embed table ptr=%s" % hex(w.data_ptr()))
            emb._q4_full_weight = full
        except Exception:
            _log("embed table prepare failed\n" + traceback.format_exc())


def _patch_embed(model_mod, vpe_mod):
    """Full-table embedding lookup for Qwen4 TP-sharded embeddings.

    Replaces mask + sharded embedding + masked_fill + TP all-reduce with one
    local F.embedding lookup against a pre-gathered full table.  Applies to
    every plain VocabParallelEmbedding instance (target embed_tokens and the
    MTP draft embed_tokens); the pre-gather runs once in eager mode before
    graph capture, so the captured graphs contain only a plain gather.
    """
    if not _EMB_FULL:
        return
    vcls = vpe_mod.VocabParallelEmbedding
    if not getattr(vcls, "_q4_emb_full_patched", False):
        import weakref
        orig_init = vcls.__init__
        orig_fwd = vcls.forward

        def __init__(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            if type(self) is vcls:
                try:
                    _EMB_PENDING.append(weakref.ref(self))
                except Exception:
                    pass

        def forward(self, input_):
            if type(self) is vcls:
                try:
                    import torch
                    if getattr(self, "_q4_full_weight", None) is None:
                        if not getattr(self, "_q4_emb_checked", False):
                            if _capturing():
                                return orig_fwd(self, input_)
                            _prepare_emb_tables()
                        if getattr(self, "_q4_full_weight", None) is None and not getattr(self, "_q4_emb_checked", False):
                            return orig_fwd(self, input_)
                    full = getattr(self, "_q4_full_weight", None)
                    if full is not None:
                        ids = input_
                        if ids.dtype != torch.int64:
                            ids = ids.long()
                        if not getattr(self, "_q4_emb_used", False):
                            self._q4_emb_used = True
                            _log("full-table embed lookup active %s ids=%s" % (
                                tuple(full.shape), tuple(ids.shape)))
                        return torch.nn.functional.embedding(ids, full)
                except Exception:
                    _log("embed fast path failed; fallback\n" + traceback.format_exc())
            return orig_fwd(self, input_)

        vcls.__init__ = __init__
        vcls.forward = forward
        vcls._q4_emb_full_patched = True
        _log("VocabParallelEmbedding full-table fast path installed")


_MODEL_NAME = "vllm.models.qwen4_exp.amd.model"
_STATE_NAME = "vllm.models.qwen4_exp.amd.model_state"
_VPE_NAME = "vllm.model_executor.layers.vocab_parallel_embedding"


def _on_import(name, module):
    try:
        if name == _STATE_NAME:
            _patch_model_state(module)
        if _EMB_FULL:
            mm = sys.modules.get(_MODEL_NAME)
            vm = sys.modules.get(_VPE_NAME)
            if mm is not None and vm is not None:
                _patch_embed(mm, vm)
    except Exception:
        _log("patch failed for %s\n%s" % (name, traceback.format_exc()))


class _PostImportPatcher:
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in (_MODEL_NAME, _STATE_NAME, _VPE_NAME):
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
        name = fullname

        def exec_module(module):
            orig_exec(module)
            _on_import(name, module)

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
    if not (_HOST_FAST or _EMB_FULL):
        return
    sys.meta_path.insert(0, _PostImportPatcher())
    _INSTALLED = True
    _log("installed (host_fast=%s emb_full=%s)" % (_HOST_FAST, _EMB_FULL))