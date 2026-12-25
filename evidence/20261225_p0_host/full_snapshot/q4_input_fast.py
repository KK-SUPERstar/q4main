"""Q4 P0 host input-preparation fast path for single-request MTP verify (M=3).

In the steady BF16 TP2 FULL-graph decode path, GPUModelRunner.prepare_inputs
runs once per step with one request, num_scheduled_tokens=3 (1 bonus + 2 draft),
num_reqs_after_padding=1 and idx_mapping=[0].  The generic code still:

  * fills the is_padding buffer every step,
  * uploads idx_mapping, cu_num_logits and query_start_loc through
    async_tensor_h2d every step even though all three are constants [0],
    [0, 3], [0, 3] in this shape,
  * allocates fresh expanded_idx_mapping / expanded_local_pos tensors and
    launches _expand_idx_mapping_kernel,
  * launches separate _prepare_pos_seq_lens_kernel and
    _combine_sampled_and_draft_tokens_kernel.

This shim keeps exactly the same persistent input buffers and metadata objects
but skips the constant H2D uploads / padding fills / expand allocation, and
fuses the two dynamic input kernels into one small Triton launch writing the
same positions, seq_lens, input_ids and logits_indices values.  Anything
outside the exact steady shape (or any exception) falls back to the original
prepare_inputs untouched.

Runtime switches:
  Q4_INPUT_FAST=0                  disable (default enabled)
  Q4_INPUT_FAST_TOGGLE=<path>      if <path> exists, disable (A/B in one run)
  Q4_INPUT_FAST_DBG=1              log fast/fallback decisions
"""
import os
import sys
import traceback

_ENABLED = os.environ.get("Q4_INPUT_FAST", "1") != "0"
_TOGGLE = os.environ.get("Q4_INPUT_FAST_TOGGLE", "")
_DBG = os.environ.get("Q4_INPUT_FAST_DBG", "0") == "1"
_RUNNER_NAME = "vllm.v1.worker.gpu.model_runner"
_LOG_N = [0]
_FAST_N = [0]
_FALLBACK_N = [0]
_K = {}
_VIEWS = {}


def _log(msg, limit=20):
    if _LOG_N[0] >= limit and not _DBG:
        return
    _LOG_N[0] += 1
    try:
        sys.stderr.write("[q4inputfast] " + msg + "\n")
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


def _capturing():
    try:
        import torch
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return True


def _get_kernel():
    k = _K.get("fused")
    if k is not None:
        return k
    import triton
    import triton.language as tl

    @triton.jit
    def _q4_input_fused_kernel(
        idx_mapping_ptr,
        num_computed_ptr,
        prefill_len_ptr,
        last_sampled_ptr,
        draft_tokens_ptr,
        draft_tokens_stride,
        positions_ptr,
        seq_lens_ptr,
        input_ids_ptr,
        logits_indices_ptr,
        BLOCK: tl.constexpr,
        NUM_TOKENS: tl.constexpr,
        NUM_DRAFT: tl.constexpr,
    ):
        req_state = tl.load(idx_mapping_ptr).to(tl.int64)
        num_comp = tl.load(num_computed_ptr + req_state)
        prefill_len = tl.load(prefill_len_ptr + req_state)
        offs = tl.arange(0, BLOCK)
        mask = offs < NUM_TOKENS
        tl.store(positions_ptr + offs, num_comp + offs, mask=mask)
        seq_len = num_comp + NUM_TOKENS
        tl.store(seq_lens_ptr, seq_len)
        # logits_start = query_end - num_logits = 3 - 3 = 0
        tl.store(logits_indices_ptr + offs, offs, mask=mask)
        if seq_len <= prefill_len:
            return
        first_logit_seq_pos = seq_len - NUM_TOKENS
        if first_logit_seq_pos >= prefill_len:
            last = tl.load(last_sampled_ptr + req_state)
            tl.store(input_ids_ptr, last)
        dmask = offs < NUM_DRAFT
        draft = tl.load(
            draft_tokens_ptr + req_state * draft_tokens_stride + offs,
            mask=dmask,
        )
        tl.store(
            input_ids_ptr + (NUM_TOKENS - NUM_DRAFT) + offs,
            draft,
            mask=dmask,
        )

    _K["fused"] = _q4_input_fused_kernel
    return _q4_input_fused_kernel


def _eligible(self, scheduler_output, batch_req_state, batch_desc):
    from vllm import envs

    if not getattr(envs, "VLLM_MOE_SKIP_PADDING", False):
        return "skip_padding_off"
    if _capturing():
        return "capturing"
    if getattr(self, "_runtime_prep_cache", None) is None:
        return "no_prep_cache"
    if getattr(self, "adaptive_verification", None) is not None:
        return "adaptive_verification"
    if getattr(self, "pcp_manager", None) is not None:
        return "pcp"
    if getattr(self.model_config, "rswa_window", None) is not None:
        return "rswa"
    if int(getattr(self, "max_num_reqs", 0)) != 1:
        return "max_num_reqs!=1"
    if int(self.model_state.num_new_sampled_tokens_per_step) != 1:
        return "bonus_tokens!=1"
    if len(batch_req_state.req_ids) != 1:
        return "num_reqs!=1"
    if int(batch_req_state.num_tokens) != 3:
        return "num_tokens!=3"
    desc_tokens = int(getattr(batch_desc, "num_tokens", 0) or 0)
    if max(3, desc_tokens) != 3:
        return "after_padding!=3"
    desc_reqs = getattr(batch_desc, "num_reqs", None)
    if desc_reqs is not None and int(desc_reqs) != 1:
        return "num_reqs_padded!=1"
    if bool(batch_req_state.has_prefill):
        return "has_prefill"
    if not scheduler_output.scheduled_spec_decode_tokens:
        return "no_draft_tokens"
    nd = batch_req_state.num_draft_tokens_np
    if nd is None or len(nd) != 1 or int(nd[0]) != 2:
        return "draft_per_req!=2"
    ns = batch_req_state.num_scheduled_tokens
    if ns is None or len(ns) != 1 or int(ns[0]) != 3:
        return "scheduled!=3"
    idx_np = batch_req_state.idx_mapping_np
    if idx_np is None or len(idx_np) != 1 or int(idx_np[0]) != 0:
        return "idx_mapping!=0"
    if bool(batch_req_state.is_prefilling_np[0]):
        return "prefilling"
    prad = getattr(batch_req_state, "prefill_runs_as_decode_np", None)
    if prad is not None and len(prad) > 0 and bool(prad[0]):
        return "prefill_as_decode"
    if getattr(batch_req_state, "max_seq_len_np", None) is not None:
        # only matters if downstream expects it; preserve by falling back
        return "max_seq_len_np"
    draft_tokens = getattr(self.req_states, "draft_tokens", None)
    if draft_tokens is None:
        return "no_draft_tensor"
    if draft_tokens.shape[-1] < 2:
        return "draft_tensor_small"
    return None


def _setup(self, idx_np):
    import torch
    from vllm.utils.torch_utils import async_tensor_h2d

    pc = self._runtime_prep_cache
    ib = self.input_buffers
    dev = self.device
    ib.is_padding[:3].fill_(False)
    idx_view = pc.idx_mapping[:1]
    async_tensor_h2d(idx_np, out=idx_view)
    cu_np = pc.cu_num_logits_np[:2]
    cu_np[0] = 0
    cu_np[1] = 3
    cu_view = pc.cu_num_logits[:2]
    async_tensor_h2d(cu_np, out=cu_view)
    qsl_np = pc.query_start_loc_np[:2]
    qsl_np[0] = 0
    qsl_np[1] = 3
    async_tensor_h2d(qsl_np, out=ib.query_start_loc)
    qsl_view = ib.query_start_loc[:2]
    expanded_idx = torch.zeros(3, dtype=torch.int64, device=dev)
    expanded_local_pos = torch.tensor([0, 1, 2], dtype=torch.int32, device=dev)
    logits_out = pc.logits_indices[:3]
    slub_np = pc.seq_lens_cpu_upper_bound_np[:1]
    slub_t = torch.from_numpy(slub_np)
    _VIEWS[id(self)] = {
        "idx": idx_view,
        "cu_gpu": cu_view,
        "cu_np": cu_np,
        "qsl_gpu": qsl_view,
        "qsl_np": qsl_np,
        "expanded_idx": expanded_idx,
        "expanded_local_pos": expanded_local_pos,
        "logits_out": logits_out,
        "slub_np": slub_np,
        "slub_t": slub_t,
    }
    self._q4_input_dirty = False


def _fast_prepare(self, scheduler_output, batch_req_state, batch_desc):
    import numpy as np
    import torch
    from vllm.v1.worker.gpu.input_batch import InputBatch

    idx_np = batch_req_state.idx_mapping_np
    if getattr(self, "_q4_input_dirty", True) or id(self) not in _VIEWS:
        _setup(self, idx_np)
    v = _VIEWS[id(self)]
    req_states = self.req_states
    ib = self.input_buffers
    num_computed_tokens_np = req_states.num_computed_tokens_np[idx_np]
    slub_np = v["slub_np"]
    np.add(num_computed_tokens_np, batch_req_state.num_scheduled_tokens, out=slub_np)
    k = _get_kernel()
    draft_tokens = req_states.draft_tokens
    k[(1,)](
        v["idx"],
        req_states.num_computed_tokens.gpu,
        req_states.prefill_len.gpu,
        req_states.last_sampled_tokens,
        draft_tokens,
        int(draft_tokens.stride(0)),
        ib.positions,
        ib.seq_lens,
        ib.input_ids,
        v["logits_out"],
        BLOCK=4,
        NUM_TOKENS=3,
        NUM_DRAFT=2,
        num_warps=1,
    )
    input_batch = InputBatch(
        req_ids=batch_req_state.req_ids,
        num_reqs=1,
        num_reqs_after_padding=1,
        idx_mapping=v["idx"],
        idx_mapping_np=idx_np,
        expanded_idx_mapping=v["expanded_idx"],
        expanded_local_pos=v["expanded_local_pos"],
        num_scheduled_tokens=batch_req_state.num_scheduled_tokens,
        num_tokens=3,
        num_tokens_after_padding=3,
        num_draft_tokens=2,
        num_draft_tokens_per_req=batch_req_state.num_draft_tokens_np,
        query_start_loc=v["qsl_gpu"],
        query_start_loc_np=v["qsl_np"],
        seq_lens=ib.seq_lens[:1],
        seq_lens_cpu_upper_bound=v["slub_t"],
        dcp_local_seq_lens=None,
        num_computed_tokens_np=num_computed_tokens_np,
        prefill_len_np=batch_req_state.prefill_len_np,
        num_computed_prefill_tokens_np=batch_req_state.num_computed_prefill_tokens_np,
        is_prefilling_np=batch_req_state.is_prefilling_np,
        has_prefill=False,
        decode_graph_eligible=batch_req_state.decode_graph_eligible,
        max_seq_len_np=batch_req_state.max_seq_len_np,
        input_ids=ib.input_ids[:3],
        positions=ib.positions[:3],
        is_padding=ib.is_padding[:3],
        logits_indices=v["logits_out"],
        cu_num_logits=v["cu_gpu"],
        cu_num_logits_np=v["cu_np"],
        has_structured_output_reqs=scheduler_output.has_structured_output_requests,
        prompt_lens=None,
        fast_prefill=None,
        max_query_len=None,
        dcp_local_seq_lens_cpu_upper_bound=None,
        prefill_runs_as_decode_np=batch_req_state.prefill_runs_as_decode_np,
    )
    _FAST_N[0] += 1
    if _DBG and (_FAST_N[0] <= 5 or _FAST_N[0] % 500 == 0):
        _log("fast prepare_inputs #%d" % _FAST_N[0])
    return input_batch


def _make_wrapper(orig):
    def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc,
                       num_active_loras):
        if not _disabled():
            reason = None
            try:
                reason = _eligible(self, scheduler_output, batch_req_state, batch_desc)
                if reason is None:
                    return _fast_prepare(self, scheduler_output, batch_req_state,
                                         batch_desc)
            except Exception:
                self._q4_input_dirty = True
                if _FALLBACK_N[0] < 10:
                    _FALLBACK_N[0] += 1
                    _log("fast prepare_inputs failed, falling back\n"
                         + traceback.format_exc())
            else:
                if reason is not None and _DBG and _FALLBACK_N[0] < 10:
                    _FALLBACK_N[0] += 1
                    _log("fallback reason=%s" % reason)
        self._q4_input_dirty = True
        return orig(self, scheduler_output, batch_req_state, batch_desc,
                    num_active_loras)
    return prepare_inputs


def _patch(module):
    cls = getattr(module, "GPUModelRunner", None)
    if cls is None or getattr(cls, "_q4_input_fast_patched", False):
        return
    orig = cls.prepare_inputs
    cls.prepare_inputs = _make_wrapper(orig)
    cls._q4_input_fast_patched = True
    _log("patched GPUModelRunner.prepare_inputs")


class _PostImportPatcher:
    def find_spec(self, fullname, path=None, target=None):
        if fullname != _RUNNER_NAME:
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
    mod = sys.modules.get(_RUNNER_NAME)
    if mod is not None:
        _patch(mod)
    sys.meta_path.insert(0, _PostImportPatcher())
    _log("installed enabled=%s toggle=%r" % (_ENABLED, _TOGGLE))
