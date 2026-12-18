"""Q4 single-request spec-decode attention-metadata fast path (host side).

ENABLED ONLY when env Q4_ATTN_FAST=1. sitecustomize installs a tiny
post-import hook; when `vllm.v1.attention.backends.gdn_attn` is imported the
GDNAttentionMetadataBuilder methods are wrapped:

  * build(): for the single-request spec-decode step (num_reqs=1,
    num_actual_tokens=3, 2 drafts accepted) the generic staging path issues
    ~15 tiny D2D copy_/fill_/arange ops into the FULL-cudagraph persistent
    buffers every step. The constant fields (spec_query_start_loc [0,3],
    spec_token_indx [0,1,2], spec_sequence_masks [True], empty
    non_spec_token_indx) are written once; each step only stages
    spec_state_indices (1 row) and num_accepted_tokens (1 int). Metadata
    returned points at the SAME persistent buffer slices the generic path
    returns, so graph replay sees identical addresses.
  * update_block_table(): later mamba groups re-gather their own state indices;
    for the single-row batch the trailing fill_ of an empty padding slice is
    skipped.

Any unexpected shape falls back to the original implementation. Capture
(torch stream capturing) always uses the original path.

WARNING (runL, 2026-12-18): first clean 256-token run was NOT token-exact vs
bench_dist_07 (first difference at token 3/4/3/3 across 4 prompts; acceptance
length collapsed 2.25 -> ~1.4). Root cause not yet localized (suspect:
per-step fields omitted from the once-only init, buffer lifetime, or
update_block_table replace semantics). Do NOT enable in a baseline until a
Q4_ATTN_FAST_DBG field-by-field diff is clean and 4x256 exactness passes.
"""
import os
import sys
import traceback
import dataclasses

_TARGETS = {}
_DBG_B = [int(os.environ.get("Q4_ATTN_FAST_DBG", "0") or 0)]
_DBG_U = [int(os.environ.get("Q4_ATTN_FAST_DBG", "0") or 0)]

def _dbg_b():
    return _DBG_B[0] > 0

def _dbg_u():
    return _DBG_U[0] > 0


def _log(msg):
    try:
        sys.stderr.write("[q4attnfast] " + msg + "\n")
        sys.stderr.flush()
    except Exception:
        pass


def _capturing():
    try:
        import torch
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return True


def _patch_gdn(mod):
    cls = mod.GDNAttentionMetadataBuilder
    if getattr(cls, "_q4_attn_fast_patched", False):
        return
    orig_build = cls.build
    orig_update = cls.update_block_table
    orig_capture = cls.build_for_cudagraph_capture

    def build_for_cudagraph_capture(self, common_attn_metadata):
        self._q4_in_capture = True
        try:
            return orig_capture(self, common_attn_metadata)
        finally:
            self._q4_in_capture = False

    def _is_fast(self, m, num_accepted_tokens, nddt):
        try:
            if getattr(self, "_q4_in_capture", False) or _capturing():
                return False
            if not (self.use_full_cuda_graph and self.use_spec_decode):
                return False
            if self.num_spec != 2:
                return False
            if getattr(self, "mamba_aligned_state_indices", None) is None:
                return False
            if m.num_reqs != 1 or m.num_actual_tokens != 3:
                return False
            if num_accepted_tokens is None or nddt is None:
                return False
            if nddt.numel() != 1 or int(nddt[0]) != 2:
                return False
            if num_accepted_tokens.numel() != 1:
                return False
            if self.decode_cudagraph_max_bs < 3:
                return False
            return True
        except Exception:
            return False

    def build(self, common_prefix_len, common_attn_metadata,
              num_accepted_tokens=None, num_decode_draft_tokens_cpu=None,
              fast_build=False):
        m = common_attn_metadata
        if not _is_fast(self, m, num_accepted_tokens, num_decode_draft_tokens_cpu):
            return orig_build(self, common_prefix_len, common_attn_metadata,
                              num_accepted_tokens, num_decode_draft_tokens_cpu,
                              fast_build)
        try:
            if _dbg_b():
                _DBG_B[0] -= 1
                orig_meta = orig_build(self, common_prefix_len, common_attn_metadata,
                                       num_accepted_tokens, num_decode_draft_tokens_cpu,
                                       fast_build)
                _log("DBG build cls=%s num_reqs=%s ntok=%s nddt=%s aligned_shape=%s cap=%s" % (
                    type(self).__name__, m.num_reqs, m.num_actual_tokens,
                    int(num_decode_draft_tokens_cpu[0]),
                    tuple(self.mamba_aligned_state_indices.shape), _capturing()))
                _log("DBG orig spec_state_indices=%s spec_qsl=%s tokidx=%s masks=%s nat=%s unif=%s" % (
                    orig_meta.spec_state_indices_tensor.tolist(),
                    orig_meta.spec_query_start_loc.tolist(),
                    orig_meta.spec_token_indx.tolist(),
                    orig_meta.spec_sequence_masks.tolist(),
                    orig_meta.num_accepted_tokens.tolist(),
                    orig_meta.uniform_spec_sequence_length))
                _log("DBG aligned_row=%s" % (self.mamba_aligned_state_indices[:1, :3].tolist(),))
                return orig_meta
            if not getattr(self, "_q4_fast_init_done", False):
                import torch
                dev = self.spec_query_start_loc.device
                self.spec_query_start_loc[:2].copy_(
                    torch.tensor([0, 3], dtype=self.spec_query_start_loc.dtype,
                                 device=dev))
                self.spec_token_indx[:3].copy_(
                    torch.arange(3, dtype=self.spec_token_indx.dtype, device=dev))
                self.spec_sequence_masks[:1].fill_(True)
                self._q4_fast_masks_cpu = torch.ones(1, dtype=torch.bool)
                self._q4_fast_init_done = True
            blk = self.mamba_aligned_state_indices[:1, :3]
            self.spec_state_indices_tensor[:1].copy_(blk, non_blocking=True)
            self.num_accepted_tokens[:1].copy_(num_accepted_tokens, non_blocking=True)
            return mod.GDNAttentionMetadata(
                num_prefills=0,
                num_prefill_tokens=0,
                num_decodes=0,
                num_decode_tokens=0,
                num_spec_decodes=1,
                num_spec_decode_tokens=3,
                num_actual_tokens=m.num_actual_tokens,
                spec_query_start_loc=self.spec_query_start_loc[:2],
                spec_state_indices_tensor=self.spec_state_indices_tensor[:1],
                spec_sequence_masks=self.spec_sequence_masks[:1],
                spec_sequence_masks_cpu=self._q4_fast_masks_cpu,
                spec_token_indx=self.spec_token_indx[:3],
                non_spec_token_indx=self.non_spec_token_indx[:0],
                num_accepted_tokens=self.num_accepted_tokens[:1],
                uniform_spec_sequence_length=3,
            )
        except Exception:
            _log("fast build failed, falling back\n" + traceback.format_exc())
            return orig_build(self, common_prefix_len, common_attn_metadata,
                              num_accepted_tokens, num_decode_draft_tokens_cpu,
                              fast_build)

    def update_block_table(self, metadata, blk_table, slot_mapping):
        m = metadata
        try:
            if (
                not getattr(self, "_q4_in_capture", False)
                and not _capturing()
                and self.use_full_cuda_graph
                and self.use_spec_decode
                and self.num_spec == 2
                and getattr(self, "mamba_aligned_state_indices", None) is not None
                and m.num_prefills == 0
                and m.num_decodes == 0
                and m.num_spec_decodes == 1
                and m.num_spec_decode_tokens == 3
                and m.checkpoint is None
                and m.spec_state_indices_tensor is not None
                and m.spec_state_indices_tensor.shape[0] == 1
            ):
                if _dbg_u():
                    _DBG_U[0] -= 1
                    want = self.mamba_aligned_state_indices[:1, :3].clone()
                    r = orig_update(self, metadata, blk_table, slot_mapping)
                    _log("DBG update cls=%s want=%s got=%s same=%s" % (
                        type(self).__name__, want.tolist(),
                        r.spec_state_indices_tensor.tolist(),
                        bool((r.spec_state_indices_tensor == want).all().item())))
                    return r
                self.spec_state_indices_tensor[:1].copy_(
                    self.mamba_aligned_state_indices[:1, :3], non_blocking=True)
                return dataclasses.replace(
                    m,
                    spec_state_indices_tensor=self.spec_state_indices_tensor[:1],
                )
        except Exception:
            _log("fast update_block_table failed, falling back\n"
                 + traceback.format_exc())
        return orig_update(self, metadata, blk_table, slot_mapping)

    cls.build = build
    cls.update_block_table = update_block_table
    cls.build_for_cudagraph_capture = build_for_cudagraph_capture
    cls._q4_attn_fast_patched = True
    _log("GDNAttentionMetadataBuilder patched")


def _patch_ple(mod):
    _log("PLE module imported: %s (no fast path yet)" % mod.__name__)


_TARGETS["vllm.v1.attention.backends.gdn_attn"] = _patch_gdn
_TARGETS["vllm.v1.attention.backends.short_conv_attn"] = _patch_ple


class _PostImportPatcher:
    def find_spec(self, fullname, path=None, target=None):
        patch = _TARGETS.get(fullname)
        if patch is None:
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
                patch(module)
            except Exception:
                _log("patch failed for %s\n%s" % (fullname, traceback.format_exc()))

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
    if os.environ.get("Q4_ATTN_FAST", "0") != "1":
        return
    # Only workers run the model forward; harmless elsewhere.
    sys.meta_path.insert(0, _PostImportPatcher())
    _INSTALLED = True
    _log("post-import patcher installed")
