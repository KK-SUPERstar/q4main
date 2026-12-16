# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Connect loaded Qwen4Exp QSA modules to their kernel-owned warmup."""

import os
import sys
from typing import TYPE_CHECKING, cast

import torch

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner as GPUModelRunnerV2
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)

_AMD_QSA_ROWS = (1, 2, 16)


def warmup_qsa_amd_triton_kernels(
    *,
    attention_kv_cache: torch.Tensor,
    attention_block_table: torch.Tensor,
    num_query_heads: int,
    selection_width: int,
    indexer_k_cache: torch.Tensor,
    indexer_block_table: torch.Tensor,
    index_n_heads: int,
    index_head_dim: int,
    token_topk: int,
    compress_ratio: int,
) -> dict:
    """Warm the AMD QSA Triton specializations reachable on the hot path.

    This mirrors the NVIDIA hook's two responsibilities: indexer query-shape
    profiles and sparse-attention split-K/merge profiles. On ROCm/HIP the
    kernels live in ``amd.ops.qsa`` and the R26 adaptive selection kernel in
    ``amd.ops.qsa_topk_amd``. Every launch uses synthetic, in-bounds metadata
    so warmup never depends on runner request state.
    """
    from vllm.models.qwen4_exp.amd.ops.qsa import (
        expand_qsa_block_indices_cuda,
        qsa_mqa_paged,
        warmup_qsa_sparse_paged_attention,
    )

    warmed: dict = {}

    if attention_kv_cache.numel():
        warmed["attention"] = warmup_qsa_sparse_paged_attention(
            attention_kv_cache,
            attention_block_table,
            num_query_heads=num_query_heads,
            selection_width=selection_width,
        )

    if indexer_k_cache.numel() and indexer_block_table.numel():
        device = indexer_k_cache.device
        num_pages = int(indexer_k_cache.shape[0])
        page_size = int(indexer_k_cache.shape[1])
        capacity = int(indexer_block_table.shape[1]) * page_size
        num_requests = int(indexer_block_table.shape[0])
        compress_ratio = max(int(compress_ratio), 1)
        max_seq_len = max(capacity * compress_ratio, 1)
        block_topk = max(int(token_topk) // compress_ratio, 1)

        # The runner's block tables may be uninitialized at warmup time; use
        # valid synthetic page ids with the production tensor shapes/strides.
        page_table = (
            torch.arange(indexer_block_table.numel(), device=device, dtype=torch.int64)
            % max(num_pages, 1)
        ).reshape(indexer_block_table.shape).to(torch.int32)
        seq_lens = torch.full(
            (num_requests,), max_seq_len, device=device, dtype=torch.int32
        )

        warmed_rows = []
        for rows in _AMD_QSA_ROWS:
            q = torch.zeros(
                (rows, index_n_heads, index_head_dim),
                device=device,
                dtype=torch.bfloat16,
            )
            token_to_req = torch.zeros(rows, device=device, dtype=torch.int32)
            query_positions = torch.full(
                (rows,), max_seq_len - 1, device=device, dtype=torch.int32
            )
            logits, visible = qsa_mqa_paged(
                q,
                indexer_k_cache,
                page_table,
                token_to_req,
                query_positions,
                seq_lens,
                compress_ratio,
            )
            blocks = (
                torch.arange(
                    rows * block_topk, device=device, dtype=torch.int64
                )
                % max(capacity, 1)
            ).reshape(rows, block_topk).to(torch.int32)
            expand_qsa_block_indices_cuda(
                blocks,
                query_positions,
                seq_lens,
                token_to_req,
                compress_ratio,
                int(token_topk),
            )
            if rows <= 64 and os.environ.get("Q4_QSA_DECODE_TOPK") == "1":
                from vllm.models.qwen4_exp.amd.ops.qsa_topk_amd import (
                    qsa_select_blocks,
                )

                selected = torch.empty(
                    (rows, block_topk), dtype=torch.int32, device=device
                )
                qsa_select_blocks(logits, visible, selected, block_topk)
            warmed_rows.append(rows)
        warmed["indexer_rows"] = tuple(warmed_rows)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return warmed


def qwen4_exp_qsa_triton_warmup(worker: "Worker") -> None:
    """Warm every reachable QSA specialization: indexer decode-query-length
    profiles plus the sparse attention split-K/merge configs."""
    qsa_module = sys.modules.get("vllm.models.qwen4_exp.nvidia.indexer_qsa")
    attn_module = sys.modules.get("vllm.models.qwen4_exp.nvidia.qsa")
    platform = "nvidia"
    if qsa_module is None or attn_module is None:
        qsa_module = sys.modules.get("vllm.models.qwen4_exp.amd.indexer_qsa")
        attn_module = sys.modules.get("vllm.models.qwen4_exp.amd.qsa")
        platform = "amd"
    if qsa_module is None or attn_module is None:
        return
    indexer = None
    owner = None
    for layer in worker.get_model().modules():
        if indexer is None and isinstance(layer, qsa_module.QSAIndexer):
            indexer = layer
        elif owner is None and isinstance(layer, attn_module.Qwen4ExpQSAAttention):
            owner = layer
    if indexer is None or owner is None:
        return

    runner = worker.model_runner

    def block_table_for(prefix: str) -> torch.Tensor:
        group_id = next(
            i
            for i, group in enumerate(runner.kv_cache_config.kv_cache_groups)
            if prefix in group.layer_names
        )
        if worker.use_v2_model_runner:
            runner_v2 = cast("GPUModelRunnerV2", runner)
            return runner_v2.block_tables.input_block_tables[group_id]
        return runner.input_batch.block_table[group_id].get_device_tensor(
            runner.max_num_reqs
        )

    k_cache = indexer.compressed_key_cache.kv_cache
    assert k_cache.numel()
    indexer_block_table = block_table_for(indexer.compressed_key_cache.prefix)
    kv_cache = owner.kv_cache
    assert kv_cache.numel()
    attention_block_table = block_table_for(owner.layer_name)

    if platform == "amd":
        profiles = warmup_qsa_amd_triton_kernels(
            attention_kv_cache=kv_cache,
            attention_block_table=attention_block_table,
            num_query_heads=owner.num_heads,
            selection_width=indexer.output_width,
            indexer_k_cache=k_cache,
            indexer_block_table=indexer_block_table,
            index_n_heads=indexer.index_n_heads,
            index_head_dim=indexer.index_head_dim,
            token_topk=indexer.token_topk,
            compress_ratio=indexer.compress_ratio,
        )
        logger.info("Warmed up Qwen4Exp AMD QSA Triton kernels: %s.", profiles)
        return

    if worker.use_v2_model_runner:
        max_decode_query_len = cast("GPUModelRunnerV2", runner).decode_query_len
    else:
        max_decode_query_len = runner.uniform_decode_query_len

    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import (
        warmup_qsa_mqa_paged_decode,
    )

    profiles = warmup_qsa_mqa_paged_decode(
        k_cache,
        indexer_block_table,
        num_heads=indexer.index_n_heads,
        head_dim=indexer.index_head_dim,
        max_decode_query_len=max_decode_query_len,
        max_num_reqs=runner.max_num_reqs,
        max_num_batched_tokens=runner.max_num_tokens,
    )
    logger.info("Warmed up Qwen4Exp QSA decode kernels: %s.", profiles)

    from vllm.models.qwen4_exp.nvidia.ops.qsa import (
        warmup_qsa_sparse_paged_attention,
    )

    attention_profiles = warmup_qsa_sparse_paged_attention(
        kv_cache,
        attention_block_table,
        num_query_heads=owner.num_heads,
        selection_width=indexer.output_width,
    )
    logger.info(
        "Warmed up Qwen4Exp QSA sparse attention kernels: %s.",
        attention_profiles,
    )