"""Apply reviewed changes only to pinned modules in an isolated import tree."""
AMD = "vllm/models/qwen4_exp/amd/"
GPU = "vllm/v1/worker/gpu/"
RUNNER = GPU + "model_runner.py"
BLOCK_TABLE = GPU + "block_table.py"
SPEC = GPU + "spec_decode/target_dependent_ar/speculator.py"
GDN = "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"
ASYNC = GPU + "async_utils.py"
INDEXER = AMD + "indexer_qsa.py"
REJECT = GPU + "spec_decode/rejection_sampler_utils.py"


def once(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f"expected unique source anchor {old[:60]!r}")
    return s.replace(old, new)


def adapt(path, s):
    if path == BLOCK_TABLE:
        s = once(s, "        self.num_blocks = UvaBackedTensor(", """        self._q4_block_counts_dirty = False
        self.num_blocks = UvaBackedTensor(""")
        s = once(s, "            self.num_blocks.np[i, req_index] = end", """            if self.num_blocks.np[i, req_index] != end:
                self._q4_block_counts_dirty = True
            self.num_blocks.np[i, req_index] = end""")
        return once(s, "        self.num_blocks.copy_to_uva()", """        # Always apply staged IDs. Replacing IDs can leave the count unchanged.
        if self._q4_block_counts_dirty:
            self.num_blocks.copy_to_uva()
            self._q4_block_counts_dirty = False""")
    if path == RUNNER:
        return once(s, """        if self.sampler is not None:
            self.sampler.apply_staged_writes()""", """        # The built-in sampler's CPU parameters are staged by add_request.
        # On explicit-copy platforms, flushing them on cached decode batches
        # just re-copies unchanged values from pageable memory.
        if self.sampler is not None and (
            not _Q4_SAMPLER_UPLOAD_ON_ADMISSION
            or scheduler_output.scheduled_new_reqs
            or type(self.sampler) is not Sampler
            or len(self.sampler.logits_processors) != 3
            or self.sampler.trace_replay_state is not None
        ):
            self.sampler.apply_staged_writes()""")
    if path == SPEC:
        # The pinned R36 prefill omitted the first draft write and sampled
        # through mutable model attributes. Normalize that one region only.
        if "        # R36:" in s:
            start = s.index("        # R36:", s.index("    def _prefill("))
            end = s.index("        self.input_buffers.positions[:num_reqs] = positions", start)
            s = s[:start] + """        last_hidden_states, hidden_states = self._run_model(
            num_tokens,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp=num_tokens_across_dp,
            cudagraph_runtime_mode=cudagraph_runtime_mode,
            mm_inputs=mm_inputs,
        )
        if self.pcp_manager is not None:
            last_hidden_states, hidden_states = self.pcp_manager.restore_draft_prefill(
                last_hidden_states, hidden_states
            )

        sample_hidden_states = last_hidden_states[last_token_indices]
        self.draft_tokens[:num_reqs, 0] = self.sample_draft(
            sample_hidden_states,
            sample_src_positions,
            idx_mapping,
            self.temperature,
            self.seeds,
            self.current_draft_step,
            self.draft_logits,
        )
        if last_hidden_states is hidden_states:
            self.hidden_states[:num_reqs] = sample_hidden_states
        else:
            self.hidden_states[:num_reqs] = hidden_states[last_token_indices]
""" + s[end:]
        s = once(s, """    ) -> tuple[torch.Tensor, torch.Tensor]:
        input_buffers: InputBatch | InputBuffers""", """        q4_tail_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input_buffers: InputBatch | InputBuffers""")
        s = once(s, "            if cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:", """            if q4_tail_indices is not None:
                model_inputs["q4_tail_indices"] = q4_tail_indices
            if cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:""")
        s = once(s, "        last_token_indices = self.last_token_indices[:num_reqs]", """        last_token_indices = self.last_token_indices[:num_reqs]
        compact = (num_reqs == 1 and num_tokens == 3
                   and self.num_speculative_steps == 2 and self.pcp_manager is None
                   and not self.supports_mm_inputs and mm_inputs is None
                   and cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
                   and getattr(self.model, "q4_compact_tail", False))""")
        s = once(s, """            mm_inputs=mm_inputs,
        )
        if self.pcp_manager is not None:""", """            mm_inputs=mm_inputs,
            q4_tail_indices=last_token_indices if compact else None,
        )
        if self.pcp_manager is not None:""")
        s = once(s, "        sample_hidden_states = last_hidden_states[last_token_indices]",
                 """        if compact:
            assert last_hidden_states.shape[0] == hidden_states.shape[0] == 1
        sample_hidden_states = last_hidden_states if compact else last_hidden_states[last_token_indices]""")
        return once(s, " = hidden_states[last_token_indices]",
                    " = hidden_states if compact else hidden_states[last_token_indices]")
    if path == GDN:
        s = once(
            s,
            "import torch\n",
            "import torch\n"
            "from single100_ops import GDN as _q4_spec3, spec3 as _q4_scan\n"
            "from q4_gdn_strided import (\n"
            "    prepare_spec_views as _q4_gdn_strided_prepare,\n"
            "    fused_sigmoid_gating_delta_rule_update_strided"
            " as _q4_gdn_strided_update,\n"
            ")\n",
        )
        s = once(s, "        # 1.1: Process the multi-query part", """        # Only one unpadded K=2 verification. Keep native mixed-batch handling.
        if (_q4_spec3 and spec_sequence_masks is not None
                and attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0
                and attn_metadata.num_spec_decodes == 1 and num_actual_tokens == 3
                and _q4_scan(mixed_qkv_spec, conv_weights, a_spec, b_spec,
                             self.A_log, self.dt_bias, conv_state, ssm_state,
                             core_attn_out, spec_state_indices_tensor,
                             num_accepted_tokens, spec_query_start_loc,
                             self.conv1d.bias, self.activation)):
            return

        # 1.1: Process the multi-query part""")
        s = once(
            s,
            "        query_spec, key_spec, value_spec = "
            "self.rearrange_mixed_qkv(mixed_qkv_spec)\n",
            """        q4_strided_qkv = _q4_gdn_strided_prepare(
            layer=self,
            mixed_qkv=mixed_qkv_spec,
            a=a_spec,
            b=b_spec,
            initial_state=ssm_state,
            attn_metadata=attn_metadata,
            cu_seqlens=spec_query_start_loc[
                : attn_metadata.num_spec_decodes + 1
            ],
            state_indices=spec_state_indices_tensor,
            num_accepted_tokens=num_accepted_tokens,
        ) if spec_sequence_masks is not None else None
        if q4_strided_qkv is not None:
            query_spec, key_spec, value_spec = q4_strided_qkv
        else:
            query_spec, key_spec, value_spec = self.rearrange_mixed_qkv(
                mixed_qkv_spec
            )
""",
        )
        old_spec_call = """        if spec_sequence_masks is not None:
            core_attn_out_spec, last_recurrent_state = (
                fused_sigmoid_gating_delta_rule_update(
                    A_log=self.A_log,
                    a=a_spec,
                    b=b_spec,
                    dt_bias=self.dt_bias,
                    q=query_spec,
                    k=key_spec,
                    v=value_spec,
                    initial_state=ssm_state,
                    inplace_final_state=True,
                    cu_seqlens=spec_query_start_loc[  # type: ignore[index]
                        : attn_metadata.num_spec_decodes
                        + 1  # type: ignore[attr-defined]
                    ],
                    ssm_state_indices=spec_state_indices_tensor,
                    num_accepted_tokens=num_accepted_tokens,
                    use_qk_l2norm_in_kernel=True,
                )
            )
"""
        new_spec_call = """        if spec_sequence_masks is not None:
            if q4_strided_qkv is not None:
                core_attn_out_spec, last_recurrent_state = _q4_gdn_strided_update(
                    A_log=self.A_log,
                    a=a_spec,
                    b=b_spec,
                    dt_bias=self.dt_bias,
                    q=query_spec,
                    k=key_spec,
                    v=value_spec,
                    initial_state=ssm_state,
                    inplace_final_state=True,
                    cu_seqlens=spec_query_start_loc[  # type: ignore[index]
                        : attn_metadata.num_spec_decodes
                        + 1  # type: ignore[attr-defined]
                    ],
                    ssm_state_indices=spec_state_indices_tensor,
                    num_accepted_tokens=num_accepted_tokens,
                    use_qk_l2norm_in_kernel=True,
                )
            else:
                core_attn_out_spec, last_recurrent_state = (
                    fused_sigmoid_gating_delta_rule_update(
                        A_log=self.A_log,
                        a=a_spec,
                        b=b_spec,
                        dt_bias=self.dt_bias,
                        q=query_spec,
                        k=key_spec,
                        v=value_spec,
                        initial_state=ssm_state,
                        inplace_final_state=True,
                        cu_seqlens=spec_query_start_loc[  # type: ignore[index]
                            : attn_metadata.num_spec_decodes
                            + 1  # type: ignore[attr-defined]
                        ],
                        ssm_state_indices=spec_state_indices_tensor,
                        num_accepted_tokens=num_accepted_tokens,
                        use_qk_l2norm_in_kernel=True,
                    )
                )
"""
        return once(s, old_spec_call, new_spec_call)
    if path == REJECT:
        s = once(s, "    max_block_idx = tl.argmax(local_max, axis=0)", """    # Constrain the returned index before the following unmasked load.
    max_block_idx = tl.minimum(tl.maximum(tl.argmax(local_max, axis=0), 0),
                               vocab_num_blocks - 1)""")
        s = once(s, "    resampled_max_block_idx = tl.argmax(resampled_local_max, axis=0)",
                 """    resampled_max_block_idx = tl.minimum(
        tl.maximum(tl.argmax(resampled_local_max, axis=0), 0), resample_num_blocks - 1
    )""")
        return once(s, "        token_id = block_idx * BLOCK_SIZE + idx",
                    """        token_id = tl.minimum(vocab_size - 1, block_idx * BLOCK_SIZE + idx)""")
    if path == INDEXER:
        s = once(s, "import torch\n", "import os\nimport torch\n")
        s = once(s, "        self.rotary_emb = rotary_emb", """        # The request limit is invariant across graph replays. Only bypass
        # ranking when every valid compressed key fits the indexer budget.
        _q4_short_budget = int(
            os.getenv("Q4_QSA_SHORT_MAXLEN")
            or vllm_config.model_config.max_model_len
        )
        try:
            from single100_schedule import short_direct_allowed as _q4_short_ok
        except Exception:
            _q4_short_ok = None
        _q4_short_width = self.token_topk + getattr(self, "compress_ratio", 1) - 1
        self.q4_short_direct = (
            _q4_short_ok(
                enabled=os.getenv("Q4_QSA_SHORT_DIRECT") == "1",
                max_total_tokens=_q4_short_budget,
                output_width=_q4_short_width,
            ) if _q4_short_ok is not None else (
                os.getenv("Q4_QSA_SHORT_DIRECT") == "1"
                and _q4_short_budget <= _q4_short_width
            )
        )
        self.rotary_emb = rotary_emb""")
        return once(s, "        from .ops.qsa import qsa_select_paged_tokens", """        from .ops.qsa import qsa_select_paged_tokens, qsa_short_indices

        if self.q4_short_direct:
            return qsa_short_indices(metadata.logical_positions, metadata.seq_lens,
                                     metadata.token_to_req, self.output_width, out)""")
    if path == ASYNC:
        s = once(s, "class AsyncOutput(AsyncModelRunnerOutput):",
                 "from single100_output import validate_result, snapshot_result\n\nclass AsyncOutput(AsyncModelRunnerOutput):")
        s = once(s, '        use_slot = os.environ.get("Q4_RUNTIME_ASYNC_SLOT", "1") != "0"', '''        self._q4_snapshot = snapshot_result(sampler_output.sampled_token_ids, num_sampled_tokens)
        use_slot = os.environ.get("Q4_RUNTIME_ASYNC_SLOT", "1") != "0"''')
        return once(s, """            for token_ids, num_tokens in zip(sampled_token_ids, num_sampled_tokens):
                del token_ids[num_tokens:]""", """            validate_result(sampled_token_ids, num_sampled_tokens, self._q4_snapshot)
            for token_ids, num_tokens in zip(sampled_token_ids, num_sampled_tokens):
                del token_ids[num_tokens:]""")
    raise ValueError(path)
