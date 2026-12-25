"""Single-request K=2 greedy verification. Full sampling remains the fallback."""
import os

ENABLED = os.environ.get("Q4_TARGET_GREEDY") == "1"


def eligible(runner, batch, grammar):
    if (grammar is not None or runner.batch_sharder is not None
            or batch.num_reqs != 1 or batch.num_draft_tokens != 2
            or batch.logits_indices.numel() != 3 or runner.vocab_size != 248320):
        return False
    rs, sampler = runner.rejection_sampler, runner.sampler
    if (rs is None or sampler is None or rs.num_speculative_steps != 2
            or rs.enable_adaptive_verification or rs.synthetic_conditional_rates is not None
            or rs.use_block_verification or rs.watermark_key is not None
            or runner.speculator is None or runner.speculator.draft_logits is not None
            or sampler.return_sampling_mask or sampler.compute_nans
            or sampler.trace_replay_state is not None):
        return False
    idx = batch.idx_mapping_np
    return (len(idx) == 1 and sampler.sampling_states.any_greedy(idx)
            and not sampler.needs_logits_processing[idx[0]]
            and sampler.get_logprobs_dims(idx) is None)


def prefix_length(target, draft):
    # Accepted prefix plus first correction or bonus. A -1 draft never matches.
    first = (target[0:1] == draft[1:2])
    both = first & (target[1:2] == draft[2:3])
    return 1 + first.int() + both.int()


def verify(runner, hidden, batch, grammar):
    if not ENABLED or not eligible(runner, batch, grammar):
        return None
    model = getattr(runner.model, "language_model", runner.model)
    if not getattr(model, "q4_local_verify", False):
        return None
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
        gather_draft_sampled, get_num_sampled_and_rejected, SamplerOutput,
    )
    prefill = runner.sampler.req_states.prefill_len.gpu
    draft, _ = gather_draft_sampled(
        batch.input_ids, batch.positions, batch.logits_indices,
        batch.expanded_idx_mapping, batch.expanded_local_pos, prefill,
    )
    target = model.logits_processor.get_top_tokens(
        model.lm_head, hidden[batch.logits_indices]).reshape(3)
    count = prefix_length(target, draft)
    count, rejected = get_num_sampled_and_rejected(
        count, batch.seq_lens, batch.cu_num_logits, batch.idx_mapping, prefill)
    result = SamplerOutput(sampled_token_ids=target.view(1, 3),
                           logprobs_tensors=None, num_nans=None,
                           num_sampled=count, num_rejected=rejected)
    return result, count, rejected
