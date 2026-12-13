# Concurrent decode GDN investigation, 2026-12-13

Source runtime: 6ee01fb. Diagnostic model used TP2 BF16, eager execution, prefix caching disabled, maximum four requests, identical prompt "1+1=", greedy seed 123, eight generated tokens per request. Production was restored to FULL_DECODE_ONLY graphs with Q4_GEMV_SPLITK=1 and health 200.

## Findings in the requested order

1. GDN sigmoid norm: six runtime snapshots contain 1,620 same-input comparisons using actual layer weights and activations. Single-token fused output, native single-token output, and the first row of native batch output matched exactly in every comparison. This checks the output transform itself. Norm input already differs between serial and mixed batches.
2. GDN state: the first request kept its slot through all observed decode steps. Recorded mixed-batch indices were distinct and positive on both ranks. No index collision was observed. An isolated recurrent test with identical inputs and identical FP32 starting state exposed different FP32 state updates between packed and generic recurrent kernels. Three seeds yielded 91,008 / 67,363 / 44,310 differing elements in a 262,144-element target state, max absolute difference 7.450580596923828e-9. Unrelated slots stayed unchanged. In each seed, at least one later BF16 output differed over 64 additional identical input steps. This demonstrates a numerical state-drift mechanism.
3. Linear: actual rows were 1,2,3,4,5,10 in this reproduction. Every captured split-K linear input was contiguous. No captured invocation exceeded 16 rows. The GEMV/GEMM threshold therefore did not trigger in this reproduction.
4. QSA TopK: deployed width=2112, k=512 passed same-row comparisons for rows 1,2,3,4,16,64. Tested random/tied/all-zero scores and visible lengths 0,1,128,512,1024,2112. The independent two-stage worktree candidate has KMAX=16 and its top-8/16 benchmark does not establish a top-512 runtime speedup. Attention/MoE cannot be declared globally batch-invariant from these checks. In the captured matching-prefix case, the first finite discrepancy is in GDN before downstream attention/MoE results differ.

## First actual layer discrepancy

Snapshots were aligned by embedding-call boundaries and the first-row embedding was checked for equality. The initial prefill call (four tokens for the first request) matched. In the first following call, serial executes one decode token while the concurrent run executes that decode plus a four-token prefill.

- TP1: zero-based layer 4, linear_attn.core_pre_norm, one of 2,048 BF16 elements differs by 2.3283064365386963e-10.
- TP0: zero-based layer 9, linear_attn.core_pre_norm, one element differs by 2.384185791015625e-7.
- The four-request eager run reproduced the third generated token flipping from 17 to 16 for the first request. Other identical requests in that batch retained the serial sequence. The comparison stops once the input token history diverges.

The non-spec pure decode path dispatches _forward_core_decode_non_spec and fused_recurrent_gated_delta_rule_packed_decode. A mixed prefill/decode batch uses causal_conv1d_fn and fused_sigmoid_gating_delta_rule_update for its decode portion. Packed recurrent Q/K normalization divides by sqrt, whereas the generic recurrent path multiplies by rsqrt; their warp counts are one and four. These implementations already update FP32 state differently from the same starting state. The convolution-only comparison matched outputs and the target conv-state in three synthetic seeds and left unrelated slots unchanged.

This identifies a concrete path-dependent GDN state update discrepancy. A complete causal closure still requires a common decode numerical path followed by full concurrent token/logit regression. Full initial real-model state contents were not dumped in this run.

## Evidence

Directory: /root/private_data/q4tmp/opt_20261213_1335/concurrency_layers/

- serial/duplicate2/duplicate4_rank0/1.pt: per-module GPU snapshots transferred to CPU.
- *_norm_rank*.json: same-input norm comparisons.
- *_state_rank*.pt and *_linear_rank*.json: slot metadata and actual rows/strides.
- aligned_layer_diff.json and first_divergence_summary.json: corrected forward-call alignment.
- recurrent_path_results.json and conv_path_results.json: isolated numerical/state comparisons.
- check_batch_ops_results.jsonl: deployed norm/TopK batch checks.

The first diagnostic attempt hit RPC callable serialization restrictions and was rerun through named worker-extension methods. The root model's pre-hook was bypassed by its wrapper, leaving its initial step counter at -1. Those initial diff_*.json files are invalid for step alignment. The corrected analysis reconstructs calls from embedding snapshots, matches equal token inputs, and treats paired NaN padding entries as equal. It is the basis of the findings above.
