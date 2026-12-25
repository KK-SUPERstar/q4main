# Single-request TP2 experiments on gfx936

The isolated worktree uses the Dec 17 notebook configuration with BF16, K=2,
one sequence, 8192 context and full decode graphs. Its default port is 8117 on
loopback. Run only in a notebook with two available cards. The login node
supports staging and offline tests. No script stops another service.

## Provenance and isolation

The two previously untracked installed modules were pinned in cff81a2. The
launcher derives from serve_tp2_notebook.sh (SHA256 178b957376b70cd2b35804709cf99d672a66bb669b39ee095775faba1adf7f6d).
The deployed vLLM runner, MTP and QSA files must match the pinned hashes.
The Dec 17 R36 deployment hashes for MTP, model, QSA, low-latency GEMV and the
speculator are accepted alongside the original pins in a144809. R36's Draft 0
row trim omitted its first `sample_draft()` write; staging repairs that region
for the R36 speculator. R36's QSA length bound is gated behind
`Q4_QSA_BOUND_TILES` (default 0) and uses a masked, ceiling-computed tile upper
bound so empty splits stay neutral. Each launch builds a fresh import directory and records the new file hashes.
The other vLLM files and installed shared libraries are linked in place.
Keep that environment fixed during comparisons. No weights are copied.
Use a fresh process for each variant so graphs are captured with its flags.

## CPU checks

From the root of the Linux worktree run

```bash
python3 -B tools/q4acc/test_single100.py -v
python3 -B tools/q4acc/test_followup.py -v
Q4HOME="$HOME" bash tools/q4acc/serve_single100.sh --stage-only
python3 -B tools/preflight.py submit tools/q4acc/offline_qsa.sbatch
sbatch --parsable -o "$HOME/q4-single100-runs/qsa-%j.log" tools/q4acc/offline_qsa.sbatch "$(git rev-parse HEAD)"
```

The job uses 2 CPUs, no cards, the cluster glibc 2.34 loader copied into
its job directory and patchelf 0.17.2.1 from the manylinux1 x86_64 wheel.
The utility at ~/q4-single100-runs/patchelf has SHA256
a1e30680ce44070514f158510a2a147049d880e65763b1ae5f9678ce88922665.
Only the temporary copy has its embedded RPATH removed. HSACO generation
checks compilation for a representative signature. Runtime specialization
can differ, especially pointer alignment, page size and constant strides.

## Hardware verification pending

Start with all flags off. Then test each option individually. The two
gather paths must agree on all ranks. No change to the K=2 rejection rule,
attention order, cache commit or dtype is intended.

| Variable | Default | Candidate |
|---|---|---|
| Q4_QSA_SKIP_EMPTY_TILES | 0 | 1 skips tiles containing only negative indices on rows 1–3 |
| Q4_QSA_DECODE_WARPS | 4 | 8 on the TP2 decode shape only |
| Q4_QSA_BOUND_TILES | 0 | 1 applies the R36 per-row seq_lens tile upper bound on rows 1–3 |
| Q4_MTP_GATHER_RESIDUAL | 0 | 1 adds the two local BF16 projections before gathering |
| Q4_MTP_LOCAL_ARGMAX | 0 | 1 enables the existing greedy draft optimization |
| Q4_TARGET_GREEDY | 0 | 1 runs single-request K=2 greedy prefix verification without full sampling |
| Q4_DRAFT_TAIL | 0 | 1 computes Draft 0 HC/MoE/FinalMixer on only the selected row |
| Q4_HC_NT | 0 | 1 calls the fused gfx936 HC up projection (needs Q4_HIP_BUILD) |
| Q4_GDN_SPEC3 | 0 | 1 calls the indexed three-step GDN kernel (needs Q4_HIP_BUILD) |
| Q4_TOKEN_AUDIT | 0 | 1 validates sampler output and its asynchronous copy |
| Q4_GEMV_PREFILL_LIMIT | 0 | caps rows for the opt-in split-K prefill path (0 = uncapped) |
| Q4_STEP_LEDGER | 0 | 1 records diagnostic intervals in the run directory |

Example isolated candidate, after individual checks

```bash
Q4_QSA_SKIP_EMPTY_TILES=1 Q4_QSA_DECODE_WARPS=8 Q4_MTP_GATHER_RESIDUAL=1 \
    bash tools/q4acc/serve_single100.sh
```

In a second shell after warmup run the benchmark against the same port.
For the reference run omit --reference and --strict, and use a separate
output file. Preserve a clean baseline per prompt set and length.

```bash
Q4_PORT=8117 python3 tools/q4acc/bench_tpot_dist.py --tag candidate --n 256 \
    --reference "$HOME/q4-single100-runs/ref256.json" --strict \
    --out "$HOME/q4-single100-runs/candidate256.json"
```

Strict checks use final token IDs, the user-visible request from before
open through DONE, and all rolling 128-token windows after the first SSE
event. Check 256, 512, 1024 and 2048 outputs plus prompts spanning QSA
boundaries. A JSON list via --prompts can provide additional cases. Reject
out-of-range IDs and incomplete streams. A mismatched greedy sequence
requires diagnosis before promotion. Inspect the event gaps separately.

Measure timing with diagnostics disabled. When diagnosing, compare outputs
again before interpreting any ledger. The target interval is inside execute,
head inside verify and both drafts inside propose. Missing intervals are
unknown. GPU event durations can be misleading on this backend. Cross-check
against device traces and wall time. Never sum ranks or infer acceleration
from register counts alone.

## Final acceptance candidate

The preceding all-options run shifted three frozen outputs and had a 53.612
tok/s warm decode median. The final candidate runs the 8192-context model
on port 8117 with K=2, QSA bounds, MTP residual gather, draft tail trim,
local argmax and HC Down. It leaves GDN Spec3, the new HC Up and ABI-2 MoE
disabled for this launch. The source retains separate flags for those paths.

The candidate runner prewarms the benchmark prompts and four longer
prefill bins. It measures four serial 256-token requests once and records
a strict comparison with the saved token IDs. The optional warmup ledger
runs before timing. Timing covers the request from client open to DONE.
The prior Triton cache can be selected via Q4_TRITON_CACHE_DIR.

Q4_QSA_SHORT_DIRECT is available when the server's fixed context limit
does not exceed the QSA indexer budget. It preserves the visible set and
uses chronological order, which requires separate numerical validation.
Q4_MTP_BATCH_SCHEDULE accepts engine batch-size intervals such as
[[1,1,2]]. Per-request confidence-based adaptive verification is a
separate upstream feature with draft-logit requirements.

## Acceptance-driven MTP depth (decision half)

`mtp_depth_policy.py` turns per-step accepted draft lengths into a stable K
with windowed means, hysteresis and cooldown; CPU tests cover downshift,
upshift, bounds and the static schedule format. vLLM 0.32 fixes the draft
count from `speculative-config` and replays captured graph sizes, so the
policy is **not** mutated live per request yet. The live hook belongs in the
speculator propose loop (`GPUModelRunner.speculator.propose`, draft-step
count) plus matching capture sizes; until that engine path is patched and
greedy token equality is replayed, use `choose_offline_k` between runs or the
validated `Q4_MTP_BATCH_SCHEDULE`. Do not claim an online speedup from the
policy alone.

## Draft row selection and GDN state contract

Two draft-row mechanisms exist in the tree: deployed R36 `amd/mtp.py` uses
`_q4_row_select`, while the isolated candidate overlay uses `q4_tail_indices`
with the compact-tail speculator patch. Staging copies the overlay, so the
isolated service uses `q4_tail_indices`; do not mix the two calling
conventions. `test_wiring_contract.py` pins the speculator/GDN/QSA anchors.

The three-step GDN kernel is restricted to one pure speculative decode batch
(`num_prefills==0`, `num_decodes==0`, `num_spec_decodes==1`, M=3) and receives
`num_accepted_tokens` for deferred history handling. The unresolved mixed
prefill/decode recurrent-state drift is in the native path; changing state
commit order without a same-device state-diff test is intentionally not done.

## HC Down/Up accumulation-order divergence (2026-12-18, real-weight A/B)

Same-device comparison against the production hipBLAS reference (`F.linear`,
the same GEMM the frozen-07 `MergedColumnParallelLinear` / `ReplicatedLinear`
path uses) with real checkpoint weights, 60 trials per layer over layers
0/1/2/5 and M=1/2/3:

- HC Down split-K fused CG (`q4_hc_down`'s GEMM): 1.8e-4 elements differ by
  1-3 ulp (down+inject cols=256/272 both diverge).
- HC Up `q4_hc_up_nt` (single100): 6e-5 elements differ.
- HC Up `q4_hc_up_gate_mix` (R08 libq4hc_gemv): 6e-5 elements differ.

The earlier `test_hc_down.py` only proved the SiLU epilogue matches a hand
`silu(raw/4)` formula; it never compared the *GEMM accumulation* to hipBLAS,
which is the actual divergence. One flipped element at a bf16 rounding
boundary changes the greedy argmax, matching r39/9dc9895 early divergence at
tokens 4/10. GDN spec3 is a different recurrence than 07's Triton GDN and is
similarly reverted. Reproduce with `test_hc_accumulation.py`.


### Runner V2 execute host attribution

Use `analyze_exec_host.py <run-ledger-dir>` on the step JSONL recorded during
diagnostic warmup. It reports per-rank host wall time for preparation,
target graph calls and uncovered parts of execute. Preparation includes
request state, graph dispatch, input staging, slots and attention metadata.
Nested calls are counted once in coverage. GPU event timings are recorded
separately and cannot be subtracted from CPU wall time to identify Python
cost. Old traces without host intervals report attribution unavailable.
