# Host AR post-step failure guard (2026-12-26)

## Purpose

Full-model `FULL_DECODE_ONLY` graph replay bypasses Python layer forward, so a
Host AR communicator timeout/poison cannot be discovered at the Python
all-reduce call site.  This guard polls the Host AR shared error page from a
daemon thread (default every 5 ms) without CUDA stream queries or synchronizes.
When the error page becomes non-zero it calls `HostArComm.check_errors()`, which
records the concrete error and poisons the communicator.  `before_step()` and
`after_step()` in the patched step ledger raise the saved error before the next
execute/sample result is accepted.  A single rank never silently switches back
to RCCL: all ranks observe the poisoned shared state and fail closed.

## Switches

- `Q4_MONO_COMM_GUARD=1` enables the guard (default off).
- `Q4_MONO_COMM_GUARD_POLL_MS=5` sets the watcher poll interval.
- `Q4_MONO_TP_COMM=hostar` selects the Host AR communicator.
- `Q4_STEP_LEDGER=1` installs the patched ledger hooks even when
  `Q4_LEDGER_RECORD=0` (the normal candidate path).

## Files

- `runtime/mono_runtime/hostar_guard.py`: non-blocking watcher, explicit comm
  registration and module discovery.
- `runtime/mono_runtime/q4_mono_layer.py`: registers each created/reused
  `HostArComm` with the guard.
- `runtime/mono_runtime/integrations/frozen/hostar_guard/q4_step_ledger.py`:
  full-model runner hook overlay; baseline SHA256
  `556658bdddee48298afae9761cfe1af16e206505de2b1135917fb58e41fbc607`, overlay
  SHA256 `38b1b64b5a2f64c9b7af0f40be3b69c0cca0bcad505bca134b9c8acbcae78ec0`.
- `runtime/mono_runtime/test_hostar_guard.py`: unit tests for watcher, hook
  blocking, registration, and disabled path.
- `runtime/mono_runtime/test_hostar_guard_tp2.py`: real two-rank HostArComm
  timeout test; only rank 0 replays while rank 1 waits, both ranks observe the
  timeout, poison, and block later collectives, with backend still `hostar`.

## Live evidence (2026-12-26)

- Candidate run `single100.uEvWN5NI` on port 8118 with
  `Q4_MONO_LAYER_ENTRY=1 Q4_MONO_SEGMENTS=moe Q4_MONO_TP_COMM=hostar
  Q4_MONO_COMM_GUARD=1 Q4_STEP_LEDGER=1 Q4_LEDGER_RECORD=0`.
- Both workers logged `hostar_guard_hook`, `hostar_guard_armed`,
  `hostar_guard_polling`; zero `hostar_guard_error`.
- Gate sweep: 3 prompts x 14 lengths (1..256) all prefix exact, repeat exact.
- Cross-request: A1/A2/A3/A4-after-abort/A5 token ids/text/logprobs identical
  (`logprob_max_abs_diff=0.0`), abort HTTP 200.
- 256-token benchmark: `128.271 TPS / 7.796 ms` (first), `127.426 TPS /
  7.848 ms` (repeat), `reference_exact=true`, `repeat_exact=true`,
  `performance_pass=true`; MTP rollback exercised (457 drafts / 914 draft
  tokens / 570 accepted / 344 rejected) with final repeat exact.
- Standalone two-rank timeout test: both ranks `pass=true`, guard detected in
  ~12.4 ms, `check_raised=true`, `poisoned=true`, post-failure collective
  blocked, backend remained `hostar`.

## Rollback

Unset `Q4_MONO_COMM_GUARD=0` or revert the commit containing these files; the
runtime falls back to the previous Host AR communicator without the guard.
Production baseline is unchanged and does not enable `Q4_MONO_LAYER_ENTRY`.
