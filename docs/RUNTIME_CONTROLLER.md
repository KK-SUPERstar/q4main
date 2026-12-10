# RUNTIME_CONTROLLER

Status: 2026-12-10. Lives in `runtime/q4runtime/`, outside vLLM source by
design. Entry point: `tools/q4ctl.py`.

## Why it exists

The old launch flow was `launch -> wait -> hang -> pkill -> relaunch`, with
these observed failures:

| problem | observed | fixed by |
|---|---|---|
| process lifecycle | APIServer exits, EngineCore stays | proc.find_orphans + PGID teardown |
| cleanup | `pkill -f` killed the calling shell | SelfKillRefused, PGID-only teardown |
| startup state | could not tell which init stage it was in | 10-phase machine |
| timeout | one launch waited close to 2h | per-phase deadlines |
| env integrity | research started while files were copying | byte-floor model gate |
| arch identity | gfx928 treated as gfx936 | hwcheck reads the device |
| diagnosis | thread wait read as deadlock | evidence manifest per failure |

## Implemented and tested (33 passing tests)

| # | requirement | where | test |
|---|---|---|---|
| 1 | explicit phase machine | state.py | 8 tests |
| 2 | pre-start env + hw gate | envcheck.py, hwcheck.py | 12 tests |
| 3 | APIServer/EngineCore/Worker lifecycle | proc.py, controller.py | 5 tests |
| 4 | process tree / ownership | proc.py (PGID) | 8 tests |
| 5 | per-phase timeout | state.py, controller.py | incl. timeout test |
| 6 | orphan detection, precise cleanup | proc.py | fork-based test |
| 9 | automatic failure evidence | evidence.py | manifest assertions |
| 10 | duplicate start prevention | envcheck port gate | port-busy test |
| 11 | automated CPU testing | tests/ | 33 passed |

## Not implemented yet

| # | requirement | reason |
|---|---|---|
| 7 | IPC diagnosis | needs a live EngineCore; blocked on GPU |
| 8 | GPU health / VRAM monitor | needs a live device |
| 12 | SLURM job integration | needs a real `sbatch` round trip |

Nothing above is marked as done. They are open.

## Verified against real hardware state (CPU node, no GPU)

`q4ctl doctor` output on 2026-12-10:

```
ENV GATE: PASS
[PASS] python.interpreter  ~/.q4py/cpython-3.10.22.../python3.10
[PASS] python.site_packages 338 entries
[PASS] model.weights 60 files, 105.87 GiB
[PASS] model.chat_template chat_template_official.jinja
[PASS] ops.libs 3 libs present
[PASS] net.port 8001 free
HW: no GPU visible on this node (CPU-only)
```

## Usage

```bash
source /public/home/ac9nhstknb/q4main/tools/activate_q4env.sh
$Q4PY /public/home/ac9nhstknb/q4main/tools/q4ctl.py doctor   # full report
$Q4PY /public/home/ac9nhstknb/q4main/tools/q4ctl.py check    # CI gate, non-zero on block
```

## Known defect found during audit

`qwen4_vllm/launch_tp2_now.sh` hardcodes `cd /root/private_data/qwen4_vllm`
and `source /opt/dtk/env.sh` - both are container paths that do not exist on
the cluster. The file is left untouched (historical asset, read-only rule);
the controller supersedes it rather than patching it.
