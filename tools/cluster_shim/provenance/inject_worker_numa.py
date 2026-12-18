#!/usr/bin/env python3
"""[PROVENANCE one-shot, runK 2026-12-18] Inject q4_runtime_numa hook into
WorkerProc.__init__ via production_overlay and record the ORIGINAL site-file
sha256 in stage_single100.py PINS.

Cluster paths are hard-coded on purpose (run tree /root/q4runs/src-attn).
This is a record of what was executed, not a general installer; a reusable
installer must parameterize paths and verify vLLM version/anchor first.
"""
import hashlib
import os

SP = "/root/private_data/qwen4_vllm/venv310/lib/python3.10/site-packages"
SRC = os.path.join(SP, "vllm/v1/executor/multiproc_executor.py")
OVL_DIR = "/root/q4runs/src-attn/production_overlay/vllm/v1/executor"
OVL = os.path.join(OVL_DIR, "multiproc_executor.py")
STAGE = "/root/q4runs/src-attn/tools/q4acc/stage_single100.py"
REL = "vllm/v1/executor/multiproc_executor.py"

orig = open(SRC).read()
orig_sha = hashlib.sha256(open(SRC, "rb").read()).hexdigest()

anchor = "        self.rank = rank\n        wrapper = WorkerWrapperBase(rpc_rank=local_rank, global_rank=rank)\n"
assert orig.count(anchor) == 1, f"anchor count={orig.count(anchor)}"

inject = (
    "        self.rank = rank\n"
    "        try:\n"
    "            from q4_runtime_numa import apply_worker_runtime_policy\n"
    "            apply_worker_runtime_policy(\n"
    "                local_rank,\n"
    "                vllm_config.parallel_config.tensor_parallel_size,\n"
    "            )\n"
    "        except Exception:\n"
    "            pass\n"
    "        wrapper = WorkerWrapperBase(rpc_rank=local_rank, global_rank=rank)\n"
)
new = orig.replace(anchor, inject)

os.makedirs(OVL_DIR, exist_ok=True)
open(OVL, "w").write(new)
compile(new, OVL, "exec")
print("overlay written:", OVL, "orig_sha:", orig_sha)

# PINS: insert after the RUNNER line, before the closing brace.
stage = open(STAGE).read()
pin_line = f'    "{REL}": "{orig_sha}",\n'
marker = '    RUNNER: "1902f2a357da20ccbafa5b71f3b73b030b73dbc0c3f74a7f67a5b9dc5da2b656",\n}'
assert marker in stage, "PINS marker not found"
assert pin_line not in stage, "already pinned"
stage = stage.replace(marker, '    RUNNER: "1902f2a357da20ccbafa5b71f3b73b030b73dbc0c3f74a7f67a5b9dc5da2b656",\n' + pin_line + '}')
open(STAGE, "w").write(stage)
compile(stage, STAGE, "exec")
print("stage PINS updated:", REL)

import difflib
diff = list(difflib.unified_diff(orig.splitlines(), new.splitlines(), lineterm=""))
print("diff lines:", len(diff))
for l in diff:
    if l.startswith("+") or l.startswith("-"):
        print(l)
