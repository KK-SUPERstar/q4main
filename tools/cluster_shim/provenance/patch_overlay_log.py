#!/usr/bin/env python3
"""[PROVENANCE one-shot, runK] Replace the silent `except Exception: pass`
in the injected hook with a warning + full traceback so a binding failure is
visible in server.log instead of silently falling back.

Final overlay sha256 after this patch (runK):
bd5f3c5be71799c131e62f5681fd01ba62f26c3479167936c1e152f8876f7680
"""
import hashlib

p = "/root/q4runs/src-attn/production_overlay/vllm/v1/executor/multiproc_executor.py"
s = open(p).read()
old = """        try:
            from q4_runtime_numa import apply_worker_runtime_policy
            apply_worker_runtime_policy(
                local_rank,
                vllm_config.parallel_config.tensor_parallel_size,
            )
        except Exception:
            pass
"""
new = """        try:
            from q4_runtime_numa import apply_worker_runtime_policy
            apply_worker_runtime_policy(
                local_rank,
                vllm_config.parallel_config.tensor_parallel_size,
            )
        except Exception:
            logger.warning("q4numa runtime hook failed\\n%s", traceback.format_exc())
"""
assert s.count(old) == 1
s = s.replace(old, new)
open(p, "w").write(s)
compile(s, p, "exec")
print("overlay sha", hashlib.sha256(s.encode()).hexdigest())
