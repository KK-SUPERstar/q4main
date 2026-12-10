# DEVELOPMENT_STATUS

Updated 2026-12-10 23:30 CST. Based on freeze-20261210-gfx936-runtime (1f1216f).

## Checkpoint
- repo: /public/home/ac9nhstknb/qwen4_vllm, branch main
- HEAD: 05dcde6 feat(gfx936): reproducible CPU-side op build + venv activation
- tag: gfx936-cpu-build-v1
- previous tags untouched (freeze-20261210-gfx936-runtime etc.)

## Established facts (measured, not assumed)
1. DTK 26.04 compiles for gfx936 on a CPU-only login node. No container needed.
2. Three op libs (gemv/moe/gdn) build reproducibly for gfx906, gfx928,
   gfx936 and multi-arch. Symbols exported, no missing dyn deps.
3. vLLM full python stack imports on CPU-only node: torch 2.10.0,
   vllm 0.32.0, vllm_fl. Solved by standalone CPython 3.10.22 + libmsgpackc.so.2.
4. All op sources live under ops/gfx906/; gfx936/ holds only artifacts,
   patches and docs. Same source, different --offload-arch.

## Blocked / open
- venv310 symlink still points at missing /usr/bin/python3.10. Use $Q4PY
  from activate_q4env.sh instead; do NOT rely on venv310/bin/python.
- libiso/ untracked in repo (GLIBCXX isolation libs from earlier stage).
- CU count / VRAM / RCCL version on gfx936: require powered-on GPU node.
- gfx936 op runtime correctness: requires GPU.

## Next steps in the mandated order
Step 1 (partially done): DTK confirmed. CU/VRAM/RCCL pending GPU power-on.
Step 2 onwards: all require real gfx936 cards.
