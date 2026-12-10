# GCC 13 runtime, pinned

`libstdc++.so.6.0.32` provides `GLIBCXX_3.4.32` — the symbol version that
`vllm_fl/_C` and the Triton HCU backend were built against. The bare compute
nodes only ship `GLIBCXX_3.4.25` (SugonOS, glibc 2.28), so the production entry
chain cannot import without this library on `LD_LIBRARY_PATH`.

This is a pinned copy, not a symlink into a module tree: the ABI a run sees
cannot change underneath it. The hash lives in `SHA256SUMS`; each run records it.

- origin: GCC 13.2.0 libstdc++, copied from `qwen4_vllm/libs/gcc13` (read-only baseline)
- max symbol version: `GLIBCXX_3.4.32`
- own GLIBC deps: `GLIBC_2.2.5` .. `GLIBC_2.6` only → loads on the node's glibc 2.28
- host system libraries are never modified; isolation is `LD_LIBRARY_PATH` only

Proof: `acceptance/slurm/p0_abi_verify.sbatch`, bare compute node, no container.
