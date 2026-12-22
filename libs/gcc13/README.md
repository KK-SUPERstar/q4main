# GCC 13 runtime, pinned

`libstdc++.so.6.0.32` provides `GLIBCXX_3.4.32` — the symbol version that
`vllm_fl/_C` and the Triton HCU backend were built against. The bare compute
nodes only ship `GLIBCXX_3.4.25` (SugonOS, glibc 2.28), so the production entry
chain cannot import without this library on `LD_LIBRARY_PATH`.

This is a pinned copy, not a symlink into a module tree: the ABI a run sees
cannot change underneath it. The hash lives in `SHA256SUMS`; each run records it.

- origin: conda-forge GCC 13.3.0, [Linux x86-64 libstdcxx package](https://conda.anaconda.org/conda-forge/linux-64/libstdcxx-13.3.0-hc0a3c3a_1.conda)
- max symbol version: `GLIBCXX_3.4.32`
- own GLIBC deps: `GLIBC_2.2.5` .. `GLIBC_2.6` only → loads on the node's glibc 2.28
- host system libraries are never modified; isolation is `LD_LIBRARY_PATH` only

Proof: `acceptance/slurm/p0_abi_verify.sbatch`, bare compute node, no container.

## License and corresponding source

The runtime is distributed under [GPL version 3](COPYING3) with the
[GCC Runtime Library Exception 3.1](COPYING.RUNTIME).

The corresponding source consists of the [GNU GCC 13.3.0 source archive](https://ftp.gnu.org/gnu/gcc/gcc-13.3.0/gcc-13.3.0.tar.gz)
and the [conda-forge build recipe, scripts and patches](https://github.com/conda-forge/ctng-compilers-feedstock/tree/8853ee7c0d15a9a73b35503c384f5894cf38c379/recipe).
The linked conda package also contains the exact rendered recipe and patches under
`info/recipe/`.
