"""Compile both specializations of the actual QSA kernel without a GPU."""
import ast
import hashlib
import importlib.util
import os
from pathlib import Path


def main():
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    path = Path(__file__).resolve().parents[2] / "production_overlay/vllm/models/qwen4_exp/amd/ops/qsa.py"
    src = path.read_text(encoding="utf8")
    fn = next(node for node in ast.parse(src).body
              if getattr(node, "name", "") == "_qsa_sparse_paged_gqa_splitk_kernel")
    lines = src.splitlines()[fn.decorator_list[0].lineno - 1:fn.end_lineno]
    module = Path(os.environ["TMPDIR"]) / "qsa_device.py"
    module.write_text("import triton\nimport triton.language as tl\n" + "\n".join(lines) + "\n")
    spec = importlib.util.spec_from_file_location("qsa_device", module)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    kernel = getattr(mod, fn.name)
    const = dict(TOPK=2051, PAGE_SIZE=16, PAGE_TABLE_WIDTH=512, GROUP_SIZE=8,
                 HEAD_DIM=256, NUM_QUERY_HEADS=8, NUM_SPLITS=64, NUM_TILES=129,
                 BLOCK_M=8, BLOCK_N=16, USE_SEQ_LENS=False)
    ptr_types = {"q_ptr": "*bf16", "k_cache_ptr": "*bf16", "v_cache_ptr": "*bf16",
                 "indices_ptr": "*i32", "block_table_ptr": "*i32",
                 "token_to_req_ptr": "*i32", "partial_output_ptr": "*fp32",
                 "partial_lse_ptr": "*fp32", "output_ptr": "*bf16",
                 "seq_lens_ptr": "*i32"}
    types = [ptr_types.get(name, "i32") for name in kernel.arg_names
             if name not in const]
    for warps, skip, lens in [(w, s, l) for l in (False, True)
                              for w, s in ((4, False), (4, True), (8, False), (8, True))]:
        const["SKIP_EMPTY"] = skip
        const["USE_SEQ_LENS"] = lens
        signature = dict(zip(kernel.arg_names, types + ["constexpr"] * len(const)))
        source = ASTSource(kernel, signature, constexprs=const)
        result = triton.compile(source, target=GPUTarget("hip", "gfx936", 64),
                                options={"num_warps": warps, "num_stages": 1})
        blob = result.asm["hsaco"]
        assert blob.startswith(b"\x7fELF")
        asm = result.asm["amdgcn"]
        assert "gfx936" in asm
        print("WARPS", warps, "SKIP_EMPTY", skip, "USE_SEQ_LENS", lens,
              "hsaco", len(blob), hashlib.sha256(blob).hexdigest(), flush=True)
        for line in asm.splitlines():
            if any(key in line for key in ("ScratchSize:", "Occupancy:", "spill_count:")):
                print(line.strip(), flush=True)


if __name__ == "__main__":
    main()
