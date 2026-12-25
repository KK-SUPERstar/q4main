"""Create a per-run import tree. Refuse unreviewed site-packages revisions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from adapt_single100 import ASYNC, BLOCK_TABLE, GDN, INDEXER, REJECT, RUNNER, SPEC, adapt

HERE = Path(__file__).resolve().parent
AMD = "vllm/models/qwen4_exp/amd/"
R36 = {
    "vllm/models/qwen4_exp/amd/mtp.py": "5e1b3cae38e1d92380f3c0d226cbf2a2dbebfe0163d2d91f81ca5da154585c75",
    "vllm/models/qwen4_exp/amd/model.py": "13d82d3ba1028ffd854e68ac53823703b1e8e9bed84cc6e205d86586651d9b50",
    "vllm/models/qwen4_exp/amd/qsa.py": "b4c12ad7b7d4489d20205e3a19a436fe2d93c0cc083fe55c498321b0e9d53282",
    "vllm/models/qwen4_exp/amd/ops/qsa.py": "14d794a26aa7e997f6e023b72c85f2c571aa91034e974a19a09387e0a493e3ff",
    "vllm/models/qwen4_exp/amd/low_latency_gemm.py": "34c58ae222b5979222bd3209950bbf289d055dedb33c8f9adcf8c5f7f0bcad18",
    "vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py": "fb0dafcdc81f5e2c2c9f6c129123352a6afb68c7408e1918413ff1441b14e313",
}
# R36 with the missing draft sample restored in the installed speculator.
R36_RESTORED = {SPEC: "8ae41112bbc3ff7f5245b57a94423f5d68979d0e63d7b201110f46201c1a77d3"}
PINS = {
    REJECT: "99556e8419a66b3bd1ce993a056a4974856bda810b3d1154d6104a1609a518c0",
    INDEXER: "ca8ede9f27c933b85a3a3e45e8e1b4f7693c8f0271ff3cab3fa6fb64de8c2476",
    AMD + "qsa.py": "cee7f452a18886f035e51e3137848bdc266e5d018be04b7a706637d603d3fec7",
    "vllm/models/qwen4_exp/amd/model.py": "6f88a1243b92100023b0338aee81155e7655190f6a293973dcbda4bf102d04df",
    "vllm/models/qwen4_exp/amd/hyperconnection.py": "ec0db27ea9d5eceda31f13c4e4edc1efe4664f5ad2c97531f2baff253491fb5e",
    "vllm/models/qwen4_exp/amd/low_latency_gemm.py": "50f51ad907c7393beab4e5aa3ddeccf249cac768b87a2d75376ff19efbd6c75f",
    "vllm/v1/worker/gpu/async_utils.py": "c71b6d250b51ffa1038d568f3134f2dca8910e43944aa080202307d7e29bfcf7",
    "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py": "c8f0880767b0883e1e359c523f36fb8eb023432b43faea27851c1432fd8dd6b7",
    "vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py": "2133fa15bae57b85a5d0fb1a32124b25d32987117fdce58d032c67331cfe8d48",
    AMD + "ops/qsa.py": "d104e05841473b7200d9a6f12b02667b88b01522ceeb3be5c1bbd50f9dcb247d",
    AMD + "mtp.py": "d22c3b784656fc71f1e634506b2ae3da4115875fb0eadaade0147e00970e582a",
    RUNNER: "1902f2a357da20ccbafa5b71f3b73b030b73dbc0c3f74a7f67a5b9dc5da2b656",
    "vllm/v1/executor/multiproc_executor.py": "948c15e09617b02e2d0746d9ee20b43168b083da71313d05f06b29a753f8570b",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(site, dest):
    site, dest = site.resolve(), dest.resolve()
    if site == dest or site in dest.parents:
        raise ValueError("stage outside site-packages")
    pins = PINS.copy()
    if os.environ.get("Q4_BLOCK_COUNTS_DIRTY_UPLOAD") == "1":
        pins[BLOCK_TABLE] = "822b65f3d7bd4cad47693c101ba5134923876b9c81d5a609afd6bca6dee38ba8"
    for path, digest in pins.items():
        if sha(site / path) not in (digest, R36.get(path), R36_RESTORED.get(path)):
            raise ValueError("source drift: " + path)
    dest.mkdir(parents=True, exist_ok=False)
    # Shadow only the ancestors of the pinned modules. All other packages,
    # native libraries and data retain their installed layouts.
    def populate(rel):
        root = dest / rel
        root.mkdir()
        for src in (site / rel).iterdir():
            sub = rel + "/" + src.name
            target = dest / sub
            if src.name == "__pycache__":
                continue
            if sub in pins and sha(src) not in (pins[sub], R36.get(sub), R36_RESTORED.get(sub)):
                raise ValueError("source drift during staging: " + sub)
            if sub == RUNNER:
                runner = adapt(RUNNER, src.read_text(encoding="utf-8"))
                anchor = "        shard_metadata = None\n        global_input_batch = input_batch"
                if runner.count(anchor) != 1:
                    raise ValueError("unexpected sample entry")
                runner = runner.replace(anchor, """        if _q4_greedy.ENABLED:
            fast = _q4_greedy.verify(self, hidden_states, input_batch, grammar_output)
            if fast is not None:
                return fast
""" + anchor)
                target.write_bytes(runner.encode() + b"""
import single100_greedy as _q4_greedy
import q4_step_ledger as _q4_diag
_Q4_SAMPLER_UPLOAD_ON_ADMISSION = os.environ.get("Q4_SAMPLER_UPLOAD_ON_ADMISSION") == "1"
if _q4_diag.enabled():
    import sys as _q4_sys
    _q4_diag._patch_runner(_q4_sys.modules[__name__])
""")
            elif sub in pins and sub in (SPEC, GDN, ASYNC, BLOCK_TABLE, INDEXER, REJECT):
                text = adapt(sub, src.read_text(encoding="utf-8"))
                compile(text, sub, "exec")
                target.write_text(text, encoding="utf-8")
            elif sub in pins:
                shutil.copyfile(HERE.parents[1] / "production_overlay" / sub, target)
            elif any(p.startswith(sub + "/") for p in pins):
                populate(sub)
            else:
                target.symlink_to(src, target_is_directory=src.is_dir())

    populate("vllm")
    shutil.copyfile(HERE / "bootstrap/q4_step_ledger.py", dest / "q4_step_ledger.py")
    for name in (
        "single100_ops.py",
        "single100_output.py",
        "single100_greedy.py",
        "single100_schedule.py",
        "q4_gdn_strided.py",
    ):
        shutil.copyfile(HERE / name, dest / name)
    paths = [
        *pins,
        "q4_step_ledger.py",
        "single100_ops.py",
        "single100_output.py",
        "single100_greedy.py",
        "single100_schedule.py",
        "q4_gdn_strided.py",
    ]
    for path in paths:
        compile((dest / path).read_bytes(), path, "exec")
    manifest = {key: sha(dest / key) for key in paths}
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("site", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    stage(args.site, args.dest)
