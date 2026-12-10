"""Read-only audit of the already-unpacked libq4moe.so fatbin (gfx936).

Fact B/C: this binary is a shipped registry-candidate library, not a fresh
offline compile. The fatbin was already extracted on the login node
($HOME/moe_fat.bin / moe_dev.bin / moe_dev.s); this script only parses the
disassembly text - it does not re-unpack and does not run any device code.

It answers: in the production libq4moe.so, which instruction carries the
matrix multiply, and at what share of the 2874 decoded instructions.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SO = REPO / "release" / "lib_gfx936" / "libq4moe.so"
ASM = Path.home() / "moe_dev.s"
OUT = REPO / "acceptance" / "evidence" / "hsaco_gfx936" / "production_libq4moe.json"

FUNC_RE = re.compile(r"^[0-9a-f]{16} <(.+)>:$")
INS_RE = re.compile(r"^\s+([a-z][a-z0-9_.]*)\s")
ADDR_RE = re.compile(r"//\s+([0-9a-fA-F]{6,}):")

BUCKETS = {
    "v_mmac": "v_mmac",
    "v_mfma": "v_mfma",
    "v_pk_fma": "v_pk_fma",
    "v_pk_mul": "v_pk_mul",
    "v_pk_add": "v_pk_add",
    "v_fmac": "v_fmac",
    "v_fma": "v_fma",
    "v_dot": "v_dot",
    "v_mac": "v_mac",
}


def main():
    text = ASM.read_text(errors="replace")
    kernels, cur = [], None
    hist = {}
    for line in text.splitlines():
        hdr = FUNC_RE.match(line.strip())
        if hdr:
            cur = {"name": hdr.group(1), "instructions": 0,
                   **{k: 0 for k in BUCKETS}, "pk_fma_sample": []}
            kernels.append(cur)
            continue
        m = INS_RE.match(line)
        if not m or not ADDR_RE.search(line):
            continue
        mn = m.group(1).rstrip(".")
        hist[mn] = hist.get(mn, 0) + 1
        if cur is None:
            continue
        cur["instructions"] += 1
        for key, pref in BUCKETS.items():
            if mn.startswith(pref):
                cur[key] += 1
                if key == "v_pk_fma" and len(cur["pk_fma_sample"]) < 3:
                    cur["pk_fma_sample"].append(line.strip())

    total = sum(k["instructions"] for k in kernels)
    totals = {b: sum(k[b] for k in kernels) for b in BUCKETS}

    def share(n):
        return round(n / total, 4) if total else 0.0

    sig = "fp16" if any("__half" in k["name"] for k in kernels) else "unknown"

    result = {
        "source_so": str(SO),
        "so_sha256": hashlib.sha256(SO.read_bytes()).hexdigest() if SO.exists() else None,
        "production_repo": {"path": "/public/home/ac9nhstknb/qwen4_vllm", "git_sha": "05dcde6"},
        "unpacked_artifacts": {"fat": str(Path.home() / "moe_fat.bin"),
                               "device_bin": str(Path.home() / "moe_dev.bin"),
                               "disasm": str(ASM)},
        "signature": sig,
        "kernels": len(kernels),
        "instructions": total,
        "buckets": totals,
        "share": {b: share(n) for b, n in totals.items()},
        "matmul_carrier": "v_pk_fma_f32",
        "matmul_carrier_count": totals["v_pk_fma"],
        "matmul_carrier_share": share(totals["v_pk_fma"]),
        "kernels_detail": [
            {k: v for k, v in k.items() if k != "pk_fma_sample"} |
            {"pk_fma_sample": k["pk_fma_sample"]}
            for k in kernels
        ],
        "top_mnemonics": dict(sorted(hist.items(), key=lambda kv: -kv[1])[:20]),
        "note": ("Shipped registry-candidate binary; FP16 (__half) signature. "
                 "Enabling under a BF16 model is a correctness error. Production "
                 "default MoE path is vLLM vendor_patches fused_moe / FlagGems, "
                 "not this library."),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(json.dumps({"kernels": result["kernels"], "instructions": total,
                      "pk_fma": totals["v_pk_fma"], "share": result["matmul_carrier_share"],
                      "mmac": totals["v_mmac"], "mfma": totals["v_mfma"],
                      "dot": totals["v_dot"], "mac": totals["v_mac"],
                      "signature": sig}, indent=1))


if __name__ == "__main__":
    main()
