"""prod_patch_applicability.py — production flash_attn.py patch applicability (CPU)."""
from __future__ import annotations
import json
import py_compile
import shutil
import sys
from pathlib import Path

FA = Path("/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/vllm/v1/attention/backends/flash_attn.py")


def main():
    results = {}
    # 1. production anchor
    if FA.exists():
        src = FA.read_text(errors="ignore")
        i = src.find("reshape_and_cache_flash(")
        ctx = src[i:i + 320] if i >= 0 else ""
        results["prod_anchor"] = {
            "exists": i >= 0,
            "args_8": all(a in ctx for a in (
                "key,", "value,", "key_cache,", "value_cache,",
                "slot_mapping,", "self.kv_cache_dtype,")),
        }
    else:
        results["prod_anchor"] = {"exists": False,
                                 "why": "prod file not on CPU cluster"}
    # 2. triton import path (file existence; import needs venv310)
    tf = Path("/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/"
              "site-packages/vllm/v1/attention/ops/"
              "triton_reshape_and_cache_flash.py")
    results["triton_import"] = {"resolvable": tf.exists(),
        "note": "import needs venv310 (prod env); file existence check"}
    # 3. patched syntax (copy compile)
    if FA.exists():
        tmp = Path("/tmp/fa_patched.py")
        shutil.copy(FA, tmp)
        t = tmp.read_text(errors="ignore")
        patched = ("try:\n            reshape_and_cache_flash(\n"
               "                key,\n                value,\n"
               "                key_cache,\n                value_cache,\n"
               "                slot_mapping,\n                self.kv_cache_dtype,\n"
               "                layer._k_scale,\n                layer._v_scale,\n"
               "            )\n        except Exception:\n"
               "            from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (\n"
               "                triton_reshape_and_cache_flash,\n            )\n"
               "            triton_reshape_and_cache_flash(\n"
               "                key,\n                value,\n"
               "                key_cache,\n                value_cache,\n"
               "                slot_mapping,\n                self.kv_cache_dtype,\n"
               "                layer._k_scale,\n                layer._v_scale,\n"
               "            )")
        if patched in t:  # patch 已应用（共享文件系统——真机 patch 同步）
            tmp.write_text(t.replace(old, new, 1))
            try:
                py_compile.compile(str(tmp), doraise=True)
                results["patched_syntax"] = {"ok": True}
            except py_compile.PyCompileError as e:
                results["patched_syntax"] = {"ok": False, "error": str(e)[:100]}
        else:
            results["patched_syntax"] = {"ok": False,
                "why": "anchor mismatch"}
        tmp.unlink(missing_ok=True)
    ok = (results.get("prod_anchor", {}).get("exists", False)
          and results.get("prod_anchor", {}).get("args_8", False)
          and results.get("triton_import", {}).get("resolvable", False)
          and results.get("patched_syntax", {}).get("ok", False))
    out = {"results": results, "PATCH_APPLICABLE": bool(ok),
           "note": "CPU static+import-chain; real triton exec = gfx936"}
    print(json.dumps(out, indent=1, ensure_ascii=False)[:1500])
    here = Path(__file__).parent
    with open(here / "prod_patch_applicability.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("PATCH_APPLICABLE:", out["PATCH_APPLICABLE"])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
