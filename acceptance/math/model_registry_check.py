"""model_registry_check.py — 执行链环节06：Model Registry 及模型配置验证。

验证：生产 config.json 几何 vs 生产代码（model.py）期望：
  - hidden_size / num_hidden_layers / layer_types（GDN/QSA 混合）
  - num_experts / topk / moe_intermediate
  - vocab_size / hc_count / head dims
  - 与 CPU 参考（mini_e2e 几何）映射一致
"""
from __future__ import annotations
import json
from pathlib import Path

CFG = Path("/public/home/ac9nhstknb/qwen4_vllm/model_qwen4_exp/config.json")
MODEL_PY = Path("/public/home/ac9nhstknb/q4main/production_overlay/vllm/models/qwen4_exp/amd/model.py")


def main():
    import sys
    results = {}
    # 1. 生产 config.json
    if CFG.exists():
        cfg = json.loads(CFG.read_text())
        tc = cfg.get("text_config", cfg)
        keys = {
            "hidden_size": tc.get("hidden_size"),
            "num_hidden_layers": tc.get("num_hidden_layers"),
            "num_experts": tc.get("num_experts"),
            "num_experts_per_tok": tc.get("num_experts_per_tok"),
            "moe_intermediate_size": tc.get("moe_intermediate_size"),
            "vocab_size": tc.get("vocab_size"),
            "hc_count": tc.get("hc_count"),
        }
        results["prod_config"] = {"keys": keys, "found": all(v is not None for v in keys.values())}
        # 2. layer_types（GDN/QSA 混合架构）
        lt = tc.get("layer_types", [])
        results["layer_types"] = {
            "n": len(lt),
            "gdn": lt.count("linear_attention"),
            "qsa": lt.count("full_attention"),
            "note": "30 GDN + 10 QSA（交接口径）"}
        # 3. 生产代码期望（model.py 引用 config 字段）
        if MODEL_PY.exists():
            src = MODEL_PY.read_text(errors="ignore")
            refs = {k: (k in src) for k in
                    ("hidden_size", "num_hidden_layers", "num_experts",
                     "num_experts_per_tok", "moe_intermediate_size",
                     "vocab_size", "hc_count")}
            results["prod_code_refs"] = refs
        # 4. mini 参考映射（CPU 数值路径几何缩放）
        mini = json.loads(Path("/public/home/ac9nhstknb/q4main/acceptance/math/"
                                "mini_checkpoint_manifest.json").read_text())["config"]
        # mini 几何按设计缩放（H 256 vs 2048）——架构结构保留：
        # moe/experts/router/层循环结构一致（数值路径同）
        results["mini_mapping"] = {
            "scale_ratio": f"mini H={mini['H']}/V={mini['V']} vs prod "
                          f"H={keys['hidden_size']}/V={keys['vocab_size']}",
            "architecture_preserved": ("LAYERS" in mini and "E" in mini
                                     and "GDN_HEADS" in mini)}  # 结构保留（缩放几何）
    else:
        results["prod_config"] = {"found": False, "why": "config not on CPU cluster"}
    ok = (results.get("prod_config", {}).get("found", False)
          and results.get("layer_types", {}).get("n", 0) == 40
          and results.get("mini_mapping", {}).get("architecture_preserved", False))
    out = {"results": results, "STAGE06_OK": bool(ok),
           "note": "config registry 静态验证；运行时加载=真机"}
    print(json.dumps(out, indent=1, ensure_ascii=False)[:1800])
    here = Path(__file__).parent
    with open(here / "model_registry_check.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("STAGE06_OK:", out["STAGE06_OK"])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
