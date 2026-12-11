"""mini_checkpoint_gen.py — Mini Qwen4 Checkpoint 生成（Safetensors）。

确定性权重（seed 固定）→ safetensors 分片保存 → manifest（SHA256/形状/张量数）。
真实加载接口：safetensors.torch.load_file（后续 E2E 用实际文件读取）。
"""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np
import safetensors.torch
import torch

# Mini 几何（缩小维度，架构与生产一致）
H = 256            # hidden（生产 2048）
I = 64             # moe_intermediate（生产 512）
E = 8              # experts top-8
V = 1024           # vocab（mini；真实 tokenizer 词表映射见报告）
LAYERS = 2         # 层（生产 40）
GDN_HEADS = 4      # GDN heads（生产 32）
OUT = Path("/public/home/ac9nhstknb/q4tmp/mini_ckpt")
SEED = 42


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    import sys
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    tensors = {}

    # Embedding（vocab, hidden）
    tensors["embed.weight"] = torch.from_numpy(
        (rng.standard_normal((V, H)) * 0.02).astype(np.float32))
    # LM Head（vocab, hidden）
    tensors["lm_head.weight"] = torch.from_numpy(
        (rng.standard_normal((V, H)) * 0.02).astype(np.float32))
    # PLE n-gram 表（简化：vocab^2 太大 → 用 hash 派生表 (V, H)）
    tensors["ple_table.weight"] = torch.from_numpy(
        (rng.standard_normal((V, H)) * 0.01).astype(np.float32))

    for li in range(LAYERS):
        p = f"layers.{li}."
        # GDN：conv1d [H, H, 4] + in_proj [3H, H]
        tensors[p + "gdn.conv1d.weight"] = torch.from_numpy(
            (rng.standard_normal((H, H, 4)) * 0.02).astype(np.float32))
        tensors[p + "gdn.in_proj.weight"] = torch.from_numpy(
            (rng.standard_normal((3 * H, H)) * 0.02).astype(np.float32))
        tensors[p + "gdn.A_log"] = torch.from_numpy(
            rng.uniform(-1, 0, (GDN_HEADS,)).astype(np.float32))
        # QSA：q/k/v proj
        for q in ("q_proj", "k_proj", "v_proj"):
            tensors[p + f"qsa.{q}.weight"] = torch.from_numpy(
                (rng.standard_normal((H, H)) * 0.02).astype(np.float32))
        # MoE：router + 8 专家 w13/w2
        tensors[p + "router.weight"] = torch.from_numpy(
            (rng.standard_normal((E, H)) * 0.02).astype(np.float32))
        for e in range(E):
            tensors[p + f"moe.experts.{e}.w13.weight"] = torch.from_numpy(
                (rng.standard_normal((2 * I, H)) * 0.02).astype(np.float32))
            tensors[p + f"moe.experts.{e}.w2.weight"] = torch.from_numpy(
                (rng.standard_normal((H, I)) * 0.02).astype(np.float32))
        # HC：attn_hc mix + mlp_hc gate_mix
        tensors[p + "hc.attn_mix.weight"] = torch.from_numpy(
            (rng.standard_normal((H, H)) * 0.02).astype(np.float32))
        tensors[p + "hc.mlp_mix.weight"] = torch.from_numpy(
            (rng.standard_normal((H, H)) * 0.02).astype(np.float32))

    # 保存 safetensors
    shards = [tensors]
    safetensors.torch.save_file(shards[0], str(OUT / "mini.safetensors"))
    # manifest
    manifest = {
        "config": {"H": H, "I": I, "E": E, "V": V, "LAYERS": LAYERS,
                   "GDN_HEADS": GDN_HEADS, "seed": SEED,
                   "note": "mini geometry; production = 2048/512/8/248320/40/32"},
        "file": "mini.safetensors",
        "sha256": sha256(OUT / "mini.safetensors"),
        "n_tensors": len(tensors),
        "tensor_shapes": {k: list(v.shape) for k, v in tensors.items()},
        "total_params": sum(v.numel() for v in tensors.values()),
        "format": "safetensors",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({k: manifest[k] for k in
                     ("config", "sha256", "n_tensors", "total_params")},
                    indent=1))
    print("MINI_CKPT_OK: True")
    sys.exit(0)


if __name__ == "__main__":
    main()
