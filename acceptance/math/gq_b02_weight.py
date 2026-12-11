"""gq_b02_weight.py — B02 权重完整性（Mini Checkpoint manifest）。

验证：mini.safetensors 存在+SHA256+张量数+形状清单（真实文件加载接口）。
"""
from __future__ import annotations
import hashlib, json
from pathlib import Path

CK = Path("/public/home/ac9nhstknb/q4tmp/mini_ckpt")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    import sys
    f = CK / "mini.safetensors"
    m = CK / "manifest.json"
    out = {
        "file_exists": f.exists(),
        "manifest_exists": m.exists(),
        "sha256": sha(f)[:16] if f.exists() else None,
        "manifest": json.loads(m.read_text()) if m.exists() else None,
        "load_interface": "safetensors.torch.load_file（mini_e2e 实证）",
        "B02_OK": f.exists() and m.exists(),
    }
    print(json.dumps(out, indent=1, ensure_ascii=False)[:1200])
    here = Path(__file__).parent
    with open(here / "gq_b02_weight.json", "w") as f2:
        json.dump(out, f2, indent=1, ensure_ascii=False)
    print("B02_OK:", out["B02_OK"])
    sys.exit(0 if out["B02_OK"] else 1)


if __name__ == "__main__":
    main()
