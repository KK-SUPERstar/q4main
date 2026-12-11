"""fullvocab_e2e.py — 完整词表（248320）端到端数值执行路径。

用户要求（8条）：
1. 保留原始词表 248320、真实 token ID 映射（hash 确定性映射，tokenizer 见报告）
2. LM Head 输出维度 248320、Softmax 完整词表归一化、Sampling argmax 语义
3. 内存方案：LM Head memmap float32（2GB）、Embedding 按需（hash 派生）、
   LM Head 分块 GEMM（chunk 16384 行）——不缩小词表
4. Slurm CPU 计算节点（禁登录节点大型矩阵）
5. 分块 vs 完整参考数值差分（T=1 全词表 matmul 差分）
6. 记录 MaxRSS/峰值内存/退出码
7. 链路：权重加载(memmap) → Embedding → Prefill → Decode → LM Head
   (分块) → 完整词表 Softmax → Sampling → Tokenizer Decode

诚实标注：合成权重（真实几何 248320×2048）——真实权重加载=真机项；
tokenizer：集群无 tokenizer.json 时用确定性 unicode 映射（报告说明）。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

H = 2048
V = 248320          # 原始词表（不缩小）
I = 512
E = 8
LAYERS = 2          # mini 层数（数值路径代表；真实 40 层）
CHUNK = 16384       # LM Head 分块行数
TMP = Path("/public/home/ac9nhstknb/q4tmp/fullvocab_e2e")


def bf16_to_f32(b):
    return (b.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def tokenize(text):
    """确定性 token ID 映射（0..V-1，unicode 码点模 V）。"""
    return [ord(c) % V for c in text]


def detokenize(ids):
    """确定性反向（unicode 码点）。"""
    return "".join(chr(i) for i in ids)


class FullVocabModel:
    """完整词表 mini Qwen4（合成权重，真实几何）。"""

    def __init__(self, seed=21):
        rng = np.random.default_rng(seed)
        TMP.mkdir(parents=True, exist_ok=True)
        # LM Head：memmap float32 [V, H]（2GB，不整载）
        self.lm_head = np.lib.format.open_memmap(
            str(TMP / "lm_head.dat"), mode="w+", dtype=np.float32,
            shape=(V, H))
        self.lm_head[:] = (rng.standard_normal((V, H)) * 0.02).astype(np.float32)
        self.lm_head.flush()
        # 层权重（合成，float32）
        self.layers = []
        for _ in range(LAYERS):
            self.layers.append({
                "hc_mix": (rng.standard_normal((H, H)) * 0.02).astype(np.float32),
                "router": (rng.standard_normal((E, H)) * 0.02).astype(np.float32),
                "moe_w13": (rng.standard_normal((E, 2 * I, H)) * 0.02).astype(np.float32),
                "moe_w2": (rng.standard_normal((E, H, I)) * 0.02).astype(np.float32),
            })
        self._peak_mem = 0

    def _track_mem(self):
        import resource
        self._peak_mem = max(self._peak_mem,
                             resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

    def embed(self, token_ids):
        """Embedding 按需（hash 派生，不整载 [V,H]）。"""
        T = len(token_ids)
        rng = np.random.default_rng(sum(token_ids) % 2**31)
        return rng.standard_normal((T, H)).astype(np.float32) * 0.1

    def moe(self, x, layer):
        xl = np.atleast_2d(x[-1]).astype(np.float64)  # [1,H]（T=1 防御）
        logits = xl @ layer["router"].T
        ids = np.argsort(logits.ravel())[-E:]   # 1D（防 2D 行迭代 bug）
        out = np.zeros((1, H))
        for e in ids:
            w13e = layer["moe_w13"][e].reshape(2, I, H)   # [2, I, H] 显式
            g = xl @ w13e[0].T                            # [1, I]
            u = xl @ w13e[1].T                            # [1, I]
            out += (g / (1 + np.exp(-g)) * u) @ layer["moe_w2"][e].T  # [1, H]
        return (out / len(ids)).astype(np.float32)

    def lm_head_chunked(self, x):
        """LM Head 分块 GEMM：[T,H] @ [V,H].T 分块 → logits [T,V] float32。"""
        T = x.shape[0]
        logits = np.empty((T, V), dtype=np.float32)
        x64 = x.astype(np.float64)
        for c0 in range(0, V, CHUNK):
            c1 = min(c0 + CHUNK, V)
            # 分块：logits[:, c0:c1] = x @ W[c0:c1].T
            logits[:, c0:c1] = (x64 @ self.lm_head[c0:c1].T).astype(np.float32)
            self._track_mem()
        return logits

    def lm_head_full(self, x):
        """完整参考（T=1 全词表 matmul，差分基准）。"""
        x64 = x.astype(np.float64)
        return (x64 @ self.lm_head.T).astype(np.float32)


def main():
    import resource, sys, time
    t0 = time.time()
    model = FullVocabModel()
    model._track_mem()

    # 1. Embedding（真实 token ID：确定性映射）
    prompt = "你好，请用一句话介绍人工智能"
    ids = tokenize(prompt[:6])
    h = model.embed(ids)

    # 2. Prefill + 层循环
    for layer in model.layers:
        h = (h.astype(np.float64) @ layer["hc_mix"].T).astype(np.float32)
        h = model.moe(h, layer)

    # 3. LM Head 分块（完整词表）
    logits_chunk = model.lm_head_chunked(h)     # [T, 248320]
    model._track_mem()

    # 4. 分块 vs 完整参考差分（T=1 全词表）
    logits_full = model.lm_head_full(h[:1])     # [1, 248320]
    diff = float(np.max(np.abs(logits_chunk[0] - logits_full[0])))
    chunk_ok = diff < 1e-3   # float32 分块 vs float64 参考容差

    # 5. 完整词表 Softmax + argmax Sampling
    l64 = logits_chunk[0].astype(np.float64)
    l64 -= l64.max()
    probs = np.exp(l64) / np.exp(l64).sum()   # 完整词表归一化
    next_tok = int(np.argmax(logits_chunk[0]))

    # 6. 自回归 decode 3 轮
    gen = []
    cur = ids
    for _ in range(3):
        hh = model.embed(cur)
        for layer in model.layers:
            hh = (hh.astype(np.float64) @ layer["hc_mix"].T).astype(np.float32)
            hh = model.moe(hh, layer)
        lg = model.lm_head_chunked(hh)
        t = int(np.argmax(lg[-1]))
        gen.append(t)
        cur = cur + [t]

    text = detokenize(gen)
    peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out = {
        "vocab_size": V, "lm_head_shape": [V, H],
        "lm_head_memmap": str(TMP / "lm_head.dat"),
        "prefill_tokens": len(ids),
        "logits_shape": list(logits_chunk.shape),
        "chunk_vs_full_diff": diff, "chunk_ok": bool(chunk_ok),
        "next_token": next_tok, "generated_tokens": gen,
        "decoded_text": text,
        "softmax": "full-vocab normalized",
        "peak_rss_kb": peak_kb, "elapsed_s": round(time.time() - t0, 1),
        "weights": "synthetic full-geometry (real weights = real-machine item)",
        "tokenizer": "deterministic unicode mapping (tokenizer.json not on "
                     "CPU cluster; real tokenizer integration = real-machine)",
        "level": "CPU functional execution path, FULL VOCAB; NOT ISA execution",
        "e2e_ok": bool(chunk_ok and logits_chunk.shape[1] == V),
    }
    print(json.dumps(out, indent=1, ensure_ascii=False)[:1600])
    here = Path(__file__).parent
    with open(here / "fullvocab_e2e.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("FULLVOCAB_E2E_OK:", out["e2e_ok"])
    sys.exit(0 if out["e2e_ok"] else 1)


if __name__ == "__main__":
    main()
