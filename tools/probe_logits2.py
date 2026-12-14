#!/usr/bin/env python
"""R12 排名级分叉取证：首个差异位置的 Top-1/Top-2 logprob、margin、双方排名、共享 token 的 Δlp。

logprob = log_softmax(logit) → 两候选 logprob 之差即 logit 之差，可直接判断
"接近平局的舍入翻转" vs "明显的计算偏差"。
"""
from __future__ import annotations
import argparse, json, math, sys, threading, urllib.request

sys.path.insert(0, "/root/private_data/q4main/tools")
from probe_logits_r11 import call, PROMPTS, MODEL_DIR


def topn(d, n=5):
    return sorted(d.items(), key=lambda kv: kv[1], reverse=True)[:n]


def find_rank(d, txt):
    for i, (k, v) in enumerate(sorted(d.items(), key=lambda kv: kv[1], reverse=True), 1):
        if k == txt:
            return i, v
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--m", type=int, default=3)
    ap.add_argument("--prompt-idx", type=int, default=0)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    dec = lambda i: tk.decode([i])

    p = PROMPTS[a.prompt_idx]
    ref = call(p, a.n, a.topk)
    rows = [None] * a.m
    bar = threading.Barrier(a.m)

    def w(i):
        bar.wait(timeout=30)
        rows[i] = call(p, a.n, a.topk)

    ths = [threading.Thread(target=w, args=(i,)) for i in range(a.m)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()

    out = {"prompt_idx": a.prompt_idx, "m": a.m, "n": a.n, "topk": a.topk, "slots": []}
    for i, r in enumerate(rows):
        d = [j for j in range(min(len(ref["ids"]), len(r["ids"]))) if ref["ids"][j] != r["ids"][j]]
        rec = {"slot": i, "n_diff": len(d)}
        if not d:
            rec["exact"] = True
            out["slots"].append(rec)
            continue
        j = d[0]
        rec.update(exact=False, first_diff=j,
                   ref_tok=ref["ids"][j], conc_tok=r["ids"][j],
                   ref_txt=ref["tokens"][j], conc_txt=r["tokens"][j])
        rt, ct = ref["top"][j], r["top"][j]
        r5, c5 = topn(rt), topn(ct)
        rec["ref_top5"] = [{"txt": k, "lp": round(v, 6)} for k, v in r5]
        rec["conc_top5"] = [{"txt": k, "lp": round(v, 6)} for k, v in c5]
        rec["ref_margin"] = round(r5[0][1] - r5[1][1], 6) if len(r5) > 1 else None
        rec["conc_margin"] = round(c5[0][1] - c5[1][1], 6) if len(c5) > 1 else None
        rec["ref_top1_prob"] = round(math.exp(r5[0][1]), 6)
        rec["conc_top1_prob"] = round(math.exp(c5[0][1]), 6)

        # 两个候选在对方 top-k 中的排名
        rk_c, lp_c = find_rank(rt, dec(r["ids"][j]))
        rk_r, lp_r = find_rank(ct, dec(ref["ids"][j]))
        rec["conc_tok_rank_in_ref"] = rk_c
        rec["conc_tok_lp_in_ref"] = None if lp_c is None else round(lp_c, 6)
        rec["ref_tok_rank_in_conc"] = rk_r
        rec["ref_tok_lp_in_conc"] = None if lp_r is None else round(lp_r, 6)

        shared = [(k, v, ct[k], round(ct[k] - v, 6)) for k, v in rt.items() if k in ct]
        shared.sort(key=lambda x: abs(x[3]), reverse=True)
        rec["shared_delta"] = {
            "n_shared": len(shared),
            "max_abs_delta": shared[0][3] if shared else None,
            "mean_abs_delta": round(sum(abs(x[3]) for x in shared) / len(shared), 6) if shared else None,
            "head": [{"txt": s[0], "ref_lp": round(s[1], 6), "conc_lp": round(s[2], 6),
                      "delta": s[3]} for s in shared[:5]],
        }
        out["slots"].append(rec)

    print(json.dumps(out, ensure_ascii=False, indent=2))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, ensure_ascii=False)


if __name__ == "__main__":
    main()