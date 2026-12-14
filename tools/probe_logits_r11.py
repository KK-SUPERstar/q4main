#!/usr/bin/env python
"""R12 排名级分叉探针：在首个差异位置记录 Top-1/Top-2 的 logprob、差值、双方排名。

目的：区分"接近平局的浮点抖动导致排名翻转"与"明显的计算偏差"。
logprob = log_softmax(logit)，因此两个候选的 logprob 之差 == 两者 logit 之差。

用法：
  python probe_logits_r11.py --n 128 --m 3 --prompt-idx 0 [--topk 20] [--out x.json]
"""
from __future__ import annotations
import argparse, json, math, sys, threading, urllib.request

URL = "http://127.0.0.1:8101/v1/completions"
MODEL_DIR = "/root/private_data/qwen4_vllm/model_qwen4_exp"

PROMPTS = [
    "The first ten prime numbers are",
    "The history of artificial intelligence began",
    "中国的首都是",
    "Explain how a bicycle gear works in simple terms:",
]


def call(prompt, n, topk):
    payload = dict(model="qwen4", prompt=prompt, temperature=0, seed=123,
                   max_tokens=n, ignore_eos=True, stream=False,
                   return_token_ids=True, logprobs=topk)
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        obj = json.load(r)
    if "error" in obj:
        raise ValueError(obj["error"])
    ch = obj["choices"][0]
    ids = ch.get("token_ids")
    lp = ch["logprobs"]
    return dict(ids=ids, tokens=lp["tokens"], chosen=lp["token_logprobs"],
                top=lp["top_logprobs"], text=ch.get("text", ""))


def rank_of(target_id, top_dict, tok2id):
    """返回 (排名, logprob)；排名从 1 开始，未进 topk 返回 (None, None)。"""
    target_txt = tok2id["decode"](target_id)
    items = sorted(top_dict.items(), key=lambda kv: kv[1], reverse=True)
    for i, (k, v) in enumerate(items, 1):
        if k == target_txt:
            return i, v
    return None, None


def top2(top_list):
    items = sorted(top_list.items(), key=lambda kv: kv[1], reverse=True)
    return items[:2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--m", type=int, default=3)
    ap.add_argument("--prompt-idx", type=int, default=0)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    tok2id = {"decode": lambda i: tk.decode([i])}

    prompt = PROMPTS[a.prompt_idx]
    ref = call(prompt, a.n, a.topk)

    rows, errs = [None] * a.m, []
    barrier = threading.Barrier(a.m)

    def worker(i):
        try:
            barrier.wait(timeout=30)
            rows[i] = call(prompt, a.n, a.topk)
        except Exception as e:  # noqa
            errs.append(f"{i}:{type(e).__name__}:{e}")

    ths = [threading.Thread(target=worker, args=(i,)) for i in range(a.m)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    if errs:
        print(json.dumps({"error": errs}, ensure_ascii=False))
        return

    report = {"prompt_idx": a.prompt_idx, "m": a.m, "n": a.n, "topk": a.topk,
              "ref_ids_head": ref["ids"][:4], "slots": []}
    for i, r in enumerate(rows):
        ids_r, ids_c = ref["ids"], r["ids"]
        first = None
        for j in range(min(len(ids_r), len(ids_c))):
            if ids_r[j] != ids_c[j]:
                first = j
                break
        slot = {"slot": i, "first_diff": first}
        if first is None:
            slot["exact"] = True
            report["slots"].append(slot)
            continue
        slot["exact"] = False
        slot["ref_tok"] = ids_r[first]
        slot["conc_tok"] = ids_c[first]
        slot["ref_txt"] = ref["tokens"][first]
        slot["conc_txt"] = r["tokens"][first]

        rt, ct = ref["top"][first], r["top"][first]
        r2, c2 = top2(rt), top2(ct)
        slot["ref_top2"] = [{"txt": k, "lp": round(v, 6)} for k, v in r2]
        slot["conc_top2"] = [{"txt": k, "lp": round(v, 6)} for k, v in c2]
        slot["ref_margin"] = round(r2[0][1] - r2[1][1], 6) if len(r2) > 1 else None
        slot["conc_margin"] = round(c2[0][1] - c2[1][1], 6) if len(c2) > 1 else None

        # 两个候选在双方 top-k 里的排名与 logprob
        rk_c_in_ref, lp_c_in_ref = rank_of(ids_c[first], rt, tok2id)
    if rk_c_in_ref is None:
        slot["conc_tok_absent_txt"] = tok2id["decode"](ids_c[first])
        slot["ref_topk_keys"] = list(rt.keys())[:8]
        rk_r_in_conc, lp_r_in_conc = rank_of(ids_r[first], ct, tok2id)
        slot["conc_tok_rank_in_ref"] = rk_c_in_ref
        slot["conc_tok_lp_in_ref"] = None if lp_c_in_ref is None else round(lp_c_in_ref, 6)
        slot["ref_tok_rank_in_conc"] = rk_r_in_conc
        slot["ref_tok_lp_in_conc"] = None if lp_r_in_conc is None else round(lp_r_in_conc, 6)

        # 该位置双方 top-k 的逐项 logprob 差（共享 token 上）
        shared = []
        for k, v in rt.items():
            if k in ct:
                shared.append((k, round(v, 6), round(ct[k], 6), round(ct[k] - v, 6)))
        shared.sort(key=lambda x: abs(x[3]), reverse=True)
        slot["shared_topk_delta"] = {
            "n_shared": len(shared),
            "max_abs_delta": shared[0][3] if shared else None,
            "mean_abs_delta": round(sum(abs(x[3]) for x in shared) / len(shared), 6) if shared else None,
            "head": [{"txt": s[0], "ref_lp": s[1], "conc_lp": s[2], "delta": s[3]} for s in shared[:6]],
        }
        # 该位置的熵近似与 top1 概率，判断是否接近平局
        slot["ref_top1_prob"] = round(math.exp(r2[0][1]), 6) if r2 else None
        slot["conc_top1_prob"] = round(math.exp(c2[0][1]), 6) if c2 else None
        report["slots"].append(slot)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(report, f, ensure_ascii=False)


if __name__ == "__main__":
    main()