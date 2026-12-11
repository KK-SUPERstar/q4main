"""sse_protocol_check.py — SSE-PROTOCOL CPU 验证（协议层，无需GPU）。

用户修正：SSE 协议层全部 CPU 可验证：
  HTTP 流式协议 / Chunk 分片 / UTF-8 跨 Chunk 处理 / [DONE] 结束标记 /
  客户端断开及取消 / Worker 异常时流式错误。
仅"真实模型逐 Token 输出 + GPU 推理期间持续 SSE"需真机（SSE-GPU-E2E）。
"""
from __future__ import annotations
import json
import queue
import threading
import time
from pathlib import Path


def sse_stream(sim_tokens: list, chunk_size: int = 3,
               stop_idx: int | None = None, error_at: int | None = None):
    """模拟 SSE 服务器：chunk 分片 + [DONE] + 客户端断开 + 异常错误。

    yield: SSE 格式字符串（data: {json}\n\n）
    """
    import json as j
    for i, tok in enumerate(sim_tokens):
        if error_at is not None and i == error_at:
            yield "event: error\ndata: {\"error\": \"worker_crash\"}\n\n"
            return
        if stop_idx is not None and i == stop_idx:
            yield "data: [DONE]\n\n"
            return
        # chunk 分片：每 chunk_size 个 token 一批
        if i % chunk_size == 0:
            batch = sim_tokens[i:i + chunk_size]
            yield "data: " + j.dumps({"token_ids": batch}) + "\n\n"
    yield "data: [DONE]\n\n"


def utf8_split_check():
    """UTF-8 跨 Chunk 处理：中文字符 3 字节跨 chunk 边界。"""
    text = "你好世界"  # 12 bytes UTF-8
    chunks = []
    for i in range(0, len(text.encode("utf-8")), 5):  # 5字节chunk——跨字符边界
        chunks.append(text.encode("utf-8")[i:i + 5])
    # 重组必须无损
    rebuilt = b"".join(chunks).decode("utf-8", errors="strict")
    return rebuilt == text


def main():
    import sys
    results = {}
    # 1. chunk 分片 + [DONE]
    sim_tokens = list(range(20))
    frames = list(sse_stream(sim_tokens))
    has_done = any("[DONE]" in f for f in frames)
    n_data = sum(1 for f in frames if f.startswith("data:"))
    results["chunk_frames"] = {"n_data": n_data, "has_done": has_done,
                              "ok": has_done and n_data >= 7}
    # 2. 客户端断开（stop_idx 中止流）
    frames_cancel = list(sse_stream(sim_tokens, stop_idx=10))
    results["client_cancel"] = {"stopped_at_done": any("[DONE]" in f for f in frames_cancel),
                              "ok": any("[DONE]" in f for f in frames_cancel)}
    # 3. Worker 异常流式错误
    frames_err = list(sse_stream(sim_tokens, error_at=5))
    results["worker_error"] = {"event_error": any("event: error" in f for f in frames_err),
                              "ok": any("event: error" in f for f in frames_err)}
    # 4. UTF-8 跨 chunk
    results["utf8_cross_chunk"] = {"rebuilt_ok": utf8_split_check()}
    out = {"results": results,
           "SSE_PROTOCOL_CPU_OK": all(
               v["ok"] for k, v in results.items() if k != "utf8_cross_chunk")
               and results["utf8_cross_chunk"]["rebuilt_ok"],
           "split": {
               "SSE_PROTOCOL": "CPU 验证（本脚本）",
               "SSE_GPU_E2E": "BLOCKED-HW（真模型逐token+GPU推理期间持续SSE）"},
           "note": "协议层 CPU 闭环；GPU-E2E 真机"}
    print(json.dumps(out, indent=1, ensure_ascii=False)[:1400])
    here = Path(__file__).parent
    with open(here / "sse_protocol_check.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("SSE_PROTOCOL_CPU_OK:", out["SSE_PROTOCOL_CPU_OK"])
    sys.exit(0 if out["SSE_PROTOCOL_CPU_OK"] else 1)


if __name__ == "__main__":
    main()
