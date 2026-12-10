"""G9 - TP2 OpenAI-compatible server, real text generation, latency metrics.

The server runs as its own process group so it can always be torn down, and its
log is captured whether the stage passes or fails. Latency is measured at the
client on the SSE stream: TTFT is the first content chunk, TPOT is the mean
inter-token interval of the rest. This needs no internal metrics endpoint, so
the numbers are what a caller actually experiences.
"""
from __future__ import annotations

import http.client
import json
import os
import signal
import socket
import subprocess
import time

from ..base import Context, Stage, StageResult

START_TIMEOUT = 2400.0
REQ_TIMEOUT = 180.0
REQUESTS = 5
MAX_TOKENS = 64

PROMPTS = [
    "用一句话解释什么是张量并行。",
    "Write one sentence about why memory bandwidth limits decode speed.",
    "列出三个影响大模型推理延迟的因素。",
    "What is the capital of France? Answer in one short sentence.",
    "简述 MoE 模型中专家路由的作用。",
]


def _percentile(vals, q):
    a = sorted(vals)
    if not a:
        return None
    idx = min(len(a) - 1, int(round(q * (len(a) - 1))))
    return a[idx]


def _port_free(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1.0)
        return s.connect_ex(("127.0.0.1", port)) != 0


def _wait_health(port: int, proc, deadline: float) -> bool:
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            c.request("GET", "/health")
            r = c.getresponse()
            r.read()
            c.close()
            if r.status == 200:
                return True
        except Exception:
            pass
        time.sleep(2.0)
    return False


def _stream_once(port: int, prompt: str):
    payload = {
        "model": "qwen4",
        "prompt": prompt,
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=REQ_TIMEOUT)
    t_send = time.time()
    conn.request("POST", "/v1/completions", json.dumps(payload),
                 {"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        body = resp.read()[:600].decode("utf-8", "replace")
        conn.close()
        raise RuntimeError(f"HTTP {resp.status}: {body}")

    times, text, usage, buf, done = [], [], {}, b"", False
    while not done:
        chunk = resp.read(4096)
        if not chunk:
            break
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                piece = ch.get("text") or ""
                if piece:
                    times.append(time.time() - t_send)
                    text.append(piece)
    conn.close()

    if not times:
        raise RuntimeError("stream produced no content tokens")
    ttft = times[0]
    tpot = ((times[-1] - times[0]) / (len(times) - 1)) if len(times) > 1 else 0.0
    return {
        "ttft_s": ttft,
        "tpot_s": tpot,
        "tokens": len(times),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "text": "".join(text)[:200],
    }


class G9Service(Stage):
    id = "G9"
    title = "TP2 server, text generation, TTFT / TPOT / throughput"
    requires_gpu = True
    timeout_s = 3000.0

    def run(self, ctx: Context) -> StageResult:
        t0 = time.time()
        ev = ctx.evidence_dir(self.id)
        port = ctx.port
        if not _port_free(port):
            return self.fail(t0, f"port {port} already in use", {}, str(ev))

        cmd = [ctx.py, "-m", "vllm.entrypoints.openai.api_server",
               "--model", str(ctx.model_dir),
               "--served-model-name", "qwen4",
               "--tensor-parallel-size", "2",
               "--dtype", "float16",
               "--enforce-eager",
               "--max-model-len", "2048",
               "--gpu-memory-utilization", "0.90",
               "--port", str(port),
               "--host", "127.0.0.1"]
        (ev / "cmd.txt").write_text(" ".join(cmd))
        log_path = ev / "server.log"

        lf = open(log_path, "w")
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                start_new_session=True)
        (ev / "pid.txt").write_text(str(proc.pid))
        try:
            ready = _wait_health(port, proc, time.time() + START_TIMEOUT)
            if not ready:
                lf.flush()
                tail = log_path.read_text()[-3000:] if log_path.is_file() else ""
                rc = proc.poll()
                return self.fail(
                    t0,
                    f"server not healthy within {START_TIMEOUT:.0f}s "
                    f"(rc={rc}); tail: {tail}",
                    {"pid": proc.pid, "rc": rc}, str(ev))

            startup_s = round(time.time() - t0, 2)
            runs = []
            problems = []
            for i, prompt in enumerate(PROMPTS[:REQUESTS]):
                try:
                    runs.append(_stream_once(port, prompt))
                except Exception as e:
                    problems.append(f"request {i} failed: {type(e).__name__}: {e}")
                    break

            if problems:
                return self.fail(t0, "; ".join(problems),
                                 {"startup_s": startup_s, "runs": runs}, str(ev))

            ttfts = [r["ttft_s"] for r in runs]
            tpots = [r["tpot_s"] for r in runs if r["tpot_s"] > 0]
            prefill = [r["prompt_tokens"] / r["ttft_s"]
                       for r in runs if r["prompt_tokens"] and r["ttft_s"] > 0]
            decode = [1.0 / t for t in tpots]

            metrics = {
                "startup_s": startup_s,
                "port": port,
                "requests": len(runs),
                "ttft_ms": {
                    "p50": round(_percentile(ttfts, 0.50) * 1000, 1),
                    "p95": round(_percentile(ttfts, 0.95) * 1000, 1),
                    "min": round(min(ttfts) * 1000, 1),
                    "max": round(max(ttfts) * 1000, 1),
                },
                "tpot_ms": {
                    "p50": round(_percentile(tpots, 0.50) * 1000, 1) if tpots else None,
                    "p95": round(_percentile(tpots, 0.95) * 1000, 1) if tpots else None,
                },
                "prefill_tps": round(_percentile(prefill, 0.50), 2) if prefill else None,
                "decode_tps": round(_percentile(decode, 0.50), 2) if decode else None,
                "tokens_per_req": [r["tokens"] for r in runs],
                "prompt_tokens_per_req": [r["prompt_tokens"] for r in runs],
                "samples": runs,
            }
            (ev / "perf.json").write_text(
                json.dumps(metrics, indent=2, ensure_ascii=False))

            return self.ok(
                t0,
                f"serve up in {startup_s}s; TTFT p50 "
                f"{metrics['ttft_ms']['p50']}ms p95 {metrics['ttft_ms']['p95']}ms; "
                f"decode {metrics['decode_tps']} tok/s",
                metrics, str(ev))
        finally:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except OSError:
                pass
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except OSError:
                    pass
            lf.close()
