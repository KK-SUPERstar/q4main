"""Run a single final single-request acceptance suite after explicit warmup."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent


def wait_healthy(port, timeout):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(2)
    raise RuntimeError("server did not become healthy")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--port", default=8117, type=int)
    parser.add_argument("--warmup-ledger", type=Path)
    args = parser.parse_args()
    os.environ["Q4_PORT"] = str(args.port)
    import bench_tpot_dist as bench

    args.reference.read_bytes()
    wait_healthy(args.port, 2700)
    # Exercise the same languages/prompts and small prefill shapes as the
    # measured suite. Cap extra long-context warmup to representative bins.
    for prompt, length in [(p, 24) for p in bench.PROMPTS] + [
        ("Return a word." + " x" * n, 8) for n in (32, 128, 512, 2048)
    ]:
        start = time.monotonic()
        bench.run(prompt, length)
        print(f"warmup chars={len(prompt)} output={length} s={time.monotonic()-start:.2f}",
              flush=True)
    if args.warmup_ledger:
        from contextlib import suppress
        marker = args.warmup_ledger / "RECORD"
        marker.touch(exist_ok=False)
        try:
            bench.run(bench.PROMPTS[0], 48)
        finally:
            with suppress(FileNotFoundError):
                marker.unlink()
        time.sleep(2)
    # Exclusive result claim. A second runner cannot execute this measurement.
    with args.result.open("x", encoding="utf-8") as result:
        result.write('{"status":"running"}\n')
    return subprocess.call([
        sys.executable, str(HERE / "bench_tpot_dist.py"), "--tag", "single100_final",
        "--n", "256", "--reference", str(args.reference), "--out", str(args.result),
        "--skip-warmup", "--strict",
    ])


if __name__ == "__main__":
    raise SystemExit(main())
