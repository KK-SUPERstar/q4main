"""Compare an opt-in HC server with a saved, same-config MTP token reference."""
from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
from pathlib import Path


CASES = [
    ("1+1=", 128),
    ("The first ten prime numbers are", 128),
    ("中国的首都是", 128),
    ("The history of artificial intelligence began", 128),
    ("The first ten prime numbers are", 256),
    ("The history of artificial intelligence began", 256),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    spec = importlib.util.spec_from_file_location(
        "decode_check", Path(__file__).with_name("verify_decode_tp2.py")
    )
    assert spec and spec.loader
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)

    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    if len(reference) != 8:
        raise ValueError("reference must contain six cases and two repeats")
    check.run("The capital of France is", 8)
    rows = [check.run(prompt, count) for prompt, count in CASES]
    rows += [check.run(prompt, count) for prompt, count in CASES[-2:]]

    differences = []
    for case, (old, new) in enumerate(zip(reference, rows)):
        pos = next((i for i, (a, b) in enumerate(zip(old["tokens"], new["tokens"]))
                   if a != b), None)
        if pos is not None:
            differences.append({"case": case, "position": pos + 1,
                                "reference": old["tokens"][pos],
                                "candidate": new["tokens"][pos]})
    summary = {
        "candidate_median_tps": statistics.median(row["tps"] for row in rows[:6]),
        "reference_median_tps": statistics.median(row["tps"] for row in reference[:6]),
        "candidate_256_tps": [row["tps"] for row in rows[4:6] + rows[6:8]],
        "first_differences": differences,
        "repeat_exact": rows[4]["tokens"] == rows[6]["tokens"]
                        and rows[5]["tokens"] == rows[7]["tokens"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "rows": rows},
                                      ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if differences or not summary["repeat_exact"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
