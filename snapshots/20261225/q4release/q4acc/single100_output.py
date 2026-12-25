"""Validate just the accepted prefix. Optional independent producer-stream copy."""
import os


def _check(rows, counts, origin):
    if len(rows) != len(counts):
        raise RuntimeError(f"single100: inconsistent batch at {origin}")
    for row, count in zip(rows, counts):
        if type(count) is not int or not 0 <= count <= len(row):
            raise RuntimeError(f"single100: invalid sampled length at {origin}")
        for i, token in enumerate(row[:count]):
            if type(token) is not int or not 0 <= token < 248320:
                raise RuntimeError(f"single100: invalid token at {origin}, position {i}")


def snapshot_result(tokens, counts):
    # Synchronous diagnostic only. Check producer output before copy-stream use.
    if os.environ.get("Q4_TOKEN_AUDIT") != "1":
        return None
    raw = tokens.detach().cpu().tolist()
    sizes = counts.detach().cpu().tolist()
    _check(raw, sizes, "sampler")
    return [row[:size] for row, size in zip(raw, sizes)]


def validate_result(rows, counts, snapshot):
    _check(rows, counts, "copy after valid sampler" if snapshot is not None else "host")
    if snapshot is not None and snapshot != [row[:n] for row, n in zip(rows, counts)]:
        raise RuntimeError("single100: sampler vs asynchronous copy mismatch")
