"""Validate the engine's batch-size-dependent speculation schedule."""
import json
import sys


def schedule(budget, value):
    intervals = json.loads(value)
    start = 1
    if not isinstance(intervals, list) or not intervals:
        raise ValueError("expected a list of [first batch size, last batch size, K]")
    for interval in intervals:
        if not isinstance(interval, list) or len(interval) != 3:
            raise ValueError(f"invalid interval {interval}")
        first, last, k = interval
        if (not all(type(i) is int for i in interval) or first != start
                or last < first or not 0 <= k <= budget):
            raise ValueError(f"invalid interval {interval}")
        start = last + 1
    return json.dumps(intervals, separators=(",", ":"))


if __name__ == "__main__":
    print(schedule(int(sys.argv[1]), sys.argv[2]))


def short_direct_allowed(*, enabled, max_total_tokens, output_width):
    """Whether every visible QSA key fits the fixed output width.

    The chronological shortcut enumerates the causal prefix without top-k
    scoring. It is only equivalent when no valid key would be truncated.
    ``max_total_tokens`` must be an upper bound on prompt + generated tokens
    for the whole run (Q4_QSA_SHORT_MAXLEN); the model context alone is too
    conservative at 8192 and keeps the path off for short benchmark turns.
    """
    if not enabled:
        return False
    try:
        budget = int(max_total_tokens)
        width = int(output_width)
    except (TypeError, ValueError):
        return False
    return budget > 0 and width > 0 and budget <= width
