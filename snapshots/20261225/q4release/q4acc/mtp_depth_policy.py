"""Acceptance-driven MTP draft depth policy (framework-free).

The v0.32 engine fixes the draft count from speculative config and captures
graphs for fixed sizes, so this controller does **not** mutate K mid-request
yet. It closes the decision half of adaptive depth: feed it the accepted
draft length of each verify step and it returns a stable K with hysteresis
and cooldown. The chosen K can seed Q4_MTP_TOKENS / the static batch schedule
between runs; the live proposer hook is documented in SINGLE100.md.

No token math lives here: changing K never rewrites sampled IDs, it only asks
for fewer/more drafts, and greedy target verification stays authoritative.
"""
from __future__ import annotations


class AcceptanceDepthPolicy:
    def __init__(self, k_max=2, k_min=1, *, alpha=0.2, window=16,
                 down_below=0.9, up_above=1.5, cooldown=8, start_k=None):
        if not (0 <= k_min <= k_max <= 3):
            raise ValueError("require 0 <= k_min <= k_max <= 3")
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0,1]")
        self.k_max = k_max
        self.k_min = k_min
        self.alpha = alpha
        self.window = window
        self.down_below = down_below
        self.up_above = up_above
        self.cooldown = cooldown
        self.k = start_k if start_k is not None else k_max
        self.ewma = None
        self.steps = 0
        self.last_change = -10**9
        self.recent = []

    def observe(self, accepted_drafts, proposed_k=None):
        """Record one verify step. ``accepted_drafts`` excludes the target token."""
        try:
            a = int(accepted_drafts)
        except (TypeError, ValueError):
            return self.k
        # Cap by what the engine actually proposed when given; otherwise by
        # the configured maximum. Capping by the *current* decision would hide
        # the headroom signal after a downshift and prevent recovery. Callers
        # should pass proposed_k; periodic K_max probes supply that signal.
        cap = proposed_k if proposed_k is not None else self.k_max
        a = max(0, min(a, max(0, int(cap))))
        self.steps += 1
        self.ewma = a if self.ewma is None else (
            self.alpha * a + (1 - self.alpha) * self.ewma)
        self.recent.append(a)
        if len(self.recent) > self.window:
            self.recent.pop(0)
        if self.steps - self.last_change < self.cooldown:
            return self.k
        # Require a full window before changing so a single rejection burst
        # does not oscillate draft depth.
        if len(self.recent) < self.window:
            return self.k
        mean = sum(self.recent) / len(self.recent)
        if mean < self.down_below and self.k > self.k_min:
            self.k -= 1
            self.last_change = self.steps
            self.recent.clear()
        elif mean > self.up_above and self.k < self.k_max:
            self.k += 1
            self.last_change = self.steps
            self.recent.clear()
        return self.k

    def schedule_json(self, max_batch=1):
        """Static Q4_MTP_BATCH_SCHEDULE intervals for the chosen K."""
        import json
        return json.dumps([[1, max(1, int(max_batch)), self.k]],
                          separators=(",", ":"))


def choose_offline_k(accepted_lengths, k_max=2, **kw):
    """Pick one fixed K from a completed run's per-step accepted lengths."""
    p = AcceptanceDepthPolicy(k_max=k_max, **kw)
    for a in accepted_lengths:
        p.observe(a)
    return p.k
