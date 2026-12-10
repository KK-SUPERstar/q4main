"""B12/B13/PLE independent CPU references for the Qwen4-specific operators.

Scope (see acceptance/reports/engram_mtp_ple_audit.md): BoltOPs already covers
GEMM/GEMV/MoE/GDN/QSA/FA/MLA; this module only covers what BoltOPs does not:

  * Engram  - n-gram hash index + embedding gather (pinned/offloaded table).
  * MTP     - greedy speculative verification: propose N -> verify -> accept prefix,
              plus an acceptance-rate metric.
  * PLE     - gated grouped-norm output + dilated depthwise short convolution.

Every operator below has two implementations written from the maths: a scalar
"naive" recurrence and a vectorised one. They are transcribed from the official
vLLM sources (cited per function), not from the HIP kernel, so a shared mistake
between kernel and reference is not the default outcome.

Evidence locations (production repo, HEAD 05dcde6):
  * ngram_embedding.py:44-139  splitmix64 / prime sizes / multiplier / vocab layout
  * ple_ops.py:65-113          n-gram hash: XOR over suffix, mod per head, offset
  * ple_ops.py:213-235         PLE gate: grouped RMSNorm, sign*sqrt(|d|), sigmoid
  * ple_ops.py:411-441         dilated depthwise conv tap + SiLU + residual
  * ple_ops.py:475-488         decode state shift/append
  * t_n5_spec_accept_diff.py:122-140  greedy verify, bonus iff fully accepted
  * ngram_embedding.py:430-444 UVA pinned-host view (the cpu_offload conflict)

Precision contract: the HIP kernels take ``__hip_bfloat16`` in and accumulate in
fp32. References compute in fp64/fp32; tests round the low-precision path and
compare against the exact answer with a tolerance derived from the BF16 epsilon.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

BF16_EPS = 2.0 ** -8
FP64 = np.float64


# --------------------------------------------------------------------------- #
# Qwen4 A3B text_config (model_qwen4_exp/config.json:18-117)                   #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Qwen4A3B:
    vocab: int = 248320
    hidden: int = 2048
    experts: int = 256
    top_k: int = 8
    kv_heads: int = 2
    head_dim: int = 256

    ngram_size: int = 3
    heads_per_ngram: int = 8
    ple_embed_dim: int = 2048
    ngram_vocab_base: int = 10_000_000
    split_ngram_parts: int = 128
    pad_divisor: int = 512
    eos_token_id: int = 248044
    ple_conv_kernel: int = 4
    hc_count: int = 4
    seed: int = 1234
    ple_layer_id: int = 0

    @property
    def ngram_context_len(self) -> int:
        return self.ngram_size - 1

    @property
    def ngram_heads(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def ngram_head_dim(self) -> int:
        return self.ple_embed_dim // self.ngram_heads

    @property
    def conv_dilation(self) -> int:
        return self.ngram_size

    @property
    def conv_state_len(self) -> int:
        return (self.ple_conv_kernel - 1) * self.conv_dilation

    @property
    def ple_channels(self) -> int:
        return self.hc_count * self.hidden


CFG = Qwen4A3B()


# --------------------------------------------------------------------------- #
# Engram: hash layout (ngram_embedding_nv.py:44-139)                           #
# --------------------------------------------------------------------------- #
_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PLE_LAYER_PRIME = 10007


def splitmix64(value: int) -> int:
    """Mix an integer into a deterministic unsigned 64-bit value."""
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def is_prime_64(value: int) -> bool:
    """Deterministic Miller-Rabin with the 64-bit witness set."""
    if value < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if value % p == 0:
            return value == p
    exponent = value - 1
    shifts = 0
    while exponent % 2 == 0:
        exponent //= 2
        shifts += 1
    for base in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if base % value == 0:
            continue
        witness = pow(base, exponent, value)
        if witness in (1, value - 1):
            continue
        for _ in range(shifts - 1):
            witness = pow(witness, 2, value)
            if witness == value - 1:
                break
        else:
            return False
    return True


def nth_prime_after(start: int, count: int) -> int:
    """Return the ``count``-th prime strictly greater than ``start``."""
    prime = int(start)
    for _ in range(count):
        candidate = prime + 1
        if candidate <= 2:
            prime = 2
            continue
        if candidate % 2 == 0:
            candidate += 1
        while not is_prime_64(candidate):
            candidate += 2
        prime = candidate
    return prime


def make_multipliers(ngram_size: int, unigram_vocab: int, seed: int,
                     layer_id: int) -> list[int]:
    """Odd 64-bit hash multipliers, one per suffix position."""
    max_multiplier = ((1 << 63) - 1) // unigram_vocab
    half_bound = max(1, max_multiplier // 2)
    base_seed = seed + _PLE_LAYER_PRIME * layer_id
    out: list[int] = []
    for index in range(ngram_size):
        value = base_seed + _SPLITMIX_GAMMA * (index + 1)
        out.append(2 * (splitmix64(value) % half_bound) + 1)
    return out


def make_vocab_layout(vocab_base: int, heads: int, layer_id: int):
    """Per-head bucket sizes (primes) and cumulative offsets; padded total."""
    sizes: list[int] = []
    offsets: list[int] = []
    offset = 0
    for local_head in range(heads):
        global_head = layer_id * heads + local_head
        size = nth_prime_after(vocab_base - 1, global_head + 1)
        sizes.append(size)
        offsets.append(offset)
        offset += size
    padded = ((offset + CFG.pad_divisor - 1) // CFG.pad_divisor) * CFG.pad_divisor
    return sizes, offsets, offset, padded


# --------------------------------------------------------------------------- #
# Engram: n-gram hash index (ple_ops.py:65-113)                                #
# --------------------------------------------------------------------------- #
def _predecessor(ids: np.ndarray, req_start: int, chunk_pos: int, shift: int,
                 ctx: np.ndarray, req: int, ctx_len: int) -> int:
    """Token at ``t-shift``: in-sequence, else the ngram context tail."""
    if chunk_pos >= shift:
        return int(ids[req_start + chunk_pos - shift])
    col = ctx_len - shift + chunk_pos
    if 0 <= col < ctx_len:
        return int(ctx[req, col])
    return 0


def ngram_ids_naive(ids: np.ndarray, qsl: np.ndarray, ctx: np.ndarray,
                    multipliers: list[int], sizes: list[int],
                    offsets: list[int], eos: int, heads_per_ngram: int,
                    ctx_len: int) -> np.ndarray:
    """Scalar transcription: per token, per head, XOR suffix products, mod, +offset.

    Heads with ``ngram_order <= shift`` do not absorb that shift's term
    (ple_ops.py:98). Once an EOS is crossed, older positions become EOS too
    (ple_ops.py:94-95).
    """
    ids = np.asarray(ids).astype(np.int64)
    qsl = np.asarray(qsl).astype(np.int64)
    ctx = np.asarray(ctx).astype(np.int64)
    T = ids.shape[0]
    heads = len(sizes)
    out = np.zeros((T, heads), dtype=np.int64)
    def _i64(x: int) -> int:
        """Wrap to signed int64, matching torch/numpy int64 overflow semantics."""
        x &= _MASK64
        return x - (1 << 64) if x >> 63 else x

    for t in range(T):
        req = int(np.searchsorted(qsl[1:], t, side="right"))
        req_start = int(qsl[req])
        chunk_pos = t - req_start
        current = int(ids[t])
        mixed0 = _i64(current * int(multipliers[0]))
        for g in range(heads):
            ngram_order = g // heads_per_ngram + 2
            mixed = mixed0
            crossed = False
            for shift in range(1, ctx_len + 1):
                cand = _predecessor(ids, req_start, chunk_pos, shift, ctx,
                                    req, ctx_len)
                if crossed:
                    cand = eos
                if cand == eos:
                    crossed = True
                if ngram_order > shift:
                    mixed = _i64(mixed ^ _i64(cand * int(multipliers[shift])))
            rem = mixed % sizes[g]
            if rem < 0:
                rem += sizes[g]
            out[t, g] = rem + offsets[g]
    return out


def ngram_ids_vec(ids: np.ndarray, qsl: np.ndarray, ctx: np.ndarray,
                  multipliers: list[int], sizes: list[int],
                  offsets: list[int], eos: int, heads_per_ngram: int,
                  ctx_len: int) -> np.ndarray:
    """Vectorised form of the same hash; independent code path, same maths."""
    ids = np.asarray(ids).astype(np.int64)
    qsl = np.asarray(qsl).astype(np.int64)
    ctx = np.asarray(ctx).astype(np.int64)
    T = ids.shape[0]
    heads = len(sizes)
    req = np.searchsorted(qsl[1:], np.arange(T), side="right")
    req_start = qsl[req]
    chunk_pos = np.arange(T) - req_start

    mixed = np.broadcast_to(ids[:, None] * np.int64(multipliers[0]), (T, heads)).copy()
    crossed = np.zeros(T, dtype=bool)
    for shift in range(1, ctx_len + 1):
        in_step = chunk_pos >= shift
        step_t = np.where(in_step, np.maximum(req_start + chunk_pos - shift, 0), 0)
        step_tok = ids[step_t]
        ctx_col = ctx_len - shift + chunk_pos
        ctx_tok = np.where((ctx_col >= 0) & (ctx_col < ctx_len),
                            ctx[req, np.clip(ctx_col, 0, ctx_len - 1)], 0)
        cand = np.where(in_step, step_tok, ctx_tok)
        # EOS crossing persists across shifts (ple_ops.py:94-95): once an EOS
        # has been seen, every older predecessor reads EOS.
        cand = np.where(crossed, eos, cand)
        crossed = crossed | (cand == eos)
        order = np.arange(heads) // heads_per_ngram + 2
        absorb = order > shift  # [heads]
        term = cand[:, None] * np.int64(multipliers[shift])
        mixed = np.where(absorb[None, :], mixed ^ term, mixed)

    sizes_a = np.asarray(sizes, dtype=np.int64)
    offs_a = np.asarray(offsets, dtype=np.int64)
    rem = np.mod(mixed, sizes_a[None, :])
    rem = np.where(rem < 0, rem + sizes_a[None, :], rem)
    return rem + offs_a[None, :]


# --------------------------------------------------------------------------- #
# Engram: embedding gather                                                    #
# --------------------------------------------------------------------------- #
def gather_naive(table: np.ndarray, ids: np.ndarray, vocab_start: int = 0,
                 vocab_end: int | None = None) -> np.ndarray:
    """Row-at-a-time gather; out-of-shard rows map to the zero row (ple_ops:394-398)."""
    table = np.asarray(table)
    ids = np.asarray(ids)
    D = table.shape[1]
    end = table.shape[0] if vocab_end is None else vocab_end
    out = np.zeros(ids.shape + (D,), dtype=table.dtype)
    flat = ids.reshape(-1)
    for i, row_id in enumerate(flat):
        row_id = int(row_id)
        if vocab_start <= row_id < end:
            out.reshape(-1, D)[i] = table[row_id - vocab_start]
    return out


def gather_vec(table: np.ndarray, ids: np.ndarray, vocab_start: int = 0,
               vocab_end: int | None = None) -> np.ndarray:
    """Fancy-index gather; same in-range mask as the naive path."""
    table = np.asarray(table)
    ids = np.asarray(ids)
    end = table.shape[0] if vocab_end is None else vocab_end
    local = np.clip(ids - vocab_start, 0, table.shape[0] - 1)
    rows = table[local]
    in_range = (ids >= vocab_start) & (ids < end)
    return rows * in_range[..., None]


def tp_shard_range(rank: int, parts: int, total: int) -> tuple[int, int]:
    """Vocabulary-parallel half-open range owned by one rank (TP2)."""
    bounds = np.array_split(np.arange(total), parts)
    return int(bounds[rank][0]), int(bounds[rank][-1] + 1)


# --------------------------------------------------------------------------- #
# MTP: greedy speculative verification (t_n5_spec_accept_diff.py:122-140)     #
# --------------------------------------------------------------------------- #
def verify_greedy_naive(draft: np.ndarray, cu: np.ndarray, target_argmax: np.ndarray,
                        bonus: np.ndarray, is_greedy: np.ndarray,
                        max_spec_len: int, pad: int = -1) -> np.ndarray:
    """Walk each request's draft against the target argmax; longest prefix match.

    The bonus token is appended ONLY when every draft position was accepted
    (official rejection_greedy_sample_kernel:774-780). On the first mismatch the
    walk stops and no bonus is emitted.
    """
    draft = np.asarray(draft)
    cu = np.asarray(cu)
    target_argmax = np.asarray(target_argmax)
    bonus = np.asarray(bonus)
    B = len(cu)
    out = np.full((B, max_spec_len + 1), pad, dtype=np.int64)
    for r in range(B):
        if is_greedy is not None and not bool(is_greedy[r]):
            continue
        start = 0 if r == 0 else int(cu[r - 1])
        n = int(cu[r]) - start
        rejected = False
        for p in range(n):
            if rejected:
                break
            t = int(target_argmax[start + p])
            out[r, p] = t
            if int(draft[start + p]) != t:
                rejected = True
        if not rejected:
            out[r, n] = int(bonus[r])
    return out


def verify_greedy_vec(draft: np.ndarray, cu: np.ndarray, target_argmax: np.ndarray,
                      bonus: np.ndarray, is_greedy: np.ndarray,
                      max_spec_len: int, pad: int = -1) -> np.ndarray:
    """Vectorised prefix-match; bonus iff the whole draft matched."""
    draft = np.asarray(draft)
    cu = np.asarray(cu)
    target_argmax = np.asarray(target_argmax)
    bonus = np.asarray(bonus)
    B = len(cu)
    out = np.full((B, max_spec_len + 1), pad, dtype=np.int64)
    for r in range(B):
        if is_greedy is not None and not bool(is_greedy[r]):
            continue
        start = 0 if r == 0 else int(cu[r - 1])
        n = int(cu[r]) - start
        prefix = draft[start:start + n] == target_argmax[start:start + n]
        accepted = int(np.argmin(prefix)) if not prefix.all() else n
        # The rejected position still carries the target argmax (greedy
        # recovered token), matching ref_greedy:134-137.
        fill = min(accepted + (accepted < n), n)
        out[r, :fill] = target_argmax[start:start + fill]
        if accepted == n:
            out[r, n] = int(bonus[r])
    return out


def acceptance_stats(draft: np.ndarray, cu: np.ndarray, target_argmax: np.ndarray,
                     is_greedy: np.ndarray | None = None) -> dict:
    """Acceptance-rate metrics, CPU greedy口径.

    * ``accepted_tokens``   draft positions matching the target argmax, summed.
    * ``draft_positions``   total draft positions across the batch.
    * ``acceptance_rate``   accepted_tokens / draft_positions (position-level).
    * ``fully_accepted``    requests whose whole draft matched.
    * ``fully_accepted_fraction``  fully_accepted / B.
    """
    draft = np.asarray(draft)
    cu = np.asarray(cu)
    target_argmax = np.asarray(target_argmax)
    B = len(cu)
    accepted = 0
    fully = 0
    total = 0
    for r in range(B):
        if is_greedy is not None and not bool(is_greedy[r]):
            continue
        start = 0 if r == 0 else int(cu[r - 1])
        n = int(cu[r]) - start
        total += n
        prefix = draft[start:start + n] == target_argmax[start:start + n]
        acc = int(np.argmin(prefix)) if not prefix.all() else n
        accepted += acc
        fully += int(acc == n)
    return {
        "accepted_tokens": accepted,
        "draft_positions": total,
        "acceptance_rate": accepted / total if total else 0.0,
        "fully_accepted": fully,
        "fully_accepted_fraction": fully / B if B else 0.0,
    }


def mtp_accept_prefix(draft: list[int], target: list[int]) -> tuple[int, list[int]]:
    """Legacy single-request greedy accept (acceptance/ops_cpu/reference.py:198).

    Kept as a cross-check: emits one target bonus at the first wrong position.
    This differs from the official vLLM kernel, which only bonuses on a full
    match; the two are documented separately in the report.
    """
    n = 0
    for d, t in zip(draft, target):
        if d != t:
            break
        n += 1
    out = list(target[:n])
    if n < len(target):
        out = out + [target[n]]
    return n, out


# --------------------------------------------------------------------------- #
# PLE: gate (ple_ops.py:213-235)                                              #
# --------------------------------------------------------------------------- #
def _group_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    """Grouped RMSNorm: x * rsqrt(mean(x^2)+eps) * (1+w) (Gemma affine)."""
    xf = x.astype(FP64)
    mean = (xf * xf).mean(axis=-1, keepdims=True)
    return xf * np.sqrt(1.0 / (mean + eps)) * (1.0 + w.astype(FP64))


def ple_gate_naive(key: np.ndarray, value: np.ndarray, hidden: np.ndarray,
                   nk: np.ndarray, nq: np.ndarray, ncw: np.ndarray,
                   eps: float, head: int) -> tuple[np.ndarray, np.ndarray]:
    """Scalar gate: per (token, HC group) normalise, dot, sign*sqrt, sigmoid.

    Returns ``(gated, normed)``. ``gated = g * value``; ``normed`` is the grouped
    RMSNorm of the gated output (fed to the short convolution).
    """
    key = key.astype(FP64)
    value = value.astype(FP64)
    hidden = hidden.astype(FP64)
    nk = nk.astype(FP64)
    nq = nq.astype(FP64)
    ncw = ncw.astype(FP64)
    T, C = hidden.shape
    HC = C // head
    gated = np.zeros((T, C), dtype=FP64)
    normed = np.zeros((T, C), dtype=FP64)
    for t in range(T):
        for s in range(HC):
            sl = slice(s * head, (s + 1) * head)
            kn = _group_norm(key[t, sl], nk[sl], eps)
            qn = _group_norm(hidden[t, sl], nq[sl], eps)
            dot = float(np.dot(kn, qn)) / math.sqrt(head)
            sign = 1.0 if dot > 0 else (-1.0 if dot < 0 else 0.0)
            g = 1.0 / (1.0 + math.exp(-sign * math.sqrt(max(abs(dot), 1e-6))))
            v = value[t, :] if value.shape[1] == head else value[t, sl]
            gated[t, sl] = g * v
            gf = gated[t, sl]
            normed[t, sl] = gf * np.sqrt(1.0 / ((gf * gf).mean() + eps)) * (1 + ncw[sl])
    return gated, normed


def ple_gate_vec(key: np.ndarray, value: np.ndarray, hidden: np.ndarray,
                 nk: np.ndarray, nq: np.ndarray, ncw: np.ndarray,
                 eps: float, head: int) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised gate; same grouped-norm / sigmoid definition."""
    key = key.astype(FP64)
    value = value.astype(FP64)
    hidden = hidden.astype(FP64)
    nk = nk.astype(FP64)
    nq = nq.astype(FP64)
    ncw = ncw.astype(FP64)
    T, C = hidden.shape
    HC = C // head
    kr = key.reshape(T, HC, head)
    qr = hidden.reshape(T, HC, head)
    nkr = nk.reshape(HC, head)
    nqr = nq.reshape(HC, head)
    kn = kr * np.sqrt(1.0 / ((kr * kr).mean(-1, keepdims=True) + eps)) * (1 + nkr)
    qn = qr * np.sqrt(1.0 / ((qr * qr).mean(-1, keepdims=True) + eps)) * (1 + nqr)
    dot = (kn * qn).sum(-1) / math.sqrt(head)
    sign = np.sign(dot)
    g = 1.0 / (1.0 + np.exp(-sign * np.sqrt(np.maximum(np.abs(dot), 1e-6))))
    if value.shape[1] == head:
        vr = value.reshape(T, 1, head)  # single value row broadcast over HC groups
    else:
        vr = value.reshape(T, HC, head)
    gated = (g[..., None] * vr).reshape(T, C)
    gf = gated.reshape(T, HC, head)
    normed = (gf * np.sqrt(1.0 / ((gf * gf).mean(-1, keepdims=True) + eps))
              * (1 + ncw.reshape(HC, head))).reshape(T, C)
    return gated, normed


# --------------------------------------------------------------------------- #
# PLE: dilated depthwise short convolution (ple_ops.py:411-441, 475-488)      #
# --------------------------------------------------------------------------- #
def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def ple_conv_prefill_naive(x: np.ndarray, residual: np.ndarray, w: np.ndarray,
                           dilation: int, state: np.ndarray | None = None,
                           outer_residual: np.ndarray | None = None,
                           eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Causal dilated depthwise conv over a full request; explicit tap loop.

    ``state`` is ``[C, state_len]`` persistent history (zeros if absent).
    Tap at ``h = j + dilation*k``: ``h < state_len`` reads history, otherwise the
    current prefill input. Output = SiLU(acc); residual additions follow the
    eager boundary: residual + conv first, rounded, then outer residual.
    Returns ``(out, new_state)``.
    """
    x = x.astype(FP64)
    residual = residual.astype(FP64)
    w = w.astype(FP64)
    T, C = x.shape
    K = w.shape[1]
    state_len = (K - 1) * dilation
    if state is None:
        state = np.zeros((C, state_len), dtype=FP64)
    state = state.astype(FP64).copy()
    out = np.zeros((T, C), dtype=FP64)
    for j in range(T):
        for c in range(C):
            acc = 0.0
            for k in range(K):
                h = j + dilation * k
                if h <= state_len - 1:
                    tap = state[c, h]
                else:
                    tap = x[h - state_len, c]
                acc += float(w[c, k]) * tap
            conv = silu(np.float64(acc))
            row = residual[j, c] + conv
            if outer_residual is not None:
                row = float(outer_residual[j, c]) + row
            out[j, c] = row
    # writeback: shift history by T, append this block's inputs
    new_state = np.concatenate([state[:, T:], x.T], axis=1)[:, -state_len:]
    return out, new_state


def ple_conv_prefill_vec(x: np.ndarray, residual: np.ndarray, w: np.ndarray,
                         dilation: int, state: np.ndarray | None = None,
                         outer_residual: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised dilated depthwise conv; same tap / SiLU / residual rules."""
    x = x.astype(FP64)
    residual = residual.astype(FP64)
    w = w.astype(FP64)
    T, C = x.shape
    K = w.shape[1]
    state_len = (K - 1) * dilation
    if state is None:
        state = np.zeros((C, state_len), dtype=FP64)
    state = state.astype(FP64).copy()
    acc = np.zeros((T, C), dtype=FP64)
    j = np.arange(T)
    cols = np.arange(C)
    for k in range(K):
        h = j[:, None] + dilation * k
        in_state = h <= state_len - 1
        x_tap = x[np.clip(h[:, 0] - state_len, 0, T - 1)]      # [T, C]
        if state_len > 0:
            state_tap = state.T[np.clip(h[:, 0], 0, state_len - 1)]
            taps = np.where(in_state, state_tap, x_tap)
        else:
            taps = x_tap
        acc += w[:, k][None, :] * taps
    conv = silu(acc)
    out = residual + conv
    if outer_residual is not None:
        out = outer_residual.astype(FP64) + out
    new_state = np.concatenate([state[:, T:], x.T], axis=1)[:, -state_len:]
    return out, new_state


# --------------------------------------------------------------------------- #
# precision helpers (mirror acceptance/ops_cpu/reference.py:253-285)            #
# --------------------------------------------------------------------------- #
def bf16_round(x: np.ndarray) -> np.ndarray:
    """Round fp32 -> bfloat16 by truncating the mantissa to 8 bits, ties even."""
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    rounded = u + 0x7FFF + ((u >> 16) & 1)
    return (rounded & 0xFFFF0000).view(np.float32)


def max_rel(got: np.ndarray, want: np.ndarray) -> float:
    """Largest absolute error normalised by max|want| (format-epsilon bound)."""
    got = np.asarray(got, dtype=FP64)
    want = np.asarray(want, dtype=FP64)
    scale = max(float(np.max(np.abs(want))), 1e-12)
    return float(np.max(np.abs(got - want)) / scale)


def max_abs(got: np.ndarray, want: np.ndarray) -> float:
    got = np.asarray(got, dtype=FP64)
    want = np.asarray(want, dtype=FP64)
    return float(np.max(np.abs(got - want)))
