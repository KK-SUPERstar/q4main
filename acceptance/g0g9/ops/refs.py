"""CPU reference implementations of the four native operators.

Transcribed from the kernel sources, not from intuition:

  gemv   : W[N,K] f16, x[K] f16  ->  y[N] f32      (y = W x)
  moe    : W[E,N,K] f16, X[E,M,K] f16 -> Y[E,M,N] f32
  conv1d : x[T,C] f16, w[C,K] f16, b[C] f16 -> y[T,C] f16
           y[t,c] = b[c] + sum_k w[c,k] * x[t-(K-1)+k, c]   (ts < 0 skipped)
  decode : S[Hv,D,D] f32, q/k[Hk,D], v[Hv,D], beta[Hv], g[Hv]
           decay = exp(g[h]); Sh = S[h]*decay
           kv[j] = sum_i Sh[i,j] k[i]        (i.e. Sh^T k)
           dd    = (v[h] - kv) * beta[h]
           Sh    = Sh + outer(k, dd)
           o[h]  = Sh^T q
           S updated IN PLACE; q and k are indexed by hk, the rest by h.

Pure numpy so it runs and is testable without any accelerator.
"""
from __future__ import annotations

import numpy as np


def ref_gemv(W: np.ndarray, x: np.ndarray) -> np.ndarray:
    return W.astype(np.float32) @ x.astype(np.float32)


def ref_moe(W: np.ndarray, X: np.ndarray) -> np.ndarray:
    """W[E,N,K] and X[E,M,K] -> Y[E,M,N]."""
    return np.einsum("enk,emk->emn",
                     W.astype(np.float32), X.astype(np.float32))


def ref_conv1d(x: np.ndarray, w: np.ndarray, b: np.ndarray,
               K: int) -> np.ndarray:
    """Causal depthwise conv with zero padding on the left.

    Returns float32 of what the kernel writes, i.e. after the f16 store
    rounding the kernel performs.
    """
    T, C = x.shape
    xf = x.astype(np.float32)
    wf = w.astype(np.float32)
    bf = b.astype(np.float32)
    y = np.zeros((T, C), np.float32)
    for t in range(T):
        acc = bf.copy()
        for kk in range(K):
            ts = t - (K - 1) + kk
            if ts < 0:
                continue
            acc += wf[:, kk] * xf[ts]
        y[t] = acc
    return y.astype(np.float16).astype(np.float32)


def ref_gdn_decode(S: np.ndarray, q: np.ndarray, k: np.ndarray,
                   v: np.ndarray, beta: np.ndarray, g: np.ndarray,
                   Hv: int, Hk: int, D: int):
    """Returns (S_new, o). Does not mutate the input S."""
    S = S.astype(np.float32).copy()
    o = np.zeros((Hv, D), np.float32)
    qf = q.astype(np.float32)
    kf = k.astype(np.float32)
    vf = v.astype(np.float32)
    for h in range(Hv):
        hk = h if Hk == Hv else (h * Hk // Hv)
        decay = np.exp(float(g[h]))
        bt = float(beta[h])
        Sh = S[h] * decay
        kv = Sh.T @ kf[hk]
        dd = (vf[h] - kv) * bt
        Sh = Sh + np.outer(kf[hk], dd)
        S[h] = Sh
        o[h] = Sh.T @ qf[hk]
    return S, o


def rel_err(ref: np.ndarray, got: np.ndarray) -> float:
    """Max absolute error relative to the magnitude of the reference."""
    ref = np.asarray(ref, np.float64)
    got = np.asarray(got, np.float64)
    scale = max(float(np.max(np.abs(ref))), 1e-6)
    return float(np.max(np.abs(ref - got)) / scale)
