"""MTP K=2 candidate-state / deferred-commit / rollback protocol (CPU tested).

Production contract
-------------------
* committed state slots are immutable while a verify step is in flight;
* verify rows t=0..K write only candidate scratch slots;
* acceptance is decided by the target model, then every GDN layer stages the
  selected candidate (accepted-1) as the next committed state; QSA KV pages are
  addressed by absolute position and are never rolled back, only the logical
  cursor is deferred;
* the transaction becomes visible only at finalize_commit(); any mismatch or
  abort before finalize leaves committed slots and cursor untouched;
* no per-layer partial commit is observable: commit is all-layer atomic at the
  host protocol boundary and device copies finish before the new epoch is used.

GPU copy/fencing kernels are validated separately (PENDING_GPU).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence

MAX_MTP_K = 2
MAX_VERIFY_TOKENS = MAX_MTP_K + 1  # target verifies draft K + 1 positions


class MtpPhase(str, Enum):
    IDLE = "idle"
    VERIFYING = "verifying"
    STAGED = "staged"
    COMMITTED = "committed"
    ROLLED_BACK = "rolled_back"


class MtpProtocolError(RuntimeError):
    pass


@dataclass
class LayerState:
    name: str
    committed_pos: int = 0
    committed_slot: int = 0
    candidate_slots: tuple[int, ...] = (1, 2, 3)
    pending_pos: int | None = None
    pending_slot: int | None = None


@dataclass
class MtpTransaction:
    request_id: int
    base_pos: int
    verify_len: int
    candidate_slots: dict[str, int]
    accepted: int | None = None
    token_ids: tuple[int, ...] = ()


class MtpStateManager:
    """One request's MTP state across all GDN layers.

    Slot 0 is the committed slot; slots 1..3 hold states after t+1 candidate
    tokens.  A verify of ``verify_len`` tokens (2..MAX_VERIFY_TOKENS) writes
    scratch slots; target acceptance ``accepted`` in 1..verify_len selects the
    candidate at index accepted-1.
    """

    def __init__(self, layer_names: Sequence[str], max_k: int = MAX_MTP_K):
        if not layer_names:
            raise ValueError("at least one GDN layer required")
        if not 0 <= max_k <= MAX_MTP_K:
            raise ValueError(f"max_k must be 0..{MAX_MTP_K}")
        self.max_k = max_k
        self.layers = {n: LayerState(n) for n in layer_names}
        self.phase = MtpPhase.IDLE
        self.epoch = 0
        self.tx: MtpTransaction | None = None
        self.history: list[tuple[str, int, int | None]] = []

    # -- verify phase -------------------------------------------------
    def begin_verify(self, request_id: int, base_pos: int,
                     token_ids: Sequence[int]) -> MtpTransaction:
        if self.phase in (MtpPhase.VERIFYING, MtpPhase.STAGED):
            raise MtpProtocolError(f"begin_verify while phase={self.phase.value}")
        verify_len = len(token_ids)
        if not 1 <= verify_len <= self.max_k + 1:
            raise MtpProtocolError(
                f"verify_len={verify_len} outside 1..{self.max_k + 1}")
        if base_pos < 0:
            raise MtpProtocolError("negative base position")
        for name, ls in self.layers.items():
            if ls.committed_pos != base_pos:
                raise MtpProtocolError(
                    f"layer {name} committed_pos={ls.committed_pos} != base_pos={base_pos}")
            if len(ls.candidate_slots) < verify_len:
                raise MtpProtocolError(f"layer {name} lacks candidate slots")
        tx = MtpTransaction(
            request_id=request_id, base_pos=base_pos, verify_len=verify_len,
            candidate_slots={n: self.layers[n].candidate_slots[verify_len - 1]
                             for n in self.layers},
            token_ids=tuple(token_ids),
        )
        self.tx = tx
        self.phase = MtpPhase.VERIFYING
        self.epoch += 1
        return tx

    # -- target verdict / deferred commit ------------------------------
    def stage_commit(self, accepted: int, token_ids: Sequence[int]) -> None:
        """Stage the target-verified prefix; committed slots remain untouched."""
        if self.phase is not MtpPhase.VERIFYING or self.tx is None:
            raise MtpProtocolError(f"stage_commit requires VERIFYING, got {self.phase.value}")
        if not 1 <= accepted <= self.tx.verify_len:
            raise MtpProtocolError(
                f"accepted={accepted} outside 1..{self.tx.verify_len}")
        if len(token_ids) != accepted:
            raise MtpProtocolError(
                f"accepted token_ids len={len(token_ids)} != accepted={accepted}")
        # token ids must be exactly the candidate prefix that was verified;
        # this catches index/layout bugs before any state becomes committed.
        if tuple(self.tx.token_ids[:accepted]) != tuple(token_ids):
            raise MtpProtocolError("verified token ids do not match candidate prefix")
        for name, ls in self.layers.items():
            if ls.pending_pos is not None:
                raise MtpProtocolError(f"layer {name} already has a staged candidate")
            ls.pending_pos = self.tx.base_pos + accepted
            ls.pending_slot = ls.candidate_slots[accepted - 1]
        self.tx.accepted = accepted
        self.phase = MtpPhase.STAGED
        self.history.append(("stage", accepted, self.tx.base_pos + accepted))

    def finalize_commit(self) -> MtpTransaction:
        """Make the staged state visible after device copies/fences complete."""
        if self.phase is not MtpPhase.STAGED or self.tx is None:
            raise MtpProtocolError(f"finalize_commit requires STAGED, got {self.phase.value}")
        assert self.tx.accepted is not None
        for ls in self.layers.values():
            assert ls.pending_pos is not None and ls.pending_slot is not None
            ls.committed_pos = ls.pending_pos
            ls.committed_slot = ls.pending_slot
            ls.pending_pos = None
            ls.pending_slot = None
        done = self.tx
        self.phase = MtpPhase.COMMITTED
        self.history.append(("commit", done.accepted or 0, done.base_pos + (done.accepted or 0)))
        return done

    def rollback(self, reason: str = "") -> None:
        """Reject candidates or undo staged state; committed state stays intact."""
        if self.phase not in (MtpPhase.VERIFYING, MtpPhase.STAGED):
            raise MtpProtocolError(f"rollback requires active tx, got {self.phase.value}")
        for ls in self.layers.values():
            ls.pending_pos = None
            ls.pending_slot = None
        base = self.tx.base_pos if self.tx else None
        self.history.append(("rollback", 0, base))
        self.phase = MtpPhase.ROLLED_BACK

    def end_step(self) -> None:
        """Finish a committed or rolled-back transaction and return to IDLE."""
        if self.phase not in (MtpPhase.COMMITTED, MtpPhase.ROLLED_BACK):
            raise MtpProtocolError(f"end_step requires final state, got {self.phase.value}")
        self.tx = None
        self.phase = MtpPhase.IDLE

    # -- inspection ----------------------------------------------------
    def committed_position(self) -> int:
        positions = {ls.committed_pos for ls in self.layers.values()}
        if len(positions) != 1:
            raise MtpProtocolError(f"layer committed positions diverged: {positions}")
        return next(iter(positions))

    def snapshot(self) -> dict[str, tuple[int, int]]:
        return {n: (ls.committed_pos, ls.committed_slot) for n, ls in self.layers.items()}
