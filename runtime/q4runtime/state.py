"""Explicit phase machine for the q4 service lifecycle.

The old flow was `launch -> wait -> hang -> pkill -> relaunch`: no phase
boundary, no deadline, no evidence. Every phase here is named, timed and
recorded, so a stall is attributable to one phase instead of "it hung".
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, FrozenSet, List, Optional


class Phase(str, Enum):
    INIT = "init"
    ENV_CHECK = "env_check"
    HW_CHECK = "hw_check"
    STARTING = "starting"
    WORKER_INIT = "worker_init"
    READY = "ready"
    SERVING = "serving"
    STOPPING = "stopping"
    STOPPED = "stopped"
    FAILED = "failed"


# Seconds. None means no deadline for that phase.
DEFAULT_TIMEOUTS: Dict[Phase, Optional[float]] = {
    Phase.ENV_CHECK: 60.0,
    Phase.HW_CHECK: 90.0,
    Phase.STARTING: 180.0,
    Phase.WORKER_INIT: 900.0,   # weight load dominates; bounded anyway
    Phase.READY: 120.0,
    Phase.STOPPING: 120.0,
}


ALLOWED: Dict[Phase, FrozenSet[Phase]] = {
    Phase.INIT: frozenset({Phase.ENV_CHECK, Phase.FAILED}),
    Phase.ENV_CHECK: frozenset({Phase.HW_CHECK, Phase.FAILED}),
    Phase.HW_CHECK: frozenset({Phase.STARTING, Phase.FAILED}),
    Phase.STARTING: frozenset({Phase.WORKER_INIT, Phase.FAILED}),
    Phase.WORKER_INIT: frozenset({Phase.READY, Phase.FAILED}),
    Phase.READY: frozenset({Phase.SERVING, Phase.STOPPING, Phase.FAILED}),
    Phase.SERVING: frozenset({Phase.STOPPING, Phase.FAILED}),
    Phase.STOPPING: frozenset({Phase.STOPPED, Phase.FAILED}),
    Phase.STOPPED: frozenset(),
    Phase.FAILED: frozenset({Phase.STOPPING}),
}


class IllegalTransition(RuntimeError):
    """Raised when a caller tries to skip a phase or leave a terminal one."""


@dataclass(frozen=True)
class Transition:
    frm: Phase
    to: Phase
    at: float
    reason: str


@dataclass
class StateMachine:
    phase: Phase = Phase.INIT
    timeouts: Dict[Phase, Optional[float]] = field(
        default_factory=lambda: dict(DEFAULT_TIMEOUTS)
    )
    history: List[Transition] = field(default_factory=list)
    entered_at: float = field(default_factory=time.time)
    _listeners: List[Callable[[Transition], None]] = field(
        default_factory=list, repr=False
    )

    def on_transition(self, cb: Callable[[Transition], None]) -> None:
        self._listeners.append(cb)

    def can(self, to: Phase) -> bool:
        return to in ALLOWED[self.phase]

    def transition(self, to: Phase, reason: str = "") -> Transition:
        if not self.can(to):
            raise IllegalTransition(
                f"{self.phase.value} -> {to.value} is not an allowed edge"
            )
        t = Transition(self.phase, to, time.time(), reason)
        self.phase = to
        self.entered_at = t.at
        self.history.append(t)
        for cb in list(self._listeners):
            cb(t)
        return t

    def fail(self, reason: str) -> Transition:
        return self.transition(Phase.FAILED, reason)

    @property
    def elapsed(self) -> float:
        return time.time() - self.entered_at

    def budget(self) -> Optional[float]:
        return self.timeouts.get(self.phase)

    def deadline_left(self) -> Optional[float]:
        b = self.budget()
        return None if b is None else b - self.elapsed

    def expired(self) -> bool:
        left = self.deadline_left()
        return left is not None and left <= 0.0

    def trail(self) -> str:
        return " -> ".join(
            [self.history[0].frm.value] + [t.to.value for t in self.history]
        ) if self.history else self.phase.value
