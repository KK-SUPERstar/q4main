"""Stage contract, timeout enforcement, checkpointing."""
from __future__ import annotations

import enum
import json
import os
import signal
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


class Status(str, enum.Enum):
    PASS = "pass"
    FAIL = "fail"
    SKIP = "skip"
    ERROR = "error"


class StageTimeout(RuntimeError):
    pass


@dataclass
class StageResult:
    stage: str
    status: Status
    duration_s: float
    detail: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)
    evidence: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        return d


@dataclass
class Context:
    home: Path
    repo: Path
    git_commit: str
    git_branch: str
    py: str
    ops_dir: Path
    model_dir: Path
    port: int
    reports_dir: Path
    state_dir: Path
    evidence_root: Path
    dry: bool = False

    def evidence_dir(self, stage_id: str) -> Path:
        d = self.evidence_root / f"{time.strftime('%Y%m%d-%H%M%S')}-{stage_id}"
        d.mkdir(parents=True, exist_ok=True)
        return d


class Stage:
    """One acceptance gate. Subclasses implement run()."""

    id: str = "G0"
    title: str = ""
    requires_gpu: bool = False
    timeout_s: float = 120.0

    def run(self, ctx: Context) -> StageResult:  # pragma: no cover - abstract
        raise NotImplementedError

    # result helpers keep timing in one place
    def ok(self, t0: float, detail: str = "",
           metrics: Optional[Dict[str, Any]] = None,
           evidence: Optional[str] = None) -> StageResult:
        return StageResult(self.id, Status.PASS, time.time() - t0,
                           detail, metrics or {}, evidence)

    def fail(self, t0: float, detail: str,
             metrics: Optional[Dict[str, Any]] = None,
             evidence: Optional[str] = None) -> StageResult:
        return StageResult(self.id, Status.FAIL, time.time() - t0,
                           detail, metrics or {}, evidence)

    def skip(self, t0: float, reason: str) -> StageResult:
        return StageResult(self.id, Status.SKIP, time.time() - t0, reason)

    def error(self, t0: float, detail: str,
              evidence: Optional[str] = None) -> StageResult:
        return StageResult(self.id, Status.ERROR, time.time() - t0,
                           detail, {}, evidence)


def run_with_timeout(stage: Stage, ctx: Context) -> StageResult:
    """Enforce the stage deadline in the main thread via SIGALRM.

    The alarm interrupts python-level waits. A stage wedged in an
    uninterruptible kernel call still needs an external kill, so the runner
    prints its own pid before each stage.
    """
    t0 = time.time()

    def _handler(signum, frame):
        raise StageTimeout(
            f"{stage.id} exceeded its {stage.timeout_s:.0f}s deadline"
        )

    old = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, float(stage.timeout_s))
    try:
        res = stage.run(ctx)
    except StageTimeout as e:
        res = stage.error(t0, str(e))
    except Exception:
        res = stage.error(t0, traceback.format_exc()[-4000:])
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old)
    if not isinstance(res, StageResult):
        res = stage.error(t0, f"stage returned {type(res)!r}, not StageResult")
    return res


@dataclass
class Checkpoint:
    """Resume state. Invalidated when commit, DTK or python identity changes."""

    path: Path
    data: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> "Checkpoint":
        p = Path(path)
        if p.is_file():
            try:
                return cls(p, json.loads(p.read_text()))
            except (OSError, json.JSONDecodeError):
                pass
        return cls(p, {"fingerprint": {}, "passed": [], "results": {}})

    def fingerprint(self) -> Dict[str, str]:
        return dict(self.data.get("fingerprint") or {})

    def set_fingerprint(self, fp: Dict[str, str]) -> bool:
        """Returns False if the stored fingerprint differs (state is stale)."""
        old = self.fingerprint()
        self.data["fingerprint"] = fp
        if old and old != fp:
            self.data["passed"] = []
            self.data["results"] = {}
            self.save()
            return False
        self.save()
        return True

    def passed(self) -> list:
        return list(self.data.get("passed") or [])

    def is_passed(self, stage_id: str) -> bool:
        return stage_id in self.passed()

    def mark(self, res: StageResult) -> None:
        self.data.setdefault("results", {})[res.stage] = res.to_dict()
        if res.status is Status.PASS:
            passed = self.data.setdefault("passed", [])
            if res.stage not in passed:
                passed.append(res.stage)
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False))
        tmp.replace(self.path)
