"""Boot-time glue between opt_registry and the vLLM process.

Two separate things, and conflating them was the old mistake:

  * default policy   - what the registry decides on its own from status,
                       hardware set, preconditions, and per-arch acceptance.
  * operator override - a human saying "not on this box", via
                       Q4_OPT_FORCE_OFF=fid,fid. Always wins, always logged,
                       and never silently re-promoted by a later acceptance.

Nothing here touches torch unless present, so it imports and self-tests on a
machine with no accelerator.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import os
from typing import Dict, List, Optional

from . import opt_registry as R

log = logging.getLogger("q4.opt")

_ENV_OFF = "Q4_OPT_FORCE_OFF"
_ENV_ON = "Q4_OPT_FORCE_ON"
_ENV_ARCH = "Q4_OPT_ARCH"
_ENV_STRICT = "Q4_OPT_STRICT"          # 1 = raise instead of warn on regression


class Boot:
    def __init__(self) -> None:
        self.registry = R.build_default_registry()
        self.cap: Optional[R.Capability] = None
        self.res: Dict[str, R.Resolution] = {}
        self.overrides: Dict[str, str] = {}
        self.warnings: List[str] = []
        self.done = False

    # -- arch -------------------------------------------------------------
    @staticmethod
    def arch() -> Optional[str]:
        a = os.environ.get(_ENV_ARCH)
        if a:
            return a.split(":")[0]
        try:
            import torch  # noqa: F401
            name = torch.cuda.get_device_properties(0).gcnArchName
            return name.split(":")[0]
        except Exception:
            return None

    # -- boot -------------------------------------------------------------
    def run(self) -> Dict[str, R.Resolution]:
        arch = self.arch()
        if not arch:
            self.done = True
            self.warnings.append("no accelerator detected: every optimisation stays off")
            log.info("[opt] no accelerator; all features off")
            return self.res

        self.cap = R.Registry.detect()
        want = os.environ.get(_ENV_ARCH)
        if want and want.split(":")[0] != self.cap.arch:
            # explicit override, for CI and for asking "what would gfx936 do"
            try:
                self.cap = dataclasses.replace(self.cap, arch=want.split(":")[0])
            except Exception:
                self.cap.arch = want.split(":")[0]   # not frozen: mutate
            log.info("[opt] arch overridden to %s by %s", self.cap.arch, _ENV_ARCH)
        self.res = self.registry.resolve(self.cap)
        self._apply_overrides()
        self.warnings.extend(self.registry.warnings)
        self.done = True

        log.info(self.registry.boot_log())
        if self.warnings:
            for w in self.warnings:
                log.warning("[opt] %s", w)
            if os.environ.get(_ENV_STRICT) == "1":
                raise RuntimeError("opt registry regression: " + "; ".join(self.warnings))
        return self.res

    def _apply_overrides(self) -> None:
        for fid in _split(os.environ.get(_ENV_OFF)):
            r = self.res.get(fid)
            if r is None:
                self.warnings.append(f"{fid}: Q4_OPT_FORCE_OFF names an unknown feature")
                continue
            if r.enabled:
                r.enabled, r.backend = False, ""
                r.reason = "operator override: Q4_OPT_FORCE_OFF"
                self.overrides[fid] = "off"
                log.info("[opt] %s forced off by operator", fid)
            else:
                self.overrides[fid] = "off (already off)"

        for fid in _split(os.environ.get(_ENV_ON)):
            f = self.registry.get(fid)
            r = self.res.get(fid)
            if r is None:
                self.warnings.append(f"{fid}: Q4_OPT_FORCE_ON names an unknown feature")
                continue
            if f.status == R.REJECTED:
                self.warnings.append(f"{fid}: refused Q4_OPT_FORCE_ON, status is REJECTED")
                continue
            if f.status == R.EXPERIMENTAL:
                self.warnings.append(f"{fid}: refused Q4_OPT_FORCE_ON, never measured end to end")
                continue
            r.enabled, r.backend = True, f.impl
            r.reason = "operator override: Q4_OPT_FORCE_ON"
            self.overrides[fid] = "on"
            log.info("[opt] %s forced on by operator (status %s)", fid, f.status)

    # -- runtime ----------------------------------------------------------
    def note_call(self, fid: str, n: int = 1) -> None:
        self.registry.note_call(fid, n)

    def effective(self) -> List[str]:
        return [k for k, v in self.res.items() if v.enabled]

    def assert_effective(self) -> List[str]:
        return self.registry.assert_effective(self.effective() or None)

    def status(self) -> dict:
        d = self.registry.status_dict()
        d["arch"] = self.cap.arch if self.cap else None
        d["overrides"] = self.overrides
        d["warnings"] = self.warnings
        return d

    def status_json(self) -> str:
        return json.dumps(self.status(), indent=2, sort_keys=True)


def _split(s: Optional[str]) -> List[str]:
    if not s:
        return []
    return [x.strip() for x in s.replace(";", ",").split(",") if x.strip()]


BOOT = Boot()


def on_boot() -> Dict[str, R.Resolution]:
    return BOOT.run()


def note_call(fid: str, n: int = 1) -> None:
    BOOT.note_call(fid, n)


def status_json() -> str:
    return BOOT.status_json()
