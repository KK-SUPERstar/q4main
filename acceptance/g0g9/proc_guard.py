"""Task-scoped process cleanup built on the ownership registry.

Ownership is proven, not pattern-matched. A process is signalled only when the
registry holds a record for that pid and the kernel still reports the same start
time for it, which is what rules out a reused pid. Signalling the process group
additionally requires that the group's current leader is that same validated
record, so a recycled pgid cannot redirect the signal elsewhere.

No pattern sweep is performed by default. Marker scanning still exists for the
case where a previous run left no registry behind, but it is opt-in, it never
returns the caller's own ancestry, and it refuses anything on the protected
list — the acceptance runner, pytest, and the agent runtime among them.
"""
from __future__ import annotations

import os
import signal
import time

try:  # imported as part of the package
    from . import proc_identity
except ImportError:  # imported as a bare module by a script
    from acceptance.g0g9 import proc_identity

# Strings that mark a process as part of this task. The acceptance runner is
# deliberately absent: it spawns the probe, and killing it destroys the report.
TASK_MARKERS = (
    "acceptance/g0g9",
    "model_probe.py",
    "enginecore_probe.py",
    "worker_probe.py",
    "vllm.entrypoints.openai.api_server",
    "VLLM::EngineCore",
    "VLLM::Worker",
    "fake_worker.py",
    "fake_enginecore.py",
)

# Executables that must never be signalled by this task. Used by the
# marker-fallback path, and by cleanup for system daemons only - see
# HARD_PROTECTED_EXE for why the rest of this list cannot decide a kill.
PROTECTED_EXE = {
    "pytest", "run_acceptance.sh", "sshd", "systemd", "init",
    "bash", "sh", "zsh", "dash", "pwsh", "powershell",
}

# For a process whose identity is already proven by (pid, starttime), argv is a
# label, not evidence. Refusing on argv alone would leave a worker that happens
# to be wrapped in `bash -c` running forever, which is exactly the leak this
# module exists to prevent. Only system daemons - which no sane registry names -
# are refused on argv; the harness itself is refused because it is an ancestor.
HARD_PROTECTED_EXE = {"sshd", "systemd", "init"}

# `python -m <module>` invocations that belong to the harness, not to a worker.
PROTECTED_MODULES = {"pytest", "doubao", "pip", "uv"}

# Substrings that identify the agent runtime wherever it is installed.
PROTECTED_PATH_HINTS = ("doubao", "agent_mode", "/mcp/")


def _cmdline(pid, proc_root="/proc"):
    try:
        with open(f"{proc_root}/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode("utf-8", "replace").strip()
    except OSError:
        return ""


def _uid(pid, proc_root="/proc"):
    try:
        with open(f"{proc_root}/{pid}/status") as f:
            for line in f:
                if line.startswith("Uid:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return None


def _pgid(pid):
    try:
        return os.getpgid(pid)
    except OSError:
        return None


def proc_state(pid, proc_root="/proc"):
    """The single-letter process state from /proc/<pid>/stat, or None."""
    try:
        with open(f"{proc_root}/{pid}/stat", "rb") as f:
            raw = f.read()
    except OSError:
        return None
    try:
        # comm may contain spaces and parentheses, so split on the last ')'.
        return raw.rsplit(b")", 1)[1].split()[0].decode("ascii", "replace")
    except (IndexError, UnicodeDecodeError):
        return None


def alive(pid, proc_root="/proc"):
    """Alive means runnable, not merely present in /proc.

    A killed child stays visible as a zombie until its parent reaps it. Judging
    liveness by os.path.exists() therefore reported every successfully killed
    process as still alive, which made cleanup look like it had failed.
    """
    state = proc_state(pid, proc_root)
    return state is not None and state != "Z" and state != "X"


# Alias so the default argument below can say "the module's own liveness test"
# without the parameter name shadowing it.
proc_alive = alive


def ancestors(proc_root="/proc"):
    """pids from here up to init. Never a target, always an exclusion."""
    chain, cur = set(), os.getpid()
    while cur and cur > 1:
        chain.add(cur)
        try:
            with open(f"{proc_root}/{cur}/stat") as f:
                fields = f.read().rsplit(")", 1)[1].split()
            cur = int(fields[1])
        except (OSError, IndexError, ValueError):
            break
    return chain


def is_protected(cmd, extra=()):
    """True for the harness and the runner, judged by argv[0], not by substring.

    Matching anywhere in the string is wrong: a worker's temp state file lives
    under /tmp/pytest-of-<user>/, so a substring test on "pytest" classified
    every legitimate child as protected and cleanup silently did nothing.

    An empty argv is not protection. Zombies and kernel threads have none, and
    neither proves the pid belongs to the harness - ownership is decided by
    (pid, starttime). Reading an empty line as "protected" quietly exempted
    whatever it pointed at.
    """
    tokens = cmd.split()
    if not tokens:
        return False
    exe = os.path.basename(tokens[0]).rstrip(":")
    if exe in PROTECTED_EXE:
        return True
    if any(k in tokens[0] for k in PROTECTED_PATH_HINTS):
        return True
    if exe.startswith("python"):
        if "-m" in tokens:
            i = tokens.index("-m")
            if i + 1 < len(tokens) and tokens[i + 1].split(".")[0] in PROTECTED_MODULES:
                return True
        for t in tokens[:2]:
            if any(k in t for k in PROTECTED_PATH_HINTS):
                return True
    return any(m in cmd for m in extra)


def is_protected_hint(cmd):
    """True when the command line merely mentions a protected name."""
    lowered = cmd.lower()
    return any(m in lowered for m in
               tuple(PROTECTED_EXE) + tuple(PROTECTED_PATH_HINTS))


def find_task_procs(markers=TASK_MARKERS, proc_root="/proc", uid=None,
                    exclude=(), protected_only=False):
    """Candidate scan. Not authoritative: callers must still validate."""
    if uid is None:
        uid = os.getuid()
    skip = set(exclude or ())
    found = []
    for entry in os.listdir(proc_root):
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == os.getpid() or pid in skip:
            continue
        cmd = _cmdline(pid, proc_root)
        if not cmd or not any(m in cmd for m in markers):
            continue
        if is_protected(cmd):
            continue
        if _uid(pid, proc_root) != uid:
            continue
        found.append({"pid": pid, "pgid": _pgid(pid), "cmd": cmd[:300], "uid": uid})
    return found


def kill_pids(pids, grace=10.0, sleep=time.sleep, alive=proc_alive):
    """SIGTERM, wait for grace, then SIGKILL. Individual pids only."""
    pids = sorted({int(p) for p in pids})
    report = {"termed": [], "killed": [], "gone": [], "errors": [], "still_alive": []}
    for p in pids:
        if not alive(p):
            report["gone"].append(p)
            continue
        try:
            os.kill(p, signal.SIGTERM)
            report["termed"].append(p)
        except OSError as e:
            report["errors"].append({"pid": p, "signal": "TERM", "error": str(e)})

    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        if not any(alive(p) for p in report["termed"]):
            break
        sleep(0.5)

    for p in report["termed"]:
        if not alive(p):
            continue
        try:
            os.kill(p, signal.SIGKILL)
            report["killed"].append(p)
        except OSError as e:
            report["errors"].append({"pid": p, "signal": "KILL", "error": str(e)})

    report["still_alive"] = [p for p in pids if alive(p)]
    return report


def cleanup_owned(registry, grace=10.0, sleep=None, dry=False,
                  alive=proc_alive):
    """Stop exactly the registered, still-validated processes of this task.

    Ownership is (pid, starttime); the command line is only a label. Three
    outcomes used to be collapsed into "gone" and are now separate, because
    each needs a different action:

    * `gone`    - /proc has no entry, or the pid belongs to someone else now.
    * `zombie`  - same process, already dead, waiting for its parent: nothing
                  to signal, and it is collected here when it is our own child.
    * `unknown` - the identity could not be read at all. Not evidence that the
                  process left, so it is reported and left untouched.

    An empty argv is no longer "protected" and no longer "gone". A worker that
    still has to die cannot be exempted just because its argv is unreadable.

    Every signal re-reads the identity immediately before it is sent, and takes
    the subtree only when the group leader is still that same record.
    """
    import time as _time
    if sleep is None:
        sleep = _time.sleep

    plan, refused, gone, zombies, unknown = [], [], [], [], []
    protected_pids = ancestors()
    # Every record is accounted for, not just the ones that still validate:
    # `registry.owned()` drops a reused pid silently, and "we checked and it is
    # a stranger now" is a different fact from "there was nothing to check".
    for rec in list(registry.records.values()):
        v = proc_identity.verdict(rec.pid, rec.starttime)
        if v == proc_identity.ZOMBIE:
            zombies.append({"pid": rec.pid, "role": rec.role,
                            "reaped": proc_identity.reap(rec.pid)})
            continue
        if v == proc_identity.UNKNOWN:
            unknown.append({"pid": rec.pid, "role": rec.role,
                            "reason": "identity unreadable"})
            continue
        if v != proc_identity.SAME:
            gone.append({"pid": rec.pid, "role": rec.role, "reason": v})
            continue
        cmd = _cmdline(rec.pid)
        if rec.pid in protected_pids:
            refused.append({"pid": rec.pid, "role": rec.role,
                            "reason": "protected", "detail": "ancestor of the runner"})
            continue
        exe = os.path.basename(cmd.split()[0]).rstrip(":") if cmd.split() else ""
        if exe in HARD_PROTECTED_EXE:
            refused.append({"pid": rec.pid, "role": rec.role,
                            "reason": "protected", "detail": "system daemon"})
            continue
        plan.append({"pid": rec.pid, "pgid": rec.pgid, "role": rec.role,
                     "starttime": rec.starttime,
                     "cmd": (cmd or "<empty argv>")[:200]})

    result = {"plan": plan, "refused": refused, "gone": gone,
              "zombie": zombies, "unknown": unknown, "dry": dry,
              "signalled": [], "errors": [], "still_alive": []}
    if dry:
        return result

    def _stop(item, sig, via_suffix=""):
        pid, pgid, st = item["pid"], item["pgid"], item["starttime"]
        sent, how, err = proc_identity.group_signal_same(pid, st, pgid, sig)
        if not sent:
            sent, how, err = proc_identity.signal_same(pid, st, sig)
        if sent:
            result["signalled"].append({"pid": pid, "via": f"{how}{via_suffix}",
                                        "sig": int(sig)})
        elif err:
            result["errors"].append({"pid": pid, "signal": int(sig), "error": err})
        return sent

    for item in plan:
        _stop(item, signal.SIGTERM)

    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        if not any(proc_identity.same(i["pid"], i["starttime"]) for i in plan):
            break
        sleep(0.3)

    for item in plan:
        if not proc_identity.same(item["pid"], item["starttime"]):
            continue
        _stop(item, signal.SIGKILL, via_suffix="-escalated")

    result["still_alive"] = [i["pid"] for i in plan
                             if proc_identity.same(i["pid"], i["starttime"])]
    return result


def cleanup_task(registry=None, markers=TASK_MARKERS, dry=False, grace=10.0,
                 sleep=None, allow_marker_fallback=False, exclude=(),
                 finder=None, killer=None):
    """Clear this task's leftovers.

    With a registry, only registered and re-validated processes are touched.
    Without one, nothing happens unless `allow_marker_fallback` is set, and even
    then the caller's ancestry and the protected list are excluded.
    """
    if registry is not None:
        return {"mode": "registry",
                "result": cleanup_owned(registry, grace=grace, sleep=sleep, dry=dry)}

    if not allow_marker_fallback:
        return {"mode": "disabled",
                "reason": "no registry; marker fallback not permitted",
                "result": None}

    import time as _time
    if finder is None:
        finder = find_task_procs
    if killer is None:
        killer = kill_pids
    if sleep is None:
        sleep = _time.sleep
    skip = set(exclude) | ancestors()
    targets = finder(markers=markers, exclude=skip)
    out = {"mode": "marker-fallback", "found": targets, "dry": dry, "killed": None}
    if not dry and targets:
        out["killed"] = killer([t["pid"] for t in targets], grace=grace, sleep=sleep)
    return out


def wait_vram_released(free_reader, required_gib, timeout=60.0,
                       interval=2.0, sleep=time.sleep, clock=time.monotonic):
    """Poll until every card reports at least required_gib free.

    The clock is read once per iteration. Sampling it twice made the reporter
    consume an extra tick, which matters when the clock is injected.
    """
    start = clock()
    last = None
    while True:
        elapsed = clock() - start
        if elapsed >= timeout:
            return False, last, round(elapsed, 1)
        last = free_reader()
        if last and all(f >= required_gib for f in last):
            return True, last, round(elapsed, 1)
        sleep(interval)
