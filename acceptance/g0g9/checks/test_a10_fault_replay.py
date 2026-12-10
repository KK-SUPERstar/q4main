"""A10 历史故障回放回归：已知故障不得重新出现。

每个用例对应一个历史修复 commit，断言"这个故障再出现就会红"，
而不是"函数能跑完"。

档位：全部为 CPU / 静态 / 仿真覆盖；不申请 GPU/DCU，不加载正式模型权重。
涉及的进程状态均来自伪造的 /proc 形状树或 FakeProc，不 spawn 真机算子。

本模块不持有任何可变的模块级全局状态；跨用例唯一的补丁是
``proc_supervisor._read_cmdline``，由 pytest 的 ``monkeypatch`` fixture 打桩，
在用例结束后自动还原，不留下跨用例污染。

回放台账见 ``acceptance/reports/a10_fault_replay.md``。
"""
from __future__ import annotations

import json
import signal
import time
from pathlib import Path

import pytest

from .. import proc_guard, proc_identity, proc_supervisor
from ..crash_guard import CrashGuard
from ..proc_registry import ProcRecord, Registry
from ..proc_supervisor import SupervisedProcess


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def _write_stat(root: Path, pid: int, state: str, ppid: int = 1,
                starttime: int = 1000, pgid: int | None = None,
                sid: int | None = None) -> None:
    """Write a /proc/<pid>/stat shaped file under the fake root."""
    d = root / str(pid)
    d.mkdir(parents=True, exist_ok=True)
    pgid = pid if pgid is None else pgid
    sid = pid if sid is None else sid
    # comm may contain spaces; split on the last ')' the way the reader does.
    fields = [state, str(ppid), str(pgid), str(sid)] + ["0"] * 15 + [str(starttime)]
    stat = f"({pid}-comm) " + " ".join(fields)
    (d / "stat").write_text(stat)


class _FakeProc:
    """Complete stand-in for subprocess.Popen; never touches a real process.

    Models the Popen public surface the supervisor reads: identity
    (``pid``/``ppid``/``starttime``/``status``/``cmdline``), exit state
    (``returncode``), and the control calls (``poll``/``wait``/``send_signal``/
    ``terminate``/``kill``/``communicate``).

    A field the stand-in does not model raises an explicit ``AttributeError``
    instead of silently reading back as ``None``, so a missing field fails
    loudly here rather than surfacing later as a vague "None has no attribute"
    error. Earlier versions only implemented the fields a single case touched,
    which made the two supervisor paths that read ``proc.pid`` raise
    ``AttributeError: '_FakeProc' object has no attribute 'pid'`` under mixed
    collection; the stand-in now mirrors the real process object instead.
    """

    def __init__(self, poll_rc=None, returncode=None, pid=4321, ppid=1,
                 starttime=1000, status="R", cmdline=(), stdout=None,
                 stderr=None):
        self._poll_rc = poll_rc
        self.returncode = returncode
        self.pid = pid
        self.ppid = ppid
        self.starttime = starttime
        self.status = status
        self.cmdline = list(cmdline)
        self.stdout = stdout
        self.stderr = stderr
        self._signals = []

    # -- Popen control surface --------------------------------------------- #

    def poll(self):
        return self._poll_rc

    def wait(self, timeout=None):
        return self.returncode

    def send_signal(self, sig):
        self._signals.append(sig)

    def terminate(self):
        self.send_signal(signal.SIGTERM)

    def kill(self):
        self.send_signal(signal.SIGKILL)

    def communicate(self, input=None, timeout=None):
        return ("", "")

    def __getattr__(self, name):
        # Double-underscore names are looked up on the type by the runtime;
        # do not intercept those with the strict stand-in contract.
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        raise AttributeError(
            f"_FakeProc does not model attribute {name!r}; extend the "
            f"stand-in explicitly instead of silently returning None.")


# --------------------------------------------------------------------------- #
# 749540f — judge liveness by process state, not /proc presence
# --------------------------------------------------------------------------- #

def test_replay_749540f_liveness_state_not_proc_presence(tmp_path):
    """Zombie/X 进程在 /proc 里仍然可见，但必须判为已死。

    旧实现用 ``os.path.exists('/proc/<pid>')`` 判活，被杀死的子进程在
    被回收前一直留在 /proc 里，于是每次成功的清理都被误报为"仍存活"。
    同时旧的子串匹配把路径里含 "pytest" 的合法子进程误判为受保护，
    sshd 的 ``sshd: user@pts/1`` 末尾冒号又让 basename 匹配不上受保护表。
    """
    root = tmp_path / "proc"
    _write_stat(root, 1001, state="R")  # running
    _write_stat(root, 1002, state="Z")  # zombie: present but dead
    _write_stat(root, 1003, state="X")  # being torn down
    # 1004: no entry at all

    assert proc_guard.alive(1001, proc_root=str(root)) is True
    assert proc_guard.alive(1002, proc_root=str(root)) is False
    assert proc_guard.alive(1003, proc_root=str(root)) is False
    assert proc_guard.alive(1004, proc_root=str(root)) is False

    # 旧子串 bug: worker 的临时状态文件落在 /tmp/pytest-of-<user>/ 下，
    # 子串匹配 "pytest" 会把这个合法子进程误判成受保护、拒绝清理。
    worker_cmd = "python3 worker.py --state /tmp/pytest-of-user/run1/x.json"
    assert proc_guard.is_protected(worker_cmd) is False

    # sshd 把命令行改写成 'sshd: user@pts/1'，末尾冒号必须剥掉再匹配。
    assert proc_guard.is_protected("sshd: user@pts/1") is True

    # harness 自身的 python -m pytest 仍然必须受保护；普通 worker 不保护。
    assert proc_guard.is_protected("python -m pytest acceptance/g0g9/x") is True
    assert proc_guard.is_protected("python3 worker.py") is False


# --------------------------------------------------------------------------- #
# 3469890 — the poller must be able to enforce the deadline, and keep the flag
# --------------------------------------------------------------------------- #

def test_replay_3469890_poller_enforces_timeout_and_keeps_flag():
    """超时必须能从轮询路径触发，且超时标记不能在 wait() 间丢失。

    旧实现只在 ``wait()`` 内部检查 deadline；轮询退出的调用者在子进程
    存活期间永远到不了 wait()，挂死的 worker 就能活过 timeout。修复后
    ``ensure_timeout()`` 非阻塞地检查并终止子进程，``_timed_out`` 标记
    跨 wait() 保留，退出仍归因为 supervisor:timeout。
    """
    sp = SupervisedProcess.__new__(SupervisedProcess)
    sp.timeout = 2.0
    sp.started_at = time.monotonic()
    sp._timed_out = False
    sp.proc = _FakeProc(poll_rc=None, returncode=None)
    terminated = []
    sp.terminate_group = lambda grace=None: terminated.append(True)  # type: ignore

    # 截止时间未到：不能终止，也不能误标超时。
    assert sp.ensure_timeout() is False
    assert sp._timed_out is False
    assert terminated == []

    # 截止时间已过、子进程仍在：必须外部触发超时并终止整组。
    sp.started_at = time.monotonic() - 10.0
    assert sp.ensure_timeout() is True
    assert sp._timed_out is True
    assert terminated == [True]


def test_replay_3469890_handler_exit_still_names_the_signal(tmp_path):
    """装了 SIGTERM 处理器的子进程以 128+n 退出，信号不能丢失。

    旧实现只看 returncode，handler 退出（143）丢掉了"被信号 15 杀掉"
    这一事实。修复后从快照里读 exit_signal，回填 signal_no 并标记
    exited_via_handler。
    """
    snapshot = tmp_path / "worker.snapshot.json"
    snapshot.write_text(json.dumps({
        "current_stage": "G3",
        "failure": "simulated",
        "reason": "signal",
        "exit_signal": 15,
    }))

    sp = SupervisedProcess.__new__(SupervisedProcess)
    sp.role = "w"
    sp.timeout = None
    sp.snapshot_path = str(snapshot)
    sp.proc = _FakeProc(poll_rc=143, returncode=143)
    sp.started_at = time.monotonic()
    sp._threads = []
    sp._timed_out = False
    sp.registry = None
    sp.stdout_path = str(tmp_path / "w.out")
    sp.stderr_path = str(tmp_path / "w.err")

    info = sp.wait()

    assert info.signal_no == 15
    assert info.exited_via_handler is True
    assert info.notes["snapshot"]["stage"] == "G3"
    assert info.timed_out is False


# --------------------------------------------------------------------------- #
# d4f1182 — only exit phases count as completed stages
# --------------------------------------------------------------------------- #

def test_replay_d4f1182_only_exit_phases_count_completed(tmp_path):
    """失败的阶段不能同时算"已完成"。

    旧 summary() 把"有耗时"的阶段也算完成，一个抛异常的阶段既出现在
    completed_stages 里、又是失败点，掩盖了真正出问题的那一步。
    只有出现过 exit 事件的阶段才算完成。
    """
    guard = CrashGuard(str(tmp_path / "snap.json"), clock=lambda: 1000.0)

    guard.enter("stage-A")
    guard.fail("stage-A", RuntimeError("boom"), started_at=1000.0)

    summary = guard.summary()
    assert "stage-A" not in summary["completed_stages"]
    assert summary["failed_stage"] == "stage-A"

    guard.enter("stage-B")
    guard.exit("stage-B", started_at=1000.0)

    summary = guard.summary()
    assert "stage-B" in summary["completed_stages"]
    assert "stage-A" not in summary["completed_stages"]


# --------------------------------------------------------------------------- #
# 4e3bbb9 — wait for exec before recording; missing cmdline is gone, not protected
# --------------------------------------------------------------------------- #

def test_replay_4e3bbb9_await_exec_blocks_until_divergence(monkeypatch):
    """注册前必须等到子进程命令行与父进程分叉。

    Popen 在 execve 前返回，此时子进程仍带着父进程的 argv；若在这个
    窗口登记，清理读到的就是过期 argv，把自己的 worker 误判为受保护。
    ``_await_exec`` 必须阻塞到命令行分叉；子进程提前退出则返回 False。
    """
    sp = SupervisedProcess.__new__(SupervisedProcess)

    # 场景 1: 先沿用父命令行，exec 后分叉 -> 等到分叉，返回 True。
    scripted = iter(["pytest-cmd", "pytest-cmd", "worker-cmd"])
    monkeypatch.setattr(proc_supervisor, "_read_cmdline",
                        lambda pid: next(scripted))
    sp.proc = _FakeProc(poll_rc=None, returncode=None)
    assert sp._await_exec(timeout=0.5) is True

    # 场景 2: 子进程提前退出，命令行来不及分叉 -> 返回 False，不硬等。
    scripted2 = iter(["pytest-cmd", "pytest-cmd"])
    monkeypatch.setattr(proc_supervisor, "_read_cmdline",
                        lambda pid: next(scripted2))
    sp.proc = _FakeProc(poll_rc=0, returncode=0)
    assert sp._await_exec(timeout=0.5) is False


def test_replay_4e3bbb9_missing_cmdline_is_gone_not_protected(tmp_path):
    """/proc 里读不到 argv 的记录算 gone，不能算"受保护"而拒绝清理。

    旧实现把读不到命令行的记录塞进 refused（受保护），等于告诉调用者
    "这个进程受保护别动"，即便它其实已经没了。缺失条目归 gone，
    未知可读性归 unknown，都不允许落进 refused。
    """
    registry = Registry()
    registry.records[999999] = ProcRecord(
        pid=999999, pgid=999999, sid=999999, starttime=12345, role="w")

    result = proc_guard.cleanup_owned(registry, dry=True)

    gone_pids = [g["pid"] for g in result["gone"]]
    refused_pids = [r["pid"] for r in result["refused"]]
    plan_pids = [p["pid"] for p in result["plan"]]
    assert 999999 in gone_pids
    assert 999999 not in refused_pids
    assert 999999 not in plan_pids

    # 直接钉死身份判定：缺失条目是 GONE，未读出来才是 UNKNOWN。
    assert proc_identity.verdict(999999, 12345) == proc_identity.GONE
