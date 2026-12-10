import os, subprocess, time, tempfile

WORKER = "/public/home/ac9nhstknb/q4main/acceptance/g0g9/fakes/fake_worker.py"
py = os.sys.executable

def run(mode, env_extra=None, timeout=30):
    st = tempfile.mktemp(suffix=".json")
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    t = time.monotonic()
    p = subprocess.Popen([py, WORKER, "--mode", mode, "--state", st,
                          "--dwell", "0.02"],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, env=env)
    out, err = p.communicate(timeout=timeout)
    el = time.monotonic() - t
    print(f"rc={p.returncode} elapsed={el:.3f} stderr_head={err[:120]!r}")
    return el

print("== default env x5 ==")
for _ in range(5):
    run("sigsegv")

print("== faulthandler disabled ==")
for _ in range(3):
    run("sigsegv", {"PYTHONFAULTHANDLER": "0"})

print("== core_pattern / ulimit ==")
print(subprocess.run(["bash", "-c", "cat /proc/sys/kernel/core_pattern; ulimit -c"],
                    capture_output=True, text=True).stdout)
