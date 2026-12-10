import os, sys, subprocess, time, signal, tempfile, json
sys.path.insert(0, "/public/home/ac9nhstknb/q4main")
from acceptance.g0g9.proc_supervisor import run_supervised

WORKER = "/public/home/ac9nhstknb/q4main/acceptance/g0g9/fakes/fake_worker.py"
py = sys.executable

def raw(mode, timeout=30):
    st = tempfile.mktemp(suffix=".json")
    t = time.monotonic()
    p = subprocess.Popen([py, WORKER, "--mode", mode, "--state", st,
                          "--dwell", "0.02"],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        out, err = p.communicate(timeout=timeout)
        el = time.monotonic() - t
        print(f"RAW {mode}: rc={p.returncode} elapsed={el:.3f}")
        print(" stdout:", out[-300:])
        print(" stderr:", err[-600:])
    except subprocess.TimeoutExpired:
        p.kill(); p.communicate()
        print(f"RAW {mode}: TIMEOUT after {timeout}s (killed)")

def supervised(mode):
    d = tempfile.mkdtemp()
    snap = os.path.join(d, "s.json")
    t = time.monotonic()
    info = run_supervised([py, WORKER, "--mode", mode, "--state", snap,
                           "--dwell", "0.02"], "w", d, timeout=10,
                          snapshot_path=snap)
    el = time.monotonic() - t
    print(f"SUP {mode}: elapsed={el:.3f}")
    print(json.dumps(info.as_dict(), ensure_ascii=False, indent=1))

for m in ["sigsegv", "sigterm", "sigkill", "nonzero"]:
    raw(m)
print("--- supervised ---")
for m in ["sigsegv", "sigterm", "sigkill"]:
    supervised(m)
