import os, subprocess, time, tempfile, textwrap, sys

py = sys.executable

def run_script(code, env=None, timeout=30):
    env = dict(os.environ, **(env or {}))
    t = time.monotonic()
    p = subprocess.Popen([py, "-c", code], stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, env=env)
    out, err = p.communicate(timeout=timeout)
    el = time.monotonic() - t
    print(f"rc={p.returncode} elapsed={el:.3f} err={err[:100]!r}")

print("== A: bare kill SIGSEGV, no sleep after ==")
run_script("import os,signal,os; os.kill(os.getpid(),signal.SIGSEGV)")

print("== B: kill SIGSEGV then sleep(5) ==")
run_script("import os,signal,time; os.kill(os.getpid(),signal.SIGSEGV); time.sleep(5)")

print("== C: kill SIGABRT ==")
run_script("import os,signal; os.kill(os.getpid(),signal.SIGABRT)")

print("== D: kill SIGKILL ==")
run_script("import os,signal; os.kill(os.getpid(),signal.SIGKILL)")

print("== E: segv via null deref (ctypes) ==")
run_script("import ctypes; ctypes.cast(0x1, ctypes.POINTER(ctypes.c_int))[0]=1")

print("== F: bare kill SIGSEGV, faulthandler off ==")
run_script("import os,signal; os.kill(os.getpid(),signal.SIGSEGV)",
           {"PYTHONFAULTHANDLER": "0"})
