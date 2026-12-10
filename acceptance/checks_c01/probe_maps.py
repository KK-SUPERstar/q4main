import os, sys, glob

def mapped():
    soc = set()
    for line in open("/proc/self/maps"):
        parts = line.split()
        if len(parts) >= 6 and parts[5].endswith(".so") or (len(parts) >= 6 and ".so." in parts[5]):
            soc.add(parts[5])
    return sorted(soc)

q4sp = os.environ["Q4SP"]
print("== mapped Q4SP .so before import ==")
print("\n".join(p for p in mapped() if q4sp in p))

print("\n== import vllm ==")
try:
    import vllm
    print("vllm", vllm.__version__)
except Exception as e:
    print("vllm import error:", type(e).__name__, e)

after_vllm = set(p for p in mapped() if q4sp in p)
print("Q4SP .so mapped after import vllm (%d):" % len(after_vllm))
for p in sorted(after_vllm):
    print(" ", p.replace(q4sp + "/", ""))

print("\n== import vllm_fl ==")
try:
    import vllm_fl
    print("vllm_fl ok")
except Exception as e:
    print("vllm_fl import error:", type(e).__name__, e)

after_fl = set(p for p in mapped() if q4sp in p)
print("new Q4SP .so after vllm_fl:", sorted(after_fl - after_vllm))

print("\n== import vllm_fl._C ==")
try:
    import vllm_fl._C as c
    print("vllm_fl._C ok", getattr(c, "__file__", "?"))
except Exception as e:
    print("vllm_fl._C error:", type(e).__name__, str(e)[:300])

print("\n== import triton ==")
try:
    import triton
    print("triton", triton.__version__)
except Exception as e:
    print("triton error:", type(e).__name__, str(e)[:200])
