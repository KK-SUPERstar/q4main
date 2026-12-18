"""Q4 runtime NUMA/CPU affinity policy for TP workers (internalized into runtime).

Called from `WorkerProc.__init__` (vLLM runtime worker init, BEFORE GPU context /
weight load / KV cache allocation), where `local_rank` is an authoritative
argument. It is a built-in runtime capability: auto-detect HCU[i] -> NUMA node,
pick that node's cores inside the current cpuset, bind CPU affinity + memory
policy, and verify the result. Pure system tuning: it never changes numerical
computation order, so it cannot affect token-exactness.

Modes / switches:
  Q4_RUNTIME_NUMA=0            disable (for clean A/B baseline; default: enabled)
  Q4_RUNTIME_NUMA_DRYRUN=1     print plan + current state only, do not bind
  Q4_RUNTIME_NUMA_STRICT=1     raise on any bind/verify failure (default: warn only)
  Q4_THREADS_PER_WORKER=<n>    OPTIONAL diagnostic only: cap OMP/MKL/OPENBLAS/
                               TORCH thread pools to n (not default; runJ showed
                               OMP=16 has no net gain and does not reduce the
                               ~99 total worker threads)

Compatibility with vLLM's official `--numa-bind --numa-bind-nodes`:
  if the process is already confined to the target node's CPUs AND its
  memory policy is already bound to exactly that node (numactl wrapper did it),
  we only verify and log `mode=compat-verify`; we NEVER re-bind or stack both.
"""
import ctypes
import glob
import logging
import os
import re
import subprocess
import sys
import threading

log = logging.getLogger("q4_numa")


def _emit(msg):
    print(f"[q4numa] {msg}", file=sys.stderr, flush=True)


def parse_cpu_list(s):
    out = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def allowed_cpus():
    """CPUs this process may run on (cgroup cpuset + current affinity)."""
    cg = None
    for p in (
        "/sys/fs/cgroup/cpuset.cpus.effective",
        "/sys/fs/cgroup/cpuset/cpuset.effective_cpus",
    ):
        try:
            if os.path.exists(p):
                s = open(p).read().strip()
                if s:
                    cg = set(parse_cpu_list(s))
                    break
        except Exception:
            pass
    try:
        aff = set(os.sched_getaffinity(0))
    except Exception:
        aff = cg if cg is not None else set(range(128))
    return sorted(aff & cg) if cg is not None else sorted(aff)


def gpu_numa_nodes():
    """Return [numa_node_for_gpu0, ...] via hy-smi, falling back to KFD sysfs."""
    try:
        out = subprocess.run(
            ["hy-smi", "--showtopo"],
            capture_output=True, text=True, timeout=10,
        ).stdout
        m = {}
        for g, n in re.findall(r"HCU\[(\d+)\][^\n]*?Numa Node\s+(\d+)", out, re.S):
            m[int(g)] = int(n)
        if m:
            return [m[i] for i in sorted(m)]
    except Exception:
        pass
    # KFD sysfs fallback: parse topology nodes, best effort.
    try:
        pairs = []
        for d in sorted(glob.glob("/sys/class/kfd/kfd/topology/nodes/*")):
            props = os.path.join(d, "properties")
            if not os.path.exists(props):
                continue
            txt = open(props).read()
            if "device_id 25376" not in txt:  # Hygon DCU device id
                continue
            for line in txt.splitlines():
                if line.startswith("numa_node"):
                    pairs.append(int(line.split()[-1]))
                    break
        if pairs:
            return pairs
    except Exception:
        pass
    return None


def node_cpus(node):
    p = f"/sys/devices/system/node/node{node}/cpulist"
    try:
        if os.path.exists(p):
            return parse_cpu_list(open(p).read().strip())
    except Exception:
        pass
    return []


def select_cpus(local_rank, world_size, cpus_per_worker=None):
    """Return (cpus, node, source). node=None means topology probe failed."""
    allowed = set(allowed_cpus())
    nodes = gpu_numa_nodes()
    node = None
    source = "kfd-sysfs"
    if nodes and local_rank < len(nodes):
        node = nodes[local_rank]
        source = "hy-smi/kfd"
    cand = sorted(allowed & set(node_cpus(node))) if node is not None else []
    if cpus_per_worker and len(cand) >= cpus_per_worker:
        # Same node shared by >1 rank: disjoint offset by rank.
        off = (local_rank * cpus_per_worker) % (len(cand) - cpus_per_worker + 1)
        return cand[off:off + cpus_per_worker], node, source
    if cand:
        return cand, node, source
    # Fallback: symmetric slice of the allowed set (topology unavailable).
    all_cpus = sorted(allowed)
    per = max(1, len(all_cpus) // max(1, world_size))
    seg = all_cpus[local_rank * per:(local_rank + 1) * per]
    return seg, node, "fallback-slice"


def bind_cpu(cpus):
    try:
        os.sched_setaffinity(0, set(cpus))
        for t in glob.glob("/proc/self/task/*"):
            tid = int(os.path.basename(t))
            try:
                os.sched_setaffinity(tid, set(cpus))
            except Exception:
                pass
        return True
    except Exception as e:
        log.warning("q4numa bind cpu failed: %s", e)
        return False


_LIBNUMA = None


def _get_libnuma():
    global _LIBNUMA
    if _LIBNUMA is None:
        lib = ctypes.CDLL("libnuma.so.1")
        lib.numa_available.argtypes = []
        lib.numa_available.restype = ctypes.c_int
        lib.numa_max_node.argtypes = []
        lib.numa_max_node.restype = ctypes.c_int
        lib.numa_bitmask_alloc.argtypes = [ctypes.c_uint]
        lib.numa_bitmask_alloc.restype = ctypes.c_void_p
        lib.numa_bitmask_clearall.argtypes = [ctypes.c_void_p]
        lib.numa_bitmask_clearall.restype = None
        lib.numa_bitmask_setbit.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        lib.numa_bitmask_setbit.restype = None
        lib.numa_set_membind.argtypes = [ctypes.c_void_p]
        lib.numa_set_membind.restype = None  # void
        lib.numa_get_membind.argtypes = []
        lib.numa_get_membind.restype = ctypes.c_void_p
        lib.numa_bitmask_isbitset.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        lib.numa_bitmask_isbitset.restype = ctypes.c_int
        lib.numa_bitmask_free.argtypes = [ctypes.c_void_p]
        lib.numa_bitmask_free.restype = None
        _LIBNUMA = lib
    return _LIBNUMA


def read_membind_mask():
    try:
        lib = _get_libnuma()
        if lib.numa_available() < 0:
            return None
        cur = lib.numa_get_membind()
        if not cur:
            return None
        try:
            maxnode = lib.numa_max_node() + 1
            mask = 0
            for n in range(maxnode):
                if lib.numa_bitmask_isbitset(cur, n):
                    mask |= 1 << n
            return mask
        finally:
            lib.numa_bitmask_free(cur)
    except Exception:
        return None


def bind_numa_mem(node):
    if node is None:
        return False
    try:
        lib = _get_libnuma()
        if lib.numa_available() < 0:
            return False
        maxnode = lib.numa_max_node() + 1
        if node < 0 or node >= maxnode:
            return False
        bm = lib.numa_bitmask_alloc(maxnode)
        if not bm:
            return False
        try:
            lib.numa_bitmask_clearall(bm)
            lib.numa_bitmask_setbit(bm, node)
            lib.numa_set_membind(bm)  # void，不能判返回值
        finally:
            lib.numa_bitmask_free(bm)
        # 反查：目标节点置位且仅此一位
        cur = lib.numa_get_membind()
        if not cur:
            return False
        try:
            ok = lib.numa_bitmask_isbitset(cur, node) == 1
            for n in range(maxnode):
                if n != node and lib.numa_bitmask_isbitset(cur, n):
                    return False
            return ok
        finally:
            lib.numa_bitmask_free(cur)
    except Exception as e:
        log.warning("q4numa bind numa mem failed: %s", e)
        return False


def numa_maps_summary():
    """Count page-policy tags in /proc/self/numa_maps: bind:<n> / default / other."""
    cnt = {}
    try:
        with open("/proc/self/numa_maps") as f:
            for line in f:
                parts = line.split()
                tag = "default"
                for p in parts[1:]:
                    if p.startswith("bind:") or p == "default":
                        tag = p
                        break
                cnt[tag] = cnt.get(tag, 0) + 1
    except Exception:
        pass
    return cnt


def _current_state():
    try:
        cur_cpus = sorted(os.sched_getaffinity(0))
    except Exception:
        cur_cpus = None
    mask = read_membind_mask()
    return cur_cpus, mask


def _log_verification(local_rank, node, target_cpus, mode, ok_cpu=None, ok_mem=None):
    try:
        status = open("/proc/self/status").read()
        call = re.search(r"Cpus_allowed_list:\s*(.+)", status)
        mall = re.search(r"Mems_allowed_list:\s*(.+)", status)
        cpus_allowed = call.group(1) if call else "?"
        mems_allowed = mall.group(1) if mall else "?"
        cur_cpus, mask = _current_state()
        membind_str = f"0x{mask:x}" if mask is not None else "?"
        verify_ok = False
        if node is not None and cur_cpus is not None and mask is not None:
            verify_ok = (set(cur_cpus) <= set(target_cpus)) and (mask == (1 << node))
        maps = numa_maps_summary()
        msg = (
            f"verify rank={local_rank} node={node} mode={mode} "
            f"target_cpus={target_cpus} cpus_allowed={cpus_allowed} "
            f"mems_allowed={mems_allowed} membind={membind_str} "
            f"verify_ok={verify_ok} threads={threading.active_count()} "
            f"omp={os.environ.get('OMP_NUM_THREADS', '?')} numa_maps={maps}"
        )
        log.info("q4numa %s", msg)
        _emit(msg)
        return verify_ok
    except Exception:
        return False


def apply_worker_runtime_policy(local_rank, world_size=None, cpus_per_worker=None):
    if os.getenv("Q4_RUNTIME_NUMA", "1") == "0":
        return
    world_size = world_size or int(os.environ.get("WORLD_SIZE", "2"))
    dry = os.getenv("Q4_RUNTIME_NUMA_DRYRUN", "0") == "1"
    strict = os.getenv("Q4_RUNTIME_NUMA_STRICT", "0") == "1"
    # 可选诊断开关：只有显式给出才限线程；默认不动线程 env。
    thr_env = os.environ.get("Q4_THREADS_PER_WORKER", "").strip()
    threads_override = int(thr_env) if thr_env.isdigit() and int(thr_env) > 0 else None

    cpus, node, source = select_cpus(local_rank, world_size, cpus_per_worker)
    cur_cpus, cur_mask = _current_state()

    # 兼容检测：官方 --numa-bind-nodes / numactl 已绑好 → 只校验，不重复绑
    already_bound = False
    if node is not None and cur_cpus is not None and cur_mask is not None:
        if set(cur_cpus) <= set(cpus) and cur_mask == (1 << node):
            already_bound = True

    mode = "dryrun" if dry else ("compat-verify" if already_bound else "bind")
    _emit(
        f"plan rank={local_rank}/{world_size} node={node} source={source} "
        f"cpus={cpus} mode={mode} cur_cpus={cur_cpus} cur_membind="
        f"{hex(cur_mask) if cur_mask is not None else None}"
    )
    log.info(
        "q4numa plan rank=%d/%d node=%s source=%s cpus=%s mode=%s",
        local_rank, world_size, node, source, cpus, mode,
    )

    if dry or already_bound:
        ok = _log_verification(local_rank, node, cpus, mode)
        if strict and node is not None and not ok:
            raise RuntimeError(
                f"q4numa verify failed rank={local_rank} node={node} mode={mode}"
            )
        return

    ok_cpu = bind_cpu(cpus)
    ok_mem = bind_numa_mem(node)
    if threads_override:
        # 仅诊断用，默认不带；runJ 已证伪 OMP=16 无净收益且总线程不降。
        os.environ["OMP_NUM_THREADS"] = str(threads_override)
        os.environ["MKL_NUM_THREADS"] = str(threads_override)
        os.environ["OPENBLAS_NUM_THREADS"] = str(threads_override)

    ver_ok = _log_verification(local_rank, node, cpus, mode)

    if strict and not (ok_cpu and ok_mem and ver_ok):
        raise RuntimeError(
            f"q4numa strict binding failed rank={local_rank} node={node} "
            f"cpu={ok_cpu} mem={ok_mem} verify={ver_ok}"
        )
