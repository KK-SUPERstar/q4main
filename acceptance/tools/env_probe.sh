#!/bin/bash
# env_probe.sh - one-shot environment / ABI probe for q4 acceptance.
#
# Self-contained, non-interactive, non-fatal: every missing item is written
# MISSING instead of aborting. Reusable verbatim on the real card node at G0
# for before/after comparison.
#
# Output: KEY=VALUE records grouped by section.
#
# Usage:
#   bash env_probe.sh                      # default Q4 paths
#   Q4DTK=... Q4PY=... bash env_probe.sh   # override paths
#   HOST_GLIBC=2.28 HOST_GLIBCXX=3.4.25 HOST_CXXABI=1.3.11   # baselines

set -u

# ---------- defaults (mirror tools/activate_q4env.sh) ----------
Q4HOME=${Q4HOME:-/public/home/ac9nhstknb}
Q4DTK=${Q4DTK:-/public/software/compiler/dtk-26.04}
Q4PY=${Q4PY:-$Q4HOME/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10}
Q4VENV=${Q4VENV:-$Q4HOME/qwen4_vllm/venv310}
Q4SP=${Q4SP:-$Q4VENV/lib/python3.10/site-packages}
Q4OPS=${Q4OPS:-$Q4HOME/q4main/release/lib_gfx936}
Q4LIBS=${Q4LIBS:-$Q4HOME/.q4lib/lib}
HOST_GLIBC=${HOST_GLIBC:-2.28}
HOST_GLIBCXX=${HOST_GLIBCXX:-3.4.25}
HOST_CXXABI=${HOST_CXXABI:-1.3.11}

say() { echo "$1"; }

echo "### section: host"
say "probe_time=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
say "host=$(hostname 2>/dev/null || echo MISSING)"
say "kernel=$(uname -r 2>/dev/null || echo MISSING)"
if [ -r /etc/os-release ]; then . /etc/os-release; say "os_release=${PRETTY_NAME:-MISSING}"; else say "os_release=MISSING"; fi
say "libc_loader_version=$(ldd --version 2>/dev/null | head -1 || echo MISSING)"
say "gnu_libc_version=$(getconf GNU_LIBC_VERSION 2>/dev/null || echo MISSING)"

host_libstdcxx=""
for l in /usr/lib64/libstdc++.so.6 /usr/lib/x86_64-linux-gnu/libstdc++.so.6; do
  [ -f "$l" ] && host_libstdcxx="$l" && break
done
if [ -n "$host_libstdcxx" ]; then
  say "host_libstdcxx=$host_libstdcxx"
  say "host_glibcxx_max=$(strings "$host_libstdcxx" 2>/dev/null | grep -oE 'GLIBCXX_[0-9.]+' | sort -V | uniq | tail -1)"
  say "host_cxxabi_max=$(strings "$host_libstdcxx" 2>/dev/null | grep -oE 'CXXABI_[0-9.]+' | sort -V | uniq | tail -1)"
else
  say "host_libstdcxx=MISSING"
fi

echo
echo "### section: env"
say "Q4DTK=${Q4DTK}"
say "Q4PY=${Q4PY}"
say "Q4SP=${Q4SP}"
say "Q4OPS=${Q4OPS}"
say "Q4LIBS=${Q4LIBS}"

# ---------- version helpers ----------
# numeric compare: ver_ge A B -> 0 if A >= B (prefix GLIBC_/GLIBCXX_ stripped)
ver_ge() {
  local a="${1#*_}" b="${2#*_}" pa pb ia
  for ia in 1 2 3 4; do
    pa=$(echo "$a" | cut -d. -f"$ia"); pb=$(echo "$b" | cut -d. -f"$ia")
    pa=${pa:-0}; pb=${pb:-0}
    [ "$pa" -gt "$pb" ] && return 0
    [ "$pa" -lt "$pb" ] && return 1
  done
  return 0
}

# required version names for a prefix from Verneed (.gnu.version_r) only.
req_versions() {
  local f="$1" prefix="$2"
  readelf -V "$f" 2>/dev/null \
    | sed -n '/Version needs section/,/^$/p' \
    | grep -oE "${prefix}_[0-9]+(\.[0-9]+)*" | sort -V -u
}

max_ver() {
  local prefix="$1"; shift
  local best="" f v
  for f in "$@"; do
    [ -f "$f" ] || continue
    while read -r v; do
      [ -z "$v" ] && continue
      if [ -z "$best" ] || { ver_ge "$v" "$best" && ! ver_ge "$best" "$v"; }; then best="$v"; fi
    done < <(req_versions "$f" "$prefix")
    # fallback: no Verneed (executable) -> versions referenced in .gnu.version
    if [ -z "$best" ]; then
      while read -r v; do
        [ -z "$v" ] && continue
        if [ -z "$best" ] || { ver_ge "$v" "$best" && ! ver_ge "$best" "$v"; }; then best="$v"; fi
      done < <(readelf -V "$f" 2>/dev/null | grep -oE "${prefix}_[0-9]+(\.[0-9]+)*" | sort -V -u)
    fi
  done
  echo "${best:-NONE}"
}

scan_group() {
  local label="$1"; shift
  local real=() f n=0
  for f in "$@"; do [ -f "$f" ] && real+=("$f") && n=$((n+1)); done
  echo "group=${label} files_scanned=${n}"
  echo "glibc_max=$(max_ver GLIBC "${real[@]}")"
  echo "glibcxx_max=$(max_ver GLIBCXX "${real[@]}")"
  echo "cxxabi_max=$(max_ver CXXABI "${real[@]}")"
}

echo
echo "### section: python"
if [ -x "$Q4PY" ]; then
  say "python_version=$("$Q4PY" -V 2>&1)"
  interp=$(readelf -l "$Q4PY" 2>/dev/null | grep -A2 'INTERP' | grep -oE '/[^]]*' | head -1)
  say "python_pt_interp=${interp:-MISSING}"
  say "python_glibc_req=$(max_ver GLIBC "$Q4PY")"
  say "python_glibcxx_req=$(max_ver GLIBCXX "$Q4PY")"
else
  say "python_version=MISSING ($Q4PY not executable)"
fi

echo
echo "### section: dtk_runtime"
if [ -d "$Q4DTK" ]; then
  dtk_files=()
  for d in "$Q4DTK/lib" "$Q4DTK/hip/lib" "$Q4DTK/hsa/lib" "$Q4DTK/rccl/lib" "$Q4DTK/.hyhal/lib"; do
    [ -d "$d" ] && while IFS= read -r f; do dtk_files+=("$f"); done < <(find "$d" -maxdepth 1 -type f \( -name '*.so' -o -name '*.so.*' \) 2>/dev/null)
  done
  scan_group dtk_runtime "${dtk_files[@]}"
  [ -f "$Q4DTK/.dtk_version" ] && say "dtk_version=$(cat "$Q4DTK/.dtk_version" 2>/dev/null | head -1)"
  [ -f "$Q4DTK/.info/rocm_version" ] && say "dtk_rocm_version=$(cat "$Q4DTK/.info/rocm_version" 2>/dev/null)"
else
  echo "group=dtk_runtime files_scanned=0 MISSING ($Q4DTK)"
fi

echo
echo "### section: q4_ops"
if [ -d "$Q4OPS" ]; then
  ops_files=()
  while IFS= read -r f; do ops_files+=("$f"); done < <(find "$Q4OPS" -maxdepth 1 -type f \( -name '*.so' -o -name '*.so.*' \) 2>/dev/null)
  scan_group q4_ops "${ops_files[@]}"
else
  echo "group=q4_ops files_scanned=0 MISSING ($Q4OPS)"
fi

echo
echo "### section: venv_ext"
if [ -d "$Q4SP" ]; then
  venv_files=()
  while IFS= read -r f; do venv_files+=("$f"); done < <(find "$Q4SP" -type f \( -name '*.so' -o -name '*.so.*' \) 2>/dev/null | head -400)
  scan_group venv_ext "${venv_files[@]}"
else
  echo "group=venv_ext files_scanned=0 MISSING ($Q4SP)"
fi

echo
echo "### section: presence_abi"
probe_lib() {
  local label="$1"; local pattern="$2"; shift 2
  local found="" real
  for d in "$@"; do
    [ -d "$d" ] || continue
    found=$(find "$d" -maxdepth 2 \( -type f -o -type l \) -name "$pattern" 2>/dev/null | head -1)
    [ -n "$found" ] && break
  done
  if [ -n "$found" ]; then
    real=$(readlink -f "$found" 2>/dev/null || echo "$found")
    local soname need
    soname=$(readelf -d "$real" 2>/dev/null | grep SONAME | sed -E 's/.*\[(.+)\]/\1/')
    need=$(readelf -d "$real" 2>/dev/null | grep NEEDED | grep -oE '\[(.+)\]' | tr '\n' ' ')
    echo "${label}_path=$found"
    echo "${label}_resolved=$real"
    echo "${label}_soname=${soname:-MISSING}"
    echo "${label}_needed=${need:-MISSING}"
  else
    echo "${label}_path=MISSING"
  fi
}
probe_lib libamdhip64 'libamdhip64.so*' "$Q4DTK/lib" "$Q4DTK/hip/lib" "$Q4SP/torch/lib"
probe_lib libhsa_runtime64 'libhsa-runtime64.so*' "$Q4DTK/lib" "$Q4DTK/hsa/lib" "$Q4DTK/.hyhal/lib"
probe_lib librccl 'librccl.so*' "$Q4DTK/lib" "$Q4DTK/rccl/lib" "$Q4SP/torch/lib"
probe_lib librocm_smi64 'librocm_smi64.so*' "$Q4DTK/.hyhal/rocm_smi/lib" /usr/local/hyhal/lib

echo
echo "### section: python_packages"
if [ -x "$Q4PY" ]; then
  # mirror activate_q4env.sh library path so the import probe matches runtime
  export LD_LIBRARY_PATH="$Q4LIBS:$Q4SP/torch/lib:$Q4SP/torch.libs:$Q4DTK/lib:$Q4DTK/hip/lib:$Q4DTK/hsa/lib:${LD_LIBRARY_PATH:-}"
  PYTHONPATH="$Q4SP" "$Q4PY" - <<'PY' 2>/dev/null || echo "packages=MISSING"
import sys, json, platform
out = {"python": sys.version.split()[0], "platform": platform.platform()}
def probe(name, mod):
    try:
        m = __import__(mod)
        out[name] = getattr(m, "__version__", "present(no __version__)")
        if name == "torch":
            out["torch_hip"] = getattr(m.version, "hip", "MISSING")
            out["torch_cuda"] = getattr(m.version, "cuda", "MISSING")
    except Exception as e:
        out[name] = "MISSING: %s: %s" % (type(e).__name__, str(e)[:160])
probe("torch", "torch")
probe("vllm", "vllm")
probe("triton", "triton")
probe("xgrammar", "xgrammar")
print("packages=" + json.dumps(out, sort_keys=True))
PY
else
  echo "packages=MISSING (python unavailable)"
fi

echo
echo "### section: verdict"
echo "baseline_host_glibc=$HOST_GLIBC"
echo "baseline_host_glibcxx=$HOST_GLIBCXX"
echo "baseline_host_cxxabi=$HOST_CXXABI"
echo "note=compare each group *_max against the matching baseline; GLIBC/GLIBCXX/CXXABI above baseline are hard-required ABI violations on a bare host"
