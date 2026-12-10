#!/bin/bash
# activate_q4env.sh - q4 runtime environment, CPU node or card container.
#
# usage:  source activate_q4env.sh
# then:   $Q4PY -c "import torch, vllm"
#
# DTK lives at /opt/dtk inside the card container and under
# /public/software/compiler/ on the cluster login nodes, so the location is
# probed instead of assumed. An explicit Q4DTK always wins.

export Q4HOME=${Q4HOME:-/public/home/ac9nhstknb}

if [ -z "${Q4DTK:-}" ]; then
  for _c in /opt/dtk \
            /public/software/compiler/dtk-26.04 \
            /public/software/compiler/dtk-26.10 \
            /public/software/compiler/dtk-25.04.4; do
    if [ -f "$_c/env.sh" ]; then
      Q4DTK=$_c
      break
    fi
  done
  unset _c
fi

export Q4DTK
export Q4PY=$Q4HOME/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10
export Q4VENV=$Q4HOME/qwen4_vllm/venv310
export Q4SP=$Q4VENV/lib/python3.10/site-packages
export Q4LIBS=$Q4HOME/.q4lib/lib
export Q4OPS=$Q4HOME/q4main/release/lib_gfx936

# DTK env.sh is not set -u safe
set +eu
if [ -n "${Q4DTK:-}" ]; then
  . "$Q4DTK/env.sh" >/dev/null 2>&1 || true
fi
set +eu

export PYTHONPATH=$Q4SP
# DTK's own lib dirs carry libgalaxyhip.so.5 and librccl, which torch needs at
# import time; without them `import torch` fails on a card node.
export LD_LIBRARY_PATH=$Q4LIBS:$Q4SP/torch/lib:$Q4SP/torch.libs:${Q4DTK:+$Q4DTK/lib:$Q4DTK/hip/lib:}${LD_LIBRARY_PATH:-}

echo "[activate_q4env] Q4DTK=${Q4DTK:-<not found>} Q4PY=$Q4PY"
