#!/bin/bash
# activate_q4env.sh - q4 CPU-side runtime environment (works without GPU)
# usage:  source activate_q4env.sh
# then:   $Q4PY -c "import torch, vllm"

export Q4HOME=/public/home/ac9nhstknb
export Q4DTK=/public/software/compiler/dtk-26.04
export Q4PY=$Q4HOME/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10
export Q4VENV=$Q4HOME/qwen4_vllm/venv310
export Q4SP=$Q4VENV/lib/python3.10/site-packages
export Q4LIBS=$Q4HOME/.q4lib/lib
export Q4OPS=$Q4HOME/q4main/release/lib_gfx936

# DTK env.sh is not set -u safe
set +eu
. "$Q4DTK/env.sh" >/dev/null 2>&1 || true
set -e

export PYTHONPATH=$Q4SP
export LD_LIBRARY_PATH=$Q4LIBS:$Q4SP/torch/lib:$Q4SP/torch.libs:${LD_LIBRARY_PATH:-}
