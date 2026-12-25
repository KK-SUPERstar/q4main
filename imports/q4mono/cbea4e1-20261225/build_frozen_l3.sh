#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
/opt/dtk/bin/hipcc -O3 -ffp-contract=off --offload-arch=gfx936 -shared -fPIC -I. mono_layer_split.hip -o libq4layersplit_moex6.so
sha256sum libq4layersplit_moex6.so
