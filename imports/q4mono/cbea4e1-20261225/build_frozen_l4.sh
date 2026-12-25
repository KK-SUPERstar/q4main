#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
/opt/dtk/bin/hipcc -O3 --offload-arch=gfx936 -shared -fPIC -I. mono_layer_split.hip -o libq4layersplit_moex7.so
sha256sum libq4layersplit_moex7.so
