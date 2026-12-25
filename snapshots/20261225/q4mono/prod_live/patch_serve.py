#!/usr/bin/env python3
"""Generate a serve script from app/tools/q4acc/serve_single100.sh.

Rewrites the hard-coded bind host, pins ROOT to the bundle app directory, and
injects tokenizer/chat-template so /v1/chat/completions works with this model.
"""
import os
import sys
from pathlib import Path

src = Path(os.environ["Q4_SERVE_SRC"])
dst = Path(os.environ["Q4_SERVE_DST"])
host = os.environ.get("Q4_HOST", "127.0.0.1")
app_root = os.environ.get("Q4_APP_ROOT", "")
tok = os.environ.get("Q4_TOKENIZER_DIR", "")
tpl = os.environ.get("Q4_CHAT_TEMPLATE", "")
chat = os.environ.get("Q4_ENABLE_CHAT", "1") == "1"

s = src.read_text()

if "--host 127.0.0.1" not in s:
    sys.exit("anchor not found: --host 127.0.0.1")
s = s.replace("--host 127.0.0.1", f"--host {host}", 1)

# The serve script derives ROOT from its own location (../..). A generated copy
# under runs/ would resolve to the wrong directory, so pin it explicitly.
root_anchor = 'ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)'
if root_anchor not in s:
    sys.exit("anchor not found: ROOT=")
if not app_root:
    sys.exit("Q4_APP_ROOT is required")
s = s.replace(root_anchor, f'ROOT="{app_root}"', 1)

if chat and tok and "--tokenizer" not in s:
    anchor = "  --host "
    extra = f'  --tokenizer "{tok}" \\\n'
    if tpl and Path(tpl).is_file():
        extra += f'  --chat-template "{tpl}" \\\n'
    idx = s.index(anchor)
    s = s[:idx] + extra + s[idx:]

dst.write_text(s)
dst.chmod(0o755)
print(f"generated {dst} host={host} root={app_root} chat={chat}")

