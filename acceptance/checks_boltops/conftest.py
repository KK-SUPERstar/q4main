import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))

for _p in (REPO, os.path.join(REPO, "runtime"), os.path.join(REPO, "third_party")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
