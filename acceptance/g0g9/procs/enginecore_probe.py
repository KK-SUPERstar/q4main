"""EngineCore / IPC readiness.

Two layers, deliberately separated so the report cannot blur them:

  ipc         - a real ZeroMQ round trip on this host. Hard requirement.
  engine_core - which EngineCore entry points this vLLM actually ships, and
                their signatures. Recorded as capability, not claimed working,
                because constructing a core without a VllmConfig would only
                prove that a constructor accepts junk.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"ipc": {}, "engine_core": {}}

    try:
        import zmq
        ctx = zmq.Context.instance()
        addr = f"ipc:///tmp/q4ipc-{os.getpid()}.sock"
        rep = ctx.socket(zmq.REP)
        rep.setsockopt(zmq.LINGER, 0)
        rep.bind(addr)
        req = ctx.socket(zmq.REQ)
        req.setsockopt(zmq.LINGER, 0)
        req.connect(addr)
        req.send_json({"ping": 7})
        rep.send_json({"pong": rep.recv_json()["ping"]})
        got = req.recv_json()["pong"]
        rep.close()
        req.close()
        res["ipc"] = {"transport": "ipc://", "roundtrip_ok": got == 7,
                      "zmq_version": zmq.__version__}
    except Exception as e:
        res["ipc"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}

    def probe_module(modpath, names):
        try:
            mod = __import__(modpath, fromlist=["*"])
        except Exception as e:
            return {"import": False, "error": f"{type(e).__name__}: {e}"}
        out = {"import": True, "present": {}}
        for n in names:
            obj = getattr(mod, n, None)
            if obj is None:
                out["present"][n] = None
                continue
            try:
                out["present"][n] = str(inspect.signature(obj))[:400]
            except (TypeError, ValueError):
                out["present"][n] = "<no signature>"
        return out

    res["engine_core"] = {
        "v1_core": probe_module("vllm.v1.engine.core", ["EngineCore", "EngineCoreProc"]),
        "v1_client": probe_module("vllm.v1.engine.core_client", ["EngineCoreClient"]),
        "v1_utils": probe_module("vllm.v1.engine.utils", ["CoreEngineProcManager", "launch_core_engines"]),
    }
    any_engine = (res["engine_core"]["v1_core"].get("import")
                  or res["engine_core"]["v1_client"].get("import"))
    res["status"] = "ok" if res["ipc"].get("roundtrip_ok") and any_engine else "incomplete"

    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
