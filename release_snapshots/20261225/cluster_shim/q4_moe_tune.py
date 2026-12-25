"""Q4_MOE_TUNE1 / Q4_MOE_TUNE2: override flag_gems default MoE kernel tile knobs.

Format: "BN=128,ST=2,W=4" (BLOCK_SIZE_N, num_stages, num_warps, optional BM/GM).
Applied only for small-batch calls (M <= 16). Block_K is not changed.
"""
import os
import sys
import traceback

_MOD_NAME = "flag_gems.fused.fused_moe"
_DONE = False


def _parse(s):
    d = {}
    for kv in s.replace(";", ",").split(","):
        kv = kv.strip()
        if "=" in kv:
            k, v = kv.split("=", 1)
            try:
                d[k.strip().upper()] = int(v)
            except ValueError:
                pass
    return d


def _patch(mod):
    global _DONE
    if _DONE:
        return
    orig = getattr(mod, "get_default_config", None)
    if orig is None:
        return

    def wrapped(*args, **kwargs):
        cfg = orig(*args, **kwargs)
        try:
            M = args[0] if args else kwargs.get("M", 0)
            stage = kwargs.get("gemm_stage", "gemm1")
            if len(args) >= 8:
                stage = args[7]
            if M is not None and M <= 16:
                env = os.environ.get("Q4_MOE_TUNE1" if stage == "gemm1" else "Q4_MOE_TUNE2", "")
                o = _parse(env)
                if "BN" in o:
                    cfg["BLOCK_SIZE_N"] = o["BN"]
                if "BK" in o:
                    cfg["BLOCK_SIZE_K"] = o["BK"]
                if "BM" in o:
                    cfg["BLOCK_SIZE_M"] = o["BM"]
                if "GM" in o:
                    cfg["GROUP_SIZE_M"] = o["GM"]
                if "W" in o:
                    cfg["num_warps"] = o["W"]
                if "ST" in o:
                    cfg["num_stages"] = o["ST"]
        except Exception:
            sys.stderr.write("[q4moetune] tweak failed\n" + traceback.format_exc())
        return cfg

    mod.get_default_config = wrapped
    _DONE = True
    sys.stderr.write("[q4moetune] patched get_default_config\n")
    sys.stderr.flush()


class _Patcher:
    def find_spec(self, fullname, path=None, target=None):
        if fullname != _MOD_NAME:
            return None
        spec = None
        for f in sys.meta_path:
            if f is self:
                continue
            try:
                spec = f.find_spec(fullname, path, target)
            except Exception:
                spec = None
            if spec is not None:
                break
        if spec is None or spec.loader is None:
            return None
        loader = spec.loader
        orig_exec = loader.exec_module

        def exec_module(module):
            orig_exec(module)
            try:
                _patch(module)
            except Exception:
                sys.stderr.write("[q4moetune] patch failed\n" + traceback.format_exc())

        try:
            loader.exec_module = exec_module
        except Exception:
            return spec
        return spec


_INSTALLED = False


def install():
    global _INSTALLED
    if _INSTALLED:
        return
    if os.environ.get("Q4_MOE_TUNE1") or os.environ.get("Q4_MOE_TUNE2"):
        sys.meta_path.insert(0, _Patcher())
        _INSTALLED = True
        sys.stderr.write("[q4moetune] installed\n")
        sys.stderr.flush()
