"""Q4_GDN_EMPTY=1: GDN forward_cuda allocates core_attn_out with torch.empty.

Core attention writes every row actually consumed; zeros() only added a
redundant fill kernel per GDN layer (30 layers x ~5us on the decode trace).
Enabled via meta_path post-import patch of qwen_gdn_linear_attn.
"""
import os
import sys
import traceback

_ENABLED = os.environ.get("Q4_GDN_EMPTY", "0") == "1"
_MOD_NAME = "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"
_INSTALLED = False
_DONE = False
_HITS = 0


def _log(msg):
    sys.stderr.write("[q4gdnfast] " + msg + "\n")
    sys.stderr.flush()


class _TorchProxy:
    def __init__(self, real):
        object.__setattr__(self, "_real", real)

    def zeros(self, *args, **kwargs):
        real = object.__getattribute__(self, "_real")
        if len(args) == 1 and isinstance(args[0], (tuple, list)) and len(args[0]) == 3 and not kwargs.get("out"):
            return real.empty(*args, **kwargs)
        return real.zeros(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_real"), name)


def _patch_mod(mod):
    global _DONE
    if _DONE:
        return
    real_torch = getattr(mod, "torch", None)
    if real_torch is None:
        return
    proxy = _TorchProxy(real_torch)
    for obj in list(vars(mod).values()):
        if (isinstance(obj, type) and obj.__name__ == "QwenGatedDeltaNetAttention"
                and hasattr(obj, "forward_cuda") and obj.__module__ == mod.__name__):
            orig = obj.forward_cuda

            def wrapped(self, hidden_states, _orig=orig, _mod=mod, _real=real_torch, _proxy=proxy):
                global _HITS
                _HITS += 1
                if _HITS <= 2:
                    _log("forward_cuda empty-alloc active call=%d" % _HITS)
                _mod.__dict__["torch"] = _proxy
                try:
                    return _orig(self, hidden_states)
                finally:
                    _mod.__dict__["torch"] = _real

            obj.forward_cuda = wrapped
            _DONE = True
            _log("patched forward_cuda on " + obj.__name__)
            return


class _PostImportPatcher:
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
                _patch_mod(module)
            except Exception:
                _log("patch failed\n" + traceback.format_exc())

        try:
            loader.exec_module = exec_module
        except Exception:
            return spec
        return spec


def install():
    global _INSTALLED
    if _INSTALLED or not _ENABLED:
        return
    sys.meta_path.insert(0, _PostImportPatcher())
    _INSTALLED = True
    _log("installed")
