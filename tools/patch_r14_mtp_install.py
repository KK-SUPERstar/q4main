"""R14 P0-1：把 Split-K GEMV 安装从「进程级一次性」改为「模型实例级幂等」。"""
import pathlib
import sys

TARGETS = [
    "/public/home/ac9nhstknb/q4main/production_overlay/vllm/models/qwen4_exp/amd/low_latency_gemm.py",
    "/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/vllm/models/qwen4_exp/amd/low_latency_gemm.py",
]
CALLSITES = [
    ("/public/home/ac9nhstknb/q4main/production_overlay/vllm/models/qwen4_exp/amd/model.py",
     "enable_qwen4_exp_low_latency_gemm(self, self.model_config.dtype)",
     'enable_qwen4_exp_low_latency_gemm(self, self.model_config.dtype, tag="target")'),
    ("/public/home/ac9nhstknb/q4main/production_overlay/vllm/models/qwen4_exp/amd/mtp.py",
     "enable_qwen4_exp_low_latency_gemm(self, vllm_config.model_config.dtype)",
     'enable_qwen4_exp_low_latency_gemm(self, vllm_config.model_config.dtype, tag="draft")'),
    ("/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/vllm/models/qwen4_exp/amd/model.py",
     "enable_qwen4_exp_low_latency_gemm(self, self.model_config.dtype)",
     'enable_qwen4_exp_low_latency_gemm(self, self.model_config.dtype, tag="target")'),
    ("/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/vllm/models/qwen4_exp/amd/mtp.py",
     "enable_qwen4_exp_low_latency_gemm(self, vllm_config.model_config.dtype)",
     'enable_qwen4_exp_low_latency_gemm(self, vllm_config.model_config.dtype, tag="draft")'),
]

OLD_IMPORT = "import os\nfrom pathlib import Path"
NEW_IMPORT = "import os\nimport weakref\nfrom pathlib import Path"

OLD_STATE = """_STATS_PATH = os.getenv("Q4_GEMV_STATS_FILE", "")
_STATS_CALLS = 0"""
NEW_STATE = """_STATS_PATH = os.getenv("Q4_GEMV_STATS_FILE", "")
_STATS_CALLS = 0
# R14：安装作用域从「进程」改为「模型实例」。target 与 draft 各自安装，
# 已安装的实例幂等跳过，已包装的 Linear 不会被二次包装。
_INSTALLED_MODULES: "weakref.WeakSet" = weakref.WeakSet()
_INSTALLED_BY_TAG: dict[str, int] = {}"""

OLD_FN = '''def enable_qwen4_exp_low_latency_gemm(module: nn.Module, dtype: torch.dtype) -> None:
    """Install the split-K GEMV method when explicitly enabled for gfx936."""
    global _ENABLED, _INSTALLED
    if _ENABLED or dtype != torch.bfloat16 or os.getenv("Q4_GEMV_SPLITK", "0") != "1":
        return
    try:
        _load_library()
    except OSError as exc:
        print(f"[Q4_SPLITK] disabled: library load failed: {exc}", flush=True)
        return
    for child in module.modules():
        if (
            isinstance(child, LinearBase)
            and type(child.quant_method) is UnquantizedLinearMethod
        ):
            child.quant_method = _SplitKGemvLinearMethod(child.quant_method)
            _INSTALLED += 1
    _ENABLED = True
    print(f"[Q4_SPLITK] enabled; wrapped_linear_methods={_INSTALLED} "
          f"fused={_FUSED_AVAILABLE}", flush=True)'''

NEW_FN = '''def enable_qwen4_exp_low_latency_gemm(
    module: nn.Module, dtype: torch.dtype, tag: str = "model"
) -> None:
    """Install the split-K GEMV method when explicitly enabled for gfx936.

    R14：按模型实例安装。同一进程内 target 与 draft 是两个不同的模块树，
    必须各自安装；重复调用同一实例直接返回（幂等）。
    """
    global _ENABLED, _INSTALLED
    if dtype != torch.bfloat16 or os.getenv("Q4_GEMV_SPLITK", "0") != "1":
        return
    try:
        if module in _INSTALLED_MODULES:
            print(f"[Q4_SPLITK] skip tag={tag} (already installed)", flush=True)
            return
    except TypeError:  # 不可弱引用的模块：退化为不去重
        pass
    try:
        _load_library()
    except OSError as exc:
        print(f"[Q4_SPLITK] disabled: library load failed: {exc}", flush=True)
        return
    newly = 0
    for child in module.modules():
        if (
            isinstance(child, LinearBase)
            and type(child.quant_method) is UnquantizedLinearMethod
        ):
            child.quant_method = _SplitKGemvLinearMethod(child.quant_method)
            newly += 1
    try:
        _INSTALLED_MODULES.add(module)
    except TypeError:
        pass
    _INSTALLED += newly
    _INSTALLED_BY_TAG[tag] = _INSTALLED_BY_TAG.get(tag, 0) + newly
    _ENABLED = True
    print(f"[Q4_SPLITK] installed tag={tag} newly_wrapped={newly} "
          f"total={_INSTALLED} by_tag={_INSTALLED_BY_TAG} "
          f"fused={_FUSED_AVAILABLE}", flush=True)'''

OLD_STATS = '''    return {"enabled": _ENABLED, "wrapped": _INSTALLED,
            "fused_available": _FUSED_AVAILABLE,'''
NEW_STATS = '''    return {"enabled": _ENABLED, "wrapped": _INSTALLED,
            "by_tag": dict(_INSTALLED_BY_TAG),
            "fused_available": _FUSED_AVAILABLE,'''


def patch_gemm(path: pathlib.Path) -> str:
    s = path.read_text()
    if "_INSTALLED_MODULES" in s:
        return "SKIP_ALREADY"
    orig = s
    for old, new in ((OLD_IMPORT, NEW_IMPORT), (OLD_STATE, NEW_STATE),
                     (OLD_FN, NEW_FN), (OLD_STATS, NEW_STATS)):
        if old not in s:
            raise SystemExit(f"anchor missing in {path}: {old.splitlines()[0][:60]}")
        s = s.replace(old, new, 1)
    pathlib.Path(str(path) + ".r14bak").write_text(orig)
    path.write_text(s)
    return f"OK {len(orig)} -> {len(s)}"


def patch_callsite(path: pathlib.Path, old: str, new: str) -> str:
    s = path.read_text()
    if new in s:
        return "SKIP_ALREADY"
    if s.count(old) != 1:
        raise SystemExit(f"callsite count={s.count(old)} in {path}")
    pathlib.Path(str(path) + ".r14bak").write_text(s)
    path.write_text(s.replace(old, new, 1))
    return "OK"


for t in TARGETS:
    print("gemm", t, patch_gemm(pathlib.Path(t)))
for p, old, new in CALLSITES:
    print("call", p, patch_callsite(pathlib.Path(p), old, new))