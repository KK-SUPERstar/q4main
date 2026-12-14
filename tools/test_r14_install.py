"""R14 安装逻辑单测（CPU 可跑）：验证按实例安装 / 幂等 / 分标签计数。

不加载 .so、不建卡：把 LinearBase / UnquantizedLinearMethod / _load_library
替换为桩，只测 enable_qwen4_exp_low_latency_gemm 的装配与计数语义。
"""
import os
import sys

os.environ["Q4_GEMV_SPLITK"] = "1"
import torch
import vllm.models.qwen4_exp.amd.low_latency_gemm as m


class FakeLinearBase(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.quant_method = FakeQuantMethod()


class FakeQuantMethod:
    _gemm_impl = None


def make_tree(n):
    tree = torch.nn.Module()
    tree.blocks = torch.nn.ModuleList([FakeLinearBase() for _ in range(n)])
    return tree


m.LinearBase = FakeLinearBase
m.UnquantizedLinearMethod = FakeQuantMethod
m._load_library = lambda: None

fail = 0


def check(name, got, want):
    global fail
    ok = got == want
    fail += 0 if ok else 1
    print(f"{'PASS' if ok else 'FAIL'} {name}: got={got} want={want}")


target = make_tree(3)
draft = make_tree(2)

m.enable_qwen4_exp_low_latency_gemm(target, torch.bfloat16, tag="target")
m.enable_qwen4_exp_low_latency_gemm(target, torch.bfloat16, tag="target")  # 幂等
m.enable_qwen4_exp_low_latency_gemm(draft, torch.bfloat16, tag="draft")

st = m.q4_splitk_stats()
check("wrapped_total", st["wrapped"], 5)
check("by_tag[target]", st["by_tag"].get("target"), 3)
check("by_tag[draft]", st["by_tag"].get("draft"), 2)
check("enabled", st["enabled"], True)
check("draft_layers_wrapped",
      sum(type(x.quant_method).__name__ == "_SplitKGemvLinearMethod" for x in draft.blocks), 2)

# 总开关关闭时必须完全不动作
os.environ["Q4_GEMV_SPLITK"] = "0"
third = make_tree(4)
m.enable_qwen4_exp_low_latency_gemm(third, torch.bfloat16, tag="off")
check("switch_off_wrapped", m.q4_splitk_stats()["wrapped"], 5)

# 非 bf16 也必须不动作
os.environ["Q4_GEMV_SPLITK"] = "1"
fp16 = make_tree(2)
m.enable_qwen4_exp_low_latency_gemm(fp16, torch.float16, tag="fp16")
check("fp16_wrapped", m.q4_splitk_stats()["wrapped"], 5)

print("RESULT", "FAIL" if fail else "ALL PASS")
sys.exit(1 if fail else 0)
