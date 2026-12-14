"""R16/P1 CPU 检查：MTP 暴露 get_top_tokens，且签名与 LogitsProcessor 对齐。"""
import inspect
import sys

import vllm.models.qwen4_exp.amd.mtp as mtp
from vllm.model_executor.layers.logits_processor import LogitsProcessor

fail = 0
cls = mtp.Qwen4ExpMTP
has = hasattr(cls, "get_top_tokens")
print(f"{'PASS' if has else 'FAIL'} Qwen4ExpMTP.get_top_tokens exists")
fail += 0 if has else 1

if has:
    sig = inspect.signature(cls.get_top_tokens)
    params = list(sig.parameters)
    ok = params[:2] == ["self", "hidden_states"]
    print(f"{'PASS' if ok else 'FAIL'} signature params={params}")
    fail += 0 if ok else 1

lp_sig = list(inspect.signature(LogitsProcessor.get_top_tokens).parameters)
ok = lp_sig[:2] == ["self", "lm_head"]
print(f"{'PASS' if ok else 'FAIL'} LogitsProcessor.get_top_tokens{tuple(lp_sig)}")
fail += 0 if ok else 1

src = inspect.getsource(cls.get_top_tokens)
ok = "self.logits_processor.get_top_tokens(self.lm_head, hidden_states)" in src
print(f"{'PASS' if ok else 'FAIL'} 调用链 logits_processor.get_top_tokens(lm_head, hidden)")
fail += 0 if ok else 1

print("RESULT", "FAIL" if fail else "ALL PASS")
sys.exit(1 if fail else 0)
