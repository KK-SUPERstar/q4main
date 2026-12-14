#!/usr/bin/env python3
"""R16/P1: 给 Qwen4 MTP 加 get_top_tokens()（草稿局部 argmax）。

动机：draft 每步都要 all-gather 一整张 [N, vocab] logits 只为取 argmax，
通信量 O(vocab)；改成每 rank shard 内 argmax + (value,index) 归约 O(2*tp)。

语义：贪心草稿 token 不变（分片连续且按 rank 递增，最低 rank 的最小全局
index 胜出，与全量 argmax 的 tie-break 一致）。仅在 speculative_config
打开 use_local_argmax_reduction 时被调用。

用法: patch_r16_mtp_top_tokens.py <mtp.py>
"""
from __future__ import annotations
import sys

MARK = "# R16-P1"

OLD = '''    def compute_logits(
        self, hidden_states: torch.Tensor, spec_step_idx: int = 0
    ) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)
'''

NEW = OLD + f'''
    {MARK}: 草稿局部 argmax（不物化全量 logits）。
    def get_top_tokens(
        self, hidden_states: torch.Tensor, spec_step_idx: int = 0
    ) -> torch.Tensor:
        """每 rank 只做 shard 内 argmax，再归约 (value, index)。

        通信量 O(batch*2*tp)，替代 compute_logits 的 O(batch*vocab)。
        贪心 tie-break 与全量 argmax 一致，因此草稿 token 不变。
        """
        return self.logits_processor.get_top_tokens(self.lm_head, hidden_states)
'''


def main() -> int:
    path = sys.argv[1]
    src = open(path, encoding="utf-8").read()
    if MARK in src:
        print("already patched")
        return 0
    assert OLD in src, "anchor: compute_logits"
    src = src.replace(OLD, NEW, 1)
    compile(src, path, "exec")
    open(path, "w", encoding="utf-8").write(src)
    print("patched ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
