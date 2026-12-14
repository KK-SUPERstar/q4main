#!/usr/bin/env python3
"""R15/P0-2: 给 QSAMetadataBuilder 加 draft decode 元数据原地刷新能力。

改动（幂等，带 R15 标记）：
  1) 模块级 `import os`（读开关 Q4_QSA_INPLACE_META，默认 0 = 保持原行为）
  2) __init__ 末尾设置 self.supports_draft_decode_metadata_update
  3) 新增 update_draft_decode_metadata()：与 build() 共用 build_qsa_metadata
     入口，只用常驻设备缓冲 + 本步已就位的 seq_lens / slot_mapping，
     不做 host 同步，可在 CUDA graph 捕获内调用。

用法: patch_r15_qsa_inplace.py <qsa_cache.py>
"""
from __future__ import annotations
import sys

MARK = "# R15-P0-2"

FLAG_SNIPPET = f'''        {MARK}: draft 多步解码在同一个 CUDA graph 内原地刷新 QSA 元数据。
        # 默认关闭（Q4_QSA_INPLACE_META=0），保持与 R14 完全一致的行为；
        # 打开后 speculator 走 _fused_multi_step_decode，不再每步 eager 重建。
        self.supports_draft_decode_metadata_update = (
            os.getenv("Q4_QSA_INPLACE_META", "0") == "1"
        )
'''

METHOD = f'''
    {MARK}: draft decode 原地刷新。
    def update_draft_decode_metadata(self, metadata: QSAForwardMetadata) -> None:
        """按本步已就位的 seq_lens / slot_mapping 重算 QSA 侧表。

        与 build() 复用同一个 build_qsa_metadata 入口，输入全部来自常驻
        设备缓冲与本步 kernel 已写好的值，没有 host 同步、没有新分配，
        因此可以录制在 CUDA graph 里被反复重放。
        """
        if not self.supports_draft_decode_metadata_update:
            return
        num_reqs_padded = metadata.query_start_loc.shape[0] - 1
        if num_reqs_padded <= 0:
            return
        # draft decode 是每请求 1 token 的整齐批，CPU 侧的 start_loc 由形状
        # 直接给出（与 _build_uniform_attn_metadata 的构造方式一致）。
        qsl_cpu = torch.arange(num_reqs_padded + 1, dtype=torch.int32)
        cam = CommonAttentionMetadata(
            query_start_loc=metadata.query_start_loc,
            query_start_loc_cpu=qsl_cpu,
            seq_lens=metadata.seq_lens,
            num_reqs=num_reqs_padded,
            num_actual_tokens=num_reqs_padded,
            max_query_len=metadata.max_query_len,
            max_seq_len=metadata.max_seq_len,
            block_table_tensor=metadata.block_table,
            slot_mapping=metadata.slot_mapping,
            causal=True,
        )
        build_k_work = not self.is_circular_buffer and self.compress_ratio != 1
        k_work_metadata = self.k_work_metadata_buffer
        request_capacity = None
        if build_k_work:
            request_capacity = self.request_capacity
            max_num_work = (
                num_reqs_padded + (self.compress_ratio - 1) * num_reqs_padded
            ) // self.compress_ratio
            k_work_metadata = self.k_work_metadata_buffer[:max_num_work]
        token_to_req, logical_positions, visible_blocks, slot_mapping = (
            build_qsa_metadata(
                cam,
                self.token_to_req_buffer,
                self.logical_positions_buffer,
                self.visible_blocks_buffer,
                self.slot_mapping_buffer,
                storage_block_size=self.storage_block_size,
                compress_ratio=self.compress_ratio,
                circular_buffer_size=(
                    self.kv_cache_spec.block_size if self.is_circular_buffer else 0
                ),
                k_work_metadata_buffer=k_work_metadata if build_k_work else None,
                request_capacity=request_capacity,
            )
        )
        # 这些张量都是常驻缓冲的视图，赋值即原地生效。
        metadata.token_to_req = token_to_req
        metadata.logical_positions = logical_positions
        metadata.visible_blocks = visible_blocks
        metadata.slot_mapping = slot_mapping
        if build_k_work:
            metadata.k_work_metadata = k_work_metadata


class QSAStateBackend(AttentionBackend):'''


def main() -> int:
    path = sys.argv[1]
    src = open(path, encoding="utf-8").read()
    if MARK in src:
        print("already patched")
        return 0

    assert "\nimport math\n" in src
    src = src.replace("\nimport math\n", "\nimport math\nimport os\n", 1)

    anchor = "        self.k_work_metadata_buffer = torch.empty(\n                0, 2, dtype=torch.int32, device=device\n            )\n\n    def build("
    assert anchor in src, "anchor: __init__ tail"
    src = src.replace(
        anchor,
        "        self.k_work_metadata_buffer = torch.empty(\n                0, 2, dtype=torch.int32, device=device\n            )\n"
        + FLAG_SNIPPET
        + "\n    def build(",
        1,
    )

    tail = "\n\nclass QSAStateBackend(AttentionBackend):"
    assert tail in src, "anchor: QSAStateBackend"
    src = src.replace(tail, METHOD, 1)

    compile(src, path, "exec")
    open(path, "w", encoding="utf-8").write(src)
    print("patched ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
