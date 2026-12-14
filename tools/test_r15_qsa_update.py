"""R15/P0-2 CPU 单测：update_draft_decode_metadata 与 build() 路径等价。

不建卡：把 QSAMetadataBuilder 实例手工装配（object.__new__），
调用 update() 后用同一组输入独立跑一遍 _build_qsa_metadata_torch 做对照。
"""
import os
import sys

os.environ["Q4_QSA_INPLACE_META"] = "1"
import torch
import vllm.models.qwen4_exp.common.qsa_cache as q

print("HAS_TRITON", q.HAS_TRITON, "resolved", q.build_qsa_metadata.__name__)

# CPU 节点没有 Triton，token_to_req 的 kernel 走不通；用等价的 torch 实现替换，
# 两侧（update 与 reference）都走同一替换，被测的只是 update 的装配逻辑。
def _ttr_cpu(self, buffer):
    num_tokens = self.num_actual_tokens
    num_mapped = int(self.query_start_loc_cpu[-1])
    n = max(num_mapped, num_tokens)
    work = torch.arange(n, dtype=torch.int32)
    idx = torch.searchsorted(self.query_start_loc[1:], work, right=True)
    out = buffer[:n]
    out[:num_mapped] = idx[:num_mapped].to(torch.int32)
    if num_tokens > num_mapped:
        out[num_mapped:num_tokens] = -1
    return out[:num_tokens]


q.CommonAttentionMetadata.token_to_req_indices = _ttr_cpu

FAIL = 0


def check(name, cond, extra=""):
    global FAIL
    FAIL += 0 if cond else 1
    print(f"{'PASS' if cond else 'FAIL'} {name} {extra}")


MAX_TOKENS = 16
NUM_REQS = 4
STORAGE_BLOCK = 2
COMPRESS = 4
BT_WIDTH = 8


def make_builder():
    b = object.__new__(q.QSAMetadataBuilder)
    b.is_circular_buffer = False
    b.compress_ratio = COMPRESS
    b.storage_block_size = STORAGE_BLOCK
    b.request_capacity = NUM_REQS
    b.token_to_req_buffer = torch.empty(MAX_TOKENS, dtype=torch.int32)
    b.slot_mapping_buffer = torch.empty(MAX_TOKENS, dtype=torch.int64)
    b.logical_positions_buffer = torch.empty(MAX_TOKENS, dtype=torch.int64)
    b.visible_blocks_buffer = torch.empty(MAX_TOKENS, dtype=torch.int32)
    max_k_work = (MAX_TOKENS + (COMPRESS - 1) * NUM_REQS) // COMPRESS
    b.k_work_metadata_buffer = torch.empty(max_k_work, 2, dtype=torch.int32)
    b.supports_draft_decode_metadata_update = True
    return b


def make_meta(seq_lens):
    qsl = torch.arange(NUM_REQS + 1, dtype=torch.int32)
    block_table = torch.arange(
        NUM_REQS * BT_WIDTH, dtype=torch.int32
    ).reshape(NUM_REQS, BT_WIDTH)
    slot_mapping = torch.arange(NUM_REQS, dtype=torch.int64) * 2 + 100
    return q.QSAForwardMetadata(
        block_table=block_table,
        slot_mapping=slot_mapping,
        seq_lens=seq_lens,
        query_start_loc=qsl,
        token_to_req=torch.empty(0, dtype=torch.int32),
        logical_positions=torch.empty(0, dtype=torch.int64),
        visible_blocks=torch.empty(0, dtype=torch.int32),
        k_work_metadata=torch.empty(0, 2, dtype=torch.int32),
        num_actual_tokens=NUM_REQS,
        num_decodes=NUM_REQS,
        num_decode_tokens=NUM_REQS,
        num_prefills=0,
        num_prefill_tokens=0,
        max_query_len=1,
        decode_query_len=1,
        max_seq_len=int(seq_lens.max()),
        storage_block_size=STORAGE_BLOCK,
        compress_ratio=COMPRESS,
    )


def reference(meta):
    """独立复算：等价于 build() 调 build_qsa_metadata 的那一段。"""
    cam = q.CommonAttentionMetadata(
        query_start_loc=meta.query_start_loc,
        query_start_loc_cpu=torch.arange(NUM_REQS + 1, dtype=torch.int32),
        seq_lens=meta.seq_lens,
        num_reqs=NUM_REQS,
        num_actual_tokens=meta.num_actual_tokens,
        max_query_len=meta.max_query_len,
        max_seq_len=meta.max_seq_len,
        block_table_tensor=meta.block_table,
        slot_mapping=meta.slot_mapping,
        causal=True,
    )
    ttr = torch.empty(MAX_TOKENS, dtype=torch.int32)
    sm = torch.empty(MAX_TOKENS, dtype=torch.int64)
    lp = torch.empty(MAX_TOKENS, dtype=torch.int64)
    vb = torch.empty(MAX_TOKENS, dtype=torch.int32)
    max_k_work = (MAX_TOKENS + (COMPRESS - 1) * NUM_REQS) // COMPRESS
    kw = torch.empty(max_k_work, 2, dtype=torch.int32)
    build_k_work = COMPRESS != 1
    num_work = (NUM_REQS + (COMPRESS - 1) * NUM_REQS) // COMPRESS
    out = q._build_qsa_metadata_torch(
        cam, ttr, lp, vb, sm,
        storage_block_size=STORAGE_BLOCK,
        compress_ratio=COMPRESS,
        circular_buffer_size=0,
        k_work_metadata_buffer=kw[:num_work] if build_k_work else None,
        request_capacity=NUM_REQS,
    )
    return out, kw[:num_work] if build_k_work else None


for step, seq_lens in enumerate(
    (
        torch.tensor([4, 5, 8, 9], dtype=torch.int32),
        torch.tensor([5, 6, 9, 10], dtype=torch.int32),
    )
):
    b = make_builder()
    meta = make_meta(seq_lens)
    b.update_draft_decode_metadata(meta)
    ref_ttr, ref_lp, ref_vb, ref_sm = reference(meta)[0]
    check(f"step{step}.token_to_req", torch.equal(meta.token_to_req, ref_ttr))
    check(f"step{step}.logical_positions", torch.equal(meta.logical_positions, ref_lp))
    check(f"step{step}.visible_blocks", torch.equal(meta.visible_blocks, ref_vb))
    check(f"step{step}.slot_mapping", torch.equal(meta.slot_mapping, ref_sm))
    print(f"  visible={meta.visible_blocks.tolist()} logical={meta.logical_positions.tolist()}")

# 开关关闭时必须完全不动
b = make_builder()
b.supports_draft_decode_metadata_update = False
meta = make_meta(torch.tensor([4, 5, 8, 9], dtype=torch.int32))
before = meta.visible_blocks
b.update_draft_decode_metadata(meta)
check("flag_off_noop", meta.visible_blocks is before and meta.visible_blocks.numel() == 0)

print("RESULT", "FAIL" if FAIL else "ALL PASS")
sys.exit(1 if FAIL else 0)
