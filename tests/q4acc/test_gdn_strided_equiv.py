import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("Q4_Q4ACC_DIR", str(ROOT / "tools" / "q4acc")))
from q4_gdn_strided import fused_sigmoid_gating_delta_rule_update_strided
from vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating import (
    fused_sigmoid_gating_delta_rule_update as fla_update,
)

torch.manual_seed(0)
dev = "cuda"
dt = torch.bfloat16

for H, HV in [(16, 16), (8, 16), (16, 32)]:
    T, K, V, slots = 3, 128, 128, 8
    q = torch.randn(1, T, H, K, device=dev, dtype=dt)
    k = torch.randn(1, T, H, K, device=dev, dtype=dt)
    v = torch.randn(1, T, HV, V, device=dev, dtype=dt)
    a = torch.randn(T, HV, device=dev, dtype=dt)
    b = torch.randn(T, HV, device=dev, dtype=dt)
    A = torch.randn(HV, device=dev, dtype=torch.float32)
    dtb = torch.randn(HV, device=dev, dtype=torch.float32)
    cu = torch.tensor([0, T], device=dev, dtype=torch.int32)
    idx = torch.tensor([[1, 2, 3]], device=dev, dtype=torch.int32)
    accepted = torch.tensor([1], device=dev, dtype=torch.int32)
    s0 = torch.randn(slots, HV, V, K, device=dev, dtype=torch.float32) * 0.05
    s1 = s0.clone()
    s2 = s0.clone()

    o_ref, st_ref = fla_update(
        A, a, b, dtb, q, k, v,
        initial_state=s1,
        inplace_final_state=True,
        cu_seqlens=cu,
        ssm_state_indices=idx,
        num_accepted_tokens=accepted,
        use_qk_l2norm_in_kernel=True,
    )

    # Packed QKV: Q/K/V are column slices and intentionally non-contiguous in
    # head dimensions; this mirrors prepare_spec_views().
    packed = torch.cat([
        q.reshape(T, -1), k.reshape(T, -1), v.reshape(T, -1)
    ], dim=1).contiguous()
    qd, kd, vd = H * K, H * K, HV * V
    qv = packed[:, 0:qd].view(T, H, K).unsqueeze(0)
    kv = packed[:, qd:qd + kd].view(T, H, K).unsqueeze(0)
    vv = packed[:, qd + kd:].view(T, HV, V).unsqueeze(0)
    assert not qv[0].is_contiguous()
    print("packed strides", qv.stride(), kv.stride(), vv.stride(), "dims", qd, kd, vd)

    o_new, st_new = fused_sigmoid_gating_delta_rule_update_strided(
        A, a, b, dtb, qv, kv, vv,
        initial_state=s2,
        inplace_final_state=True,
        cu_seqlens=cu,
        ssm_state_indices=idx,
        num_accepted_tokens=accepted,
        use_qk_l2norm_in_kernel=True,
    )
    torch.cuda.synchronize()
    out_diff = (o_ref.float() - o_new.float()).abs()
    state_diff = (s1 - s2).abs()
    print({
        "H": H, "HV": HV,
        "out_max": float(out_diff.max()),
        "out_mean": float(out_diff.mean()),
        "state_max": float(state_diff.max()),
        "ref_changed": float((s1 - s0).abs().max()),
        "new_changed": float((s2 - s0).abs().max()),
        "same_ptr": st_ref.data_ptr() == s1.data_ptr(),
        "new_same_ptr": st_new.data_ptr() == s2.data_ptr(),
        "state_slots": [float((s1[i] - s2[i]).abs().max()) for i in range(slots)],
        "ref_vs_init_slots": [float((s1[i] - s0[i]).abs().max()) for i in range(slots)],
        "new_vs_init_slots": [float((s2[i] - s0[i]).abs().max()) for i in range(slots)],
        "o_shape": tuple(o_new.shape),
        "q_stride": qv.stride(),
    })
