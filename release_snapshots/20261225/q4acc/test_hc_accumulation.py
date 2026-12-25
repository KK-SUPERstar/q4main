"""HC Down/Up 累加顺序对照（真实 checkpoint 权重，大样本）。

证明：自研 split-K down GEMV 与 q4_hc_up_nt / q4_hc_up_gate_mix 的累加顺序
与生产 hipBLAS（F.linear）不一致，在 bf16 舍入边界产生 1e-4 量级的 1-3 ulp
差异，贪心解码下任一元素翻位即改变 argmax -> 与冻结基线 token 分叉。

运行（单卡，需真实权重 + libq4gemv_nt_splitk_fused.so + libq4single100.so）：
    export Q4HOME=/root/private_data
    source tools/activate_q4env.sh
    Q4_SINGLE100_SO=<libq4single100.so> HIP_VISIBLE_DEVICES=0 \
        "$Q4PY" tools/q4acc/test_hc_accumulation.py
"""
import ctypes, os, json, torch

P = ctypes.c_void_p
torch.manual_seed(7)
dev = "cuda:0"
SP = os.environ["Q4SP"]
CKPT = "/root/private_data/qwen4_vllm/model_qwen4_exp"
PROD = os.environ.get("Q4_GEMV_SO", SP + "/vllm/models/qwen4_exp/amd/lib/libq4gemv_nt_splitk_fused.so")
S1 = os.environ.get("Q4_SINGLE100_SO", "/root/private_data/q4-single100-runs/1452649/libq4single100.so")
R8 = SP + "/vllm/models/qwen4_exp/amd/lib/libq4hc_gemv.so"

prod = ctypes.CDLL(PROD)
prod.q4_gemv_splitk_plan.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
prod.q4_gemv_splitk_plan.restype = ctypes.c_int
prod.q4_gemv_bf16_nt_splitk_fused_cg.argtypes = [P,P,P,P,P,ctypes.c_int,ctypes.c_int,ctypes.c_int,P]
prod.q4_gemv_bf16_nt_splitk_fused_cg.restype = ctypes.c_int
s1 = ctypes.CDLL(S1)
s1.q4_hc_up_nt.argtypes = [P,P,P,P,ctypes.c_int,ctypes.c_int,P]
s1.q4_hc_up_nt.restype = ctypes.c_int
r8 = ctypes.CDLL(R8)
r8.q4_hc_up_gate_mix.argtypes = [P,P,P,P,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,P]
r8.q4_hc_up_gate_mix.restype = ctypes.c_int

idx = json.load(open(CKPT + "/model.safetensors.index.json"))
wm = idx["weight_map"]
def load(k):
    from safetensors import safe_open
    with safe_open(CKPT + "/" + wm[k], framework="pt") as sf:
        return sf.get_tensor(k).to(dev).contiguous()

stream = torch.cuda.current_stream(dev).cuda_stream
K = 8192

def bits(a, b):
    d = (a.view(torch.int16).to(torch.int32) - b.view(torch.int16).to(torch.int32)).abs()
    return int((d != 0).sum()), int(d.max())

# --- Down: hipBLAS F.linear vs split-K fused CG（真实 down 权重，含 272 injection/pad） ---
down_diff = down_n = 0
for L in (0, 1, 2, 5):
    dn = load(f"model.language_model.layers.{L}.attn_hyper_connection.input_mix_weight_down.weight")  # (256,8192)
    inj = load(f"model.language_model.layers.{L}.attn_hyper_connection.block_inject_weight.weight")    # (4,8192)
    pad = torch.zeros(12, K, device=dev, dtype=torch.bfloat16)
    w272 = torch.cat([dn, inj, pad], 0)
    for trial in range(60):
        x = torch.randn(3, K, device=dev, dtype=torch.bfloat16)
        for cols, w in ((256, dn), (272, w272)):
            for m in (1, 2, 3):
                ref = torch.nn.functional.linear(x[:m], w)
                split, kper = ctypes.c_int(), ctypes.c_int()
                prod.q4_gemv_splitk_plan(K, cols, ctypes.byref(split), ctypes.byref(kper))
                sc = torch.empty(split.value * m * cols, device=dev, dtype=torch.float32)
                cnt = torch.zeros((cols + 7) // 8, device=dev, dtype=torch.int32)
                out = torch.empty(m, cols, device=dev, dtype=torch.bfloat16)
                prod.q4_gemv_bf16_nt_splitk_fused_cg(x[:m].data_ptr(), w.data_ptr(), out.data_ptr(),
                    sc.data_ptr(), cnt.data_ptr(), m, K, cols, stream)
                torch.cuda.synchronize()
                n, u = bits(ref, out)
                down_diff += n; down_n += m * cols

# --- Up: hipBLAS F.linear + gate_mix vs q4_hc_up_nt / q4_hc_up_gate_mix ---
def gate_mix_ref(xn, gate, hc=4):
    hc_dim = gate.shape[1] // hc
    g = gate.to(torch.float32).view(-1, hc, hc_dim)
    xx = xn.to(torch.float32).view(-1, hc, hc_dim)
    return ((torch.sigmoid(g) * xx).sum(dim=1) / hc).to(gate.dtype)

up_nt = up_r8 = up_n = 0
for L in (0, 1, 2, 5):
    w_up = load(f"model.language_model.layers.{L}.attn_hyper_connection.input_mix_weight_up.weight")  # (8192,256)
    wt = w_up.t().contiguous()
    for trial in range(60):
        x = torch.randn(3, 8192, device=dev, dtype=torch.bfloat16)
        for m in (1, 2, 3):
            lora = torch.randn(m, 256, device=dev, dtype=torch.bfloat16)
            xn = x[:m]
            gate = torch.nn.functional.linear(lora, w_up)
            ref = gate_mix_ref(xn, gate)
            out_nt = xn.new_empty((m, 2048))
            s1.q4_hc_up_nt(lora.data_ptr(), w_up.data_ptr(), xn.data_ptr(), out_nt.data_ptr(), m, lora.stride(0), stream)
            out_r8 = xn.new_empty((m, 2048))
            r8.q4_hc_up_gate_mix(lora.data_ptr(), wt.data_ptr(), xn.data_ptr(), out_r8.data_ptr(), m, 256, 4, 2048, stream)
            torch.cuda.synchronize()
            n1, _ = bits(ref, out_nt)
            n2, _ = bits(ref, out_r8)
            up_nt += n1; up_r8 += n2; up_n += m * 2048

print(f"DOWN split-K vs hipBLAS : bitdiff={down_diff}/{down_n} rate={down_diff/down_n:.2e}")
print(f"UP q4_hc_up_nt vs hipBLAS: bitdiff={up_nt}/{up_n} rate={up_nt/up_n:.2e}")
print(f"UP q4_hc_up_gate_mix vs hipBLAS: bitdiff={up_r8}/{up_n} rate={up_r8/up_n:.2e}")
verdict = (down_diff == 0 and up_nt == 0 and up_r8 == 0)
print("VERDICT", "BIT-EXACT" if verdict else "DIVERGES (accumulation order differs)")
raise SystemExit(0 if verdict else 1)
