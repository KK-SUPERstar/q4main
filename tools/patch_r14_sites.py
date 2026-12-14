"""R14 P0-1 第二步：给 SP 侧 model.py / mtp.py 的调用点加 tag。"""
import pathlib

SP = pathlib.Path("/public/home/ac9nhstknb/qwen4_vllm/venv310/lib/python3.10/site-packages/vllm/models/qwen4_exp/amd")

JOBS = [
    (SP / "model.py",
     "enable_qwen4_exp_low_latency_gemm(self, self.model_config.dtype)",
     'enable_qwen4_exp_low_latency_gemm(self, self.model_config.dtype, tag="target")'),
    (SP / "mtp.py",
     "enable_qwen4_exp_low_latency_gemm(self, vllm_config.model_config.dtype)",
     'enable_qwen4_exp_low_latency_gemm(self, vllm_config.model_config.dtype, tag="draft")'),
]

for path, old, new in JOBS:
    s = path.read_text()
    if new in s:
        print("SKIP", path.name)
        continue
    n = s.count(old)
    if n != 1:
        raise SystemExit(f"{path.name}: anchor count={n}")
    bak = pathlib.Path(str(path) + ".r14bak")
    if not bak.exists():
        bak.write_text(s)
    path.write_text(s.replace(old, new, 1))
    print("OK", path.name)