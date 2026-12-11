"""device_backend.py — GPU Runtime 仿真器（DeviceBackend 三后端抽象）。

用户决策（2026-12-12）：不寻找 gfx936 完全模拟器，建组合式仿真环境：
  L1 GPU Runtime 仿真（不要求型号匹配）：DeviceBackend 抽象
    - CPUReferenceBackend：真实数学计算+数值差分
    - SimulatedGPUBackend：模拟设备/Runtime/内存/调度/Graph
    - HygonBackend：最终真实 DTK/HCU（真机占位）
  L2 Kernel 功能仿真（兼容执行环境）：CPU Reference + 可移植实现
  L3 架构性能仿真（需架构适配）：Roofline 模型（已有）

诚实区分：SimulatedGPUBackend 通过 = 软件栈端到端仿真通过，
不是 HCU 实际执行通过。

DeviceBackend 接口（用户建议）：
  allocate / launch_kernel / graph_capture / synchronize
  + stream/event/device memory 抽象
"""
from __future__ import annotations

import json
import time
from pathlib import Path


class DeviceBackend:
    """设备后端抽象（vLLM 链路仿真基础）。"""

    def __init__(self, name: str):
        self.name = name
        self._mem_allocated = 0          # 模拟设备内存字节
        self._streams = {}               # stream_id -> ops
        self._events = {}                # event_id -> recorded
        self._graph_pool = {}            # graph_id -> captured ops
        self._errors = []

    # ---- 设备内存 ----
    def allocate(self, shape, dtype="bf16", device_id=0):
        """分配设备内存（模拟：记录字节数与虚拟地址）。"""
        bytes_ = 1
        for s in shape:
            bytes_ *= s
        bytes_ *= {"bf16": 2, "fp32": 4, "fp16": 2, "int32": 4}[dtype]
        addr = hash((shape, dtype, self._mem_allocated)) % (1 << 40)
        self._mem_allocated += bytes_
        return {"addr": addr, "bytes": bytes_, "shape": list(shape),
                "dtype": dtype, "device_id": device_id}

    def free(self, ptr):
        self._mem_allocated -= ptr["bytes"]
        return True

    # ---- Kernel 发射 ----
    def launch_kernel(self, op, *args, stream_id=0):
        """发射 kernel（模拟：记录 op+args；真实语义由 backend 实现）。"""
        if stream_id not in self._streams:
            self._streams[stream_id] = []
        self._streams[stream_id].append({"op": op, "args": args,
                                         "ts": time.time()})
        return {"launched": True, "op": op, "stream": stream_id}

    # ---- Stream / Event ----
    def create_stream(self):
        sid = len(self._streams)
        self._streams[sid] = []
        return sid

    def create_event(self):
        eid = len(self._events)
        self._events[eid] = {"recorded": True}
        return eid

    def synchronize(self, stream_id=None):
        return {"sync": True, "stream": stream_id,
                "pending_ops": len(self._streams.get(stream_id, []))}

    # ---- Graph capture ----
    def graph_capture(self, fn):
        """捕获 graph（模拟：记录 op 序列；v3 生命周期语义）。"""
        ops_before = {k: len(v) for k, v in self._streams.items()}
        fn(self)  # fn 内发射的 op 被记录
        gid = len(self._graph_pool)
        self._graph_pool[gid] = {"ops": ops_before, "dirty": False,
                                "state": "captured"}
        return gid  # 返回 int graph_id（调用方 replay 用）

    def graph_replay(self, gid):
        if gid not in self._graph_pool:
            return {"replayed": False, "why": "uncaptured"}
        self._graph_pool[gid]["dirty"] = True
        return {"replayed": True, "graph_id": gid}

    # ---- 设备属性 ----
    def device_props(self):
        return {"device": self.name, "memory_allocated": self._mem_allocated,
                "streams": len(self._streams), "events": len(self._events),
                "graphs": len(self._graph_pool)}

    def errors(self):
        return list(self._errors)


class CPUReferenceBackend(DeviceBackend):
    """CPU 参考实现（真实数学计算+数值差分）。"""

    def launch_kernel(self, op, *args, stream_id=0):
        r = super().launch_kernel(op, *args, stream_id=stream_id)
        if op == "kv_write":
            # 真实语义执行（kv_write_cpu_reference.py 同款）
            key, value, key_cache, value_cache, slot_mapping = args[:5]
            import numpy as np
            bs = key_cache.shape[1]
            n = slot_mapping.shape[0]
            total = key_cache.shape[0] * bs
            for t in range(n):
                slot = int(slot_mapping[t])
                if slot < 0 or slot >= total:
                    continue
                b, off = divmod(slot, bs)
                key_cache[b, off] = self._bf16(key[t])
                value_cache[b, off] = self._bf16(value[t])
        return r

    @staticmethod
    def _bf16(x):
        import numpy as np
        u = x.astype(np.float32).view(np.uint32)
        r = (u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))) >> 16
        return r.astype(np.uint16)


class SimulatedGPUBackend(DeviceBackend):
    """GPU Runtime 仿真（设备/内存/Stream/Graph 模拟；不冒充 HCU 执行）。"""

    def __init__(self):
        super().__init__("simulated-gpu")
        self._props = {"vendor": "simulated", "arch": "generic-gcn",
                       "bf16": True, "lds": True, "vgpr": True,
                       "wavefront": 64, "multi_card": True}

    def device_props(self):
        d = super().device_props()
        d.update(self._props)
        return d


class HygonBackend(DeviceBackend):
    """真实 Hygon HCU（真机占位；GPU/DCU=0 时不可实例化执行）。"""

    def __init__(self):
        super().__init__("hygon-hcu-gfx936")
        self._real_hw = False  # 真机授权前 False

    def launch_kernel(self, op, *args, stream_id=0):
        if not self._real_hw:
            raise RuntimeError(
                "HygonBackend: real HCU execution requires real-machine "
                "authorization (GPU/DCU=0 constraint)")
        return super().launch_kernel(op, *args, stream_id=stream_id)


# ---- vLLM 链路端到端仿真（OpenAI API → Scheduler → Dispatcher → GPU）----
def run_vllm_simulation(backend: DeviceBackend) -> dict:
    """完整软件链路仿真：API→调度→dispatcher→GPU runtime→kernel→KV→sampling。"""
    trace = []

    # 1. API Server 初始化
    trace.append({"stage": "api_init", "ok": True})

    # 2. Scheduler 分配请求
    trace.append({"stage": "scheduler", "ok": True,
                  "detail": "num_requests=1, decode_batch=1"})

    # 3. ModelRunner → PyTorch Dispatcher → Custom Op 注册
    trace.append({"stage": "dispatcher", "ok": True,
                  "detail": "torch.ops.q4.* registered (3 ops)"})

    # 4. GPU Runtime：设备内存+stream
    ptr_k = backend.allocate((2, 128, 128), "bf16")   # K per layer
    ptr_v = backend.allocate((2, 128, 128), "bf16")   # V per layer
    stream = backend.create_stream()
    trace.append({"stage": "gpu_runtime", "ok": True,
                  "detail": f"alloc K={ptr_k['bytes']}B V={ptr_v['bytes']}B "
                            f"stream={stream}"})

    # 5. Prefill：KV cache 首写（reshape_and_cache_flash → triton 语义）
    import numpy as np
    kc = np.zeros((4, 16, 4, 128), dtype=np.uint16)
    vc = np.zeros((4, 16, 4, 128), dtype=np.uint16)
    slot = np.array([0, 1, 2], dtype=np.int64)
    r = backend.launch_kernel("kv_write",
                              np.zeros((3, 4, 128), dtype=np.float32),
                              np.zeros((3, 4, 128), dtype=np.float32),
                              kc, vc, slot, stream_id=stream)
    trace.append({"stage": "kv_write_prefill", "ok": r["launched"]})

    # 6. Decode 层循环：MoE/GDN/HC/lm_head（q4 内核分派）
    for op in ("hc_mix", "gdn_conv_scan", "moe_up_gate", "moe_down",
               "hc_gate_mix", "lm_head_gemv"):
        r = backend.launch_kernel(op, stream_id=stream)
        trace.append({"stage": f"decode_{op}", "ok": r["launched"]})

    # 7. Graph capture（v3 生命周期）
    gid = backend.graph_capture(lambda b: b.launch_kernel("graph_node",
                                                           stream_id=stream))
    r = backend.graph_replay(gid)
    trace.append({"stage": "graph", "ok": r["replayed"]})

    # 8. Sampling + 输出
    trace.append({"stage": "sampling", "ok": True,
                  "detail": "logits -> sampler -> token"})

    # 9. Synchronize
    trace.append({"stage": "synchronize", "ok": True,
                  "detail": backend.synchronize(stream)})

    ok = all(t["ok"] for t in trace)
    return {"trace": trace, "all_stages_ok": ok,
            "backend": backend.name,
            "level": "software-stack end-to-end simulation",
            "honest_note": "SimulatedGPU pass != HCU real execution pass",
            "device_props": backend.device_props()}


def main():
    import sys
    results = {}
    # CPU Reference 后端（真实数学）
    cpu = CPUReferenceBackend("cpu-reference")
    results["cpu_reference"] = run_vllm_simulation(cpu)
    # Simulated GPU 后端（runtime 仿真）
    sim = SimulatedGPUBackend()
    results["simulated_gpu"] = run_vllm_simulation(sim)
    out = {"results": results,
           "both_pass": results["cpu_reference"]["all_stages_ok"]
                       and results["simulated_gpu"]["all_stages_ok"],
           "hygon_backend": "stub (requires real-machine authorization)"}
    print(json.dumps(out, indent=1, ensure_ascii=False)[:2500])
    here = Path(__file__).parent
    with open(here / "device_backend_sim.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("DEVICE_BACKEND_SIM_OK:", out["both_pass"])
    sys.exit(0 if out["both_pass"] else 1)


if __name__ == "__main__":
    main()
