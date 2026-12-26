"""CUDA Graph capture/replay lifecycle manager for Mono Runtime v1."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

import torch
import torch.distributed as dist


def _stream_sync_and_barrier(distributed: bool) -> None:
    torch.cuda.synchronize()
    if distributed and dist.is_initialized():
        dist.barrier()


@dataclass
class GraphHandle:
    name: str
    graph: torch.cuda.CUDAGraph
    fn: Callable[[], None]
    replays: int = 0
    capture_count: int = field(default=1)

    def replay(self) -> None:
        self.graph.replay()
        self.replays += 1


class GraphManager:
    def __init__(self, *, distributed: bool = True):
        self.distributed = distributed
        self.graphs: Dict[str, GraphHandle] = {}

    def capture(self, name: str, fn: Callable[[], None], warm: int = 2) -> GraphHandle:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(warm):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        _stream_sync_and_barrier(self.distributed)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        _stream_sync_and_barrier(self.distributed)
        handle = GraphHandle(name=name, graph=g, fn=fn)
        self.graphs[name] = handle
        return handle

    def get(self, name: str) -> GraphHandle:
        return self.graphs[name]

    def replay(self, name: str) -> None:
        self.graphs[name].replay()

    def remove(self, name: str) -> None:
        self.graphs.pop(name, None)

    def time_us(self, name: str, reps: int) -> float:
        g = self.graphs[name]
        for _ in range(3):
            g.graph.replay()
        torch.cuda.synchronize()
        if self.distributed and dist.is_initialized():
            dist.barrier()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(reps):
            g.graph.replay()
        e1.record()
        torch.cuda.synchronize()
        if self.distributed and dist.is_initialized():
            dist.barrier()
        return e0.elapsed_time(e1) * 1000.0 / reps