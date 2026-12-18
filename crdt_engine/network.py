"""A discrete-event simulated network for testing convergence honestly.

Features: per-message random latency (which also reorders), probabilistic
duplication (at-least-once delivery), and partitions -- messages crossing a
partition are held, not dropped, and delivered after the partition heals.
Time advances in ticks; ``run_until_idle`` delivers everything deliverable.
"""
from __future__ import annotations

import heapq
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from .ops import Operation
from .replica import Replica


@dataclass(order=True)
class _Message:
    deliver_tick: int
    seq: int
    src: str = field(compare=False)
    dst: str = field(compare=False)
    op: Operation = field(compare=False)


class SimulatedNetwork:
    def __init__(
        self,
        replicas: List[Replica],
        seed: int = 0,
        min_latency: int = 1,
        max_latency: int = 5,
        duplicate_prob: float = 0.0,
    ):
        self.replicas: Dict[str, Replica] = {r.site_id: r for r in replicas}
        self.rng = random.Random(seed)
        self.min_latency = min_latency
        self.max_latency = max_latency
        self.duplicate_prob = duplicate_prob
        self.tick = 0
        self._seq = 0
        self._queue: List[_Message] = []
        self._held: List[_Message] = []
        self._groups: Optional[List[Set[str]]] = None  # None = fully connected
        self.stats = {"sent": 0, "delivered": 0, "duplicated": 0, "held_peak": 0}

    # ------------------------------------------------------------------ #
    def broadcast(self, src: str, ops: List[Operation]) -> None:
        for op in ops:
            for dst in self.replicas:
                if dst != src:
                    self._send(src, dst, op)

    def _send(self, src: str, dst: str, op: Operation) -> None:
        self._enqueue(src, dst, op)
        if self.rng.random() < self.duplicate_prob:
            self.stats["duplicated"] += 1
            self._enqueue(src, dst, op)

    def _enqueue(self, src: str, dst: str, op: Operation) -> None:
        self._seq += 1
        latency = self.rng.randint(self.min_latency, self.max_latency)
        heapq.heappush(
            self._queue, _Message(self.tick + latency, self._seq, src, dst, op)
        )
        self.stats["sent"] += 1

    # ------------------------------------------------------------------ #
    def partition(self, groups: List[Set[str]]) -> None:
        """Split the network; cross-group messages are held until heal()."""
        self._groups = [set(g) for g in groups]

    def heal(self) -> None:
        self._groups = None
        for msg in self._held:
            msg.deliver_tick = self.tick + self.rng.randint(self.min_latency, self.max_latency)
            heapq.heappush(self._queue, msg)
        self._held = []

    def _connected(self, src: str, dst: str) -> bool:
        if self._groups is None:
            return True
        return any(src in g and dst in g for g in self._groups)

    # ------------------------------------------------------------------ #
    def step(self) -> bool:
        """Advance one tick, delivering due messages.  False when idle."""
        if not self._queue:
            return False
        self.tick += 1
        due: List[_Message] = []
        while self._queue and self._queue[0].deliver_tick <= self.tick:
            due.append(heapq.heappop(self._queue))
        for msg in due:
            if self._connected(msg.src, msg.dst):
                self.replicas[msg.dst].receive(msg.op)
                self.stats["delivered"] += 1
            else:
                self._held.append(msg)
                self.stats["held_peak"] = max(self.stats["held_peak"], len(self._held))
        return True

    def run_until_idle(self, max_ticks: int = 100_000) -> int:
        """Deliver until the queue drains (held messages need heal() first)."""
        ticks = 0
        while self._queue and ticks < max_ticks:
            self.step()
            ticks += 1
        return ticks

    @property
    def pending(self) -> int:
        return len(self._queue) + len(self._held)

    @property
    def held(self) -> int:
        return len(self._held)
