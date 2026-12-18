"""Baselines the CRDT is measured against.

1. **Last-writer-wins whole-document sync** -- the naive approach: every edit
   ships the entire document with a ``(lamport, site)`` stamp; a receiver
   adopts it wholesale if the stamp is newer.  Simple, and it silently loses
   concurrent edits: whichever document wins erases the others' work.

2. **Central sequencer** (operational-transform-lite's coordination core) --
   clients send operations to a server that totally orders them and relays
   them to everyone.  No edits are lost, but every operation costs an extra
   hop through the server, the server is a throughput bottleneck and a
   single point of failure, and partitioned clients cannot sync at all.
"""
from __future__ import annotations

from typing import List, Tuple


class LWWDocument:
    """Whole-document last-writer-wins replica."""

    def __init__(self, site_id: str, text: str = ""):
        self.site_id = site_id
        self.text = text
        self.stamp: Tuple[int, str] = (0, site_id)
        self._lamport = 0

    def insert(self, pos: int, text: str) -> Tuple[str, Tuple[int, str]]:
        self.text = self.text[:pos] + text + self.text[pos:]
        self._lamport += 1
        self.stamp = (self._lamport, self.site_id)
        return self.text, self.stamp

    def receive(self, text: str, stamp: Tuple[int, str]) -> bool:
        self._lamport = max(self._lamport, stamp[0])
        if stamp > self.stamp:
            self.text = text
            self.stamp = stamp
            return True
        return False

    def sync_with(self, other: "LWWDocument") -> None:
        """Bidirectional sync; both sides end with the winning document."""
        winner = max((self.text, self.stamp), (other.text, other.stamp), key=lambda t: t[1])
        for doc in (self, other):
            doc.text, doc.stamp = winner
            doc._lamport = max(doc._lamport, winner[1][0])


def lww_concurrent_storm(n_replicas: int, chars_per_replica: int, initial: str = "") -> dict:
    """Every replica inserts its own characters concurrently (partitioned),
    then all sync.  Returns how many inserted characters survived."""
    docs = [LWWDocument(f"site-{i}", initial) for i in range(n_replicas)]
    for i, doc in enumerate(docs):
        char = chr(ord("a") + (i % 26))
        for _ in range(chars_per_replica):
            doc.insert(len(doc.text), char)
    # Full mesh sync until stable (gossip rounds).
    for _ in range(n_replicas):
        for i in range(n_replicas):
            for j in range(n_replicas):
                if i != j:
                    docs[j].receive(docs[i].text, docs[i].stamp)
    final = docs[0].text
    inserted = n_replicas * chars_per_replica
    survived = len(final) - len(initial)
    return {
        "replicas": n_replicas,
        "chars_per_replica": chars_per_replica,
        "inserted_chars": inserted,
        "survived_chars": survived,
        "lost_chars": inserted - survived,
        "converged": all(d.text == final for d in docs),
    }


def central_sequencer_simulation(n_replicas: int, ops_per_replica: int) -> dict:
    """Simulated central-sequencer costs vs CRDT broadcast.

    Model (stated plainly, it is a model): one network hop = 1 tick; the
    server sequences 1 operation per tick (its serial bottleneck); clients
    submit all operations at tick 0.  An operation's latency is
    submit-hop + queue wait + relay hop.  CRDT broadcast needs one hop and
    ``n-1`` messages per operation with no queue.
    """
    total_ops = n_replicas * ops_per_replica
    latencies = []
    for position in range(total_ops):
        queue_wait = position  # server processes one op per tick, FIFO
        latencies.append(1 + queue_wait + 1)
    return {
        "replicas": n_replicas,
        "ops_per_replica": ops_per_replica,
        "total_ops": total_ops,
        "sequencer_messages_per_op": 1 + (n_replicas - 1),  # up + relay to others
        "crdt_messages_per_op": n_replicas - 1,
        "sequencer_avg_latency_ticks": sum(latencies) / len(latencies) if latencies else 0,
        "sequencer_max_latency_ticks": max(latencies) if latencies else 0,
        "crdt_latency_ticks": 1,
        "sequencer_server_ops_serialised": total_ops,
    }
