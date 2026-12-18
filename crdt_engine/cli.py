"""Command-line demo: three collaborators, a partition, and a heal.

Run:  python -m crdt_engine.cli
"""
from __future__ import annotations

from .gc import collect_garbage, stable_clock
from .network import SimulatedNetwork
from .replica import Replica


def demo() -> None:
    alice, bob, carol = Replica("alice"), Replica("bob"), Replica("carol")
    replicas = [alice, bob, carol]
    net = SimulatedNetwork(replicas, seed=3, min_latency=1, max_latency=4,
                           duplicate_prob=0.1)

    ops = alice.insert(0, "Collaborative editing")
    net.broadcast("alice", ops)
    net.run_until_idle()
    print(f"seeded document : {alice.text()!r}")

    print("\n-- network partitions: {alice} | {bob, carol} --")
    net.partition([{"alice"}, {"bob", "carol"}])
    net.broadcast("alice", alice.insert(len(alice), " without a server"))
    net.broadcast("bob", bob.insert(0, ">> "))
    net.broadcast("carol", carol.delete(0, 1))  # delete the 'C' concurrently
    net.run_until_idle()
    for r in replicas:
        print(f"  {r.site_id:6s} sees {r.text()!r}  (held messages: {net.held})")

    print("\n-- partition heals --")
    net.heal()
    net.run_until_idle()
    for r in replicas:
        print(f"  {r.site_id:6s} sees {r.text()!r}")
    assert len({r.text() for r in replicas}) == 1, "replicas must converge"
    print("converged: all replicas identical, no edit lost")

    print("\n-- undo (alice undoes her last character) --")
    undo_op = alice.undo()
    net.broadcast("alice", [undo_op])
    net.run_until_idle()
    print(f"  now: {alice.text()!r}  converged={len({r.text() for r in replicas}) == 1}")

    print("\n-- tombstone garbage collection --")
    stable = stable_clock([r.clock for r in replicas])
    for r in replicas:
        result = collect_garbage(r, stable)
        print(f"  {r.site_id:6s} tombstones {result['tombstones_before']} -> "
              f"{result['tombstones_after']} (removed {result['removed']})")
    print(f"  text unchanged: {alice.text()!r}")


if __name__ == "__main__":
    demo()
