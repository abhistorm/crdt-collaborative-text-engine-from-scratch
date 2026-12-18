"""Benchmarks: convergence storms, lost edits vs baselines, metadata
overhead, garbage collection, and throughput.  All randomness is seeded.
"""
from __future__ import annotations

import random
import statistics
import string
import time
from typing import List

from .baselines import central_sequencer_simulation, lww_concurrent_storm
from .gc import collect_garbage, stable_clock
from .network import SimulatedNetwork
from .replica import Replica
from .serialization import snapshot

ALPHABET = string.ascii_lowercase + "     "


def edit_storm(
    n_replicas: int,
    ops_per_replica: int,
    seed: int,
    initial_text: str = "the quick brown fox ",
    partition: bool = True,
    duplicate_prob: float = 0.05,
) -> dict:
    """Concurrent random insert/delete storm with a partition that heals.

    Tracks the exact expected visible-character count (inserted node ids
    minus deleted target ids) so lost edits are measured, not guessed.
    """
    rng = random.Random(seed)
    replicas = [Replica(f"site-{i}") for i in range(n_replicas)]
    net = SimulatedNetwork(replicas, seed=seed, min_latency=1, max_latency=6,
                           duplicate_prob=duplicate_prob)
    # Seed document from replica 0 and sync before the storm.
    seed_ops = replicas[0].insert(0, initial_text)
    net.broadcast(replicas[0].site_id, seed_ops)
    net.run_until_idle()

    inserted_ids = {op.op_id for op in seed_ops}
    deleted_ids = set()

    if partition and n_replicas > 1:
        half = n_replicas // 2
        net.partition([
            {r.site_id for r in replicas[:half]},
            {r.site_id for r in replicas[half:]},
        ])

    started = time.perf_counter()
    for _round in range(ops_per_replica):
        for replica in replicas:
            length = len(replica)
            if length > 10 and rng.random() < 0.25:
                pos = rng.randrange(length)
                ops = replica.delete(pos)
                deleted_ids.add(ops[0].target_id)
            else:
                pos = rng.randrange(length + 1)
                ops = replica.insert(pos, rng.choice(ALPHABET))
                inserted_ids.add(ops[0].op_id)
            net.broadcast(replica.site_id, ops)
            if rng.random() < 0.3:
                net.step()  # let intra-partition traffic flow during the storm
    if partition:
        net.heal()
    net.run_until_idle()
    elapsed = time.perf_counter() - started

    texts = [r.text() for r in replicas]
    expected_visible = len(inserted_ids - deleted_ids)
    total_ops = n_replicas * ops_per_replica
    return {
        "replicas": n_replicas,
        "ops_per_replica": ops_per_replica,
        "total_ops": total_ops,
        "converged": len(set(texts)) == 1,
        "final_length": len(texts[0]),
        "expected_visible": expected_visible,
        "lost_edits": expected_visible - len(texts[0]),
        "buffered_remaining": sum(r.buffered_count for r in replicas),
        "messages_sent": net.stats["sent"],
        "messages_duplicated": net.stats["duplicated"],
        "held_peak": net.stats["held_peak"],
        "seconds": round(elapsed, 4),
        "ops_per_second": round(total_ops / elapsed) if elapsed > 0 else None,
    }


def convergence_suite() -> dict:
    """Convergence rate across replica counts and seeds."""
    rows: List[dict] = []
    for n_replicas, ops in [(2, 300), (4, 300), (8, 250), (12, 200)]:
        for seed in range(5):
            rows.append(edit_storm(n_replicas, ops, seed=1000 + seed))
    converged = sum(1 for r in rows if r["converged"])
    return {
        "runs": rows,
        "total_runs": len(rows),
        "converged_runs": converged,
        "convergence_rate": converged / len(rows),
        "total_ops_all_runs": sum(r["total_ops"] for r in rows),
        "total_lost_edits": sum(r["lost_edits"] for r in rows),
    }


def lost_edits_comparison() -> List[dict]:
    """Same concurrent-insert workload: CRDT vs LWW whole-document sync."""
    rows = []
    for n_replicas in [2, 4, 8, 16]:
        chars = 50
        lww = lww_concurrent_storm(n_replicas, chars)
        # CRDT equivalent: partitioned concurrent inserts, then heal.
        replicas = [Replica(f"site-{i}") for i in range(n_replicas)]
        net = SimulatedNetwork(replicas, seed=7, duplicate_prob=0.05)
        net.partition([{r.site_id} for r in replicas])  # fully partitioned
        for i, replica in enumerate(replicas):
            ops = replica.insert(0, chr(ord("a") + i % 26) * chars)
            net.broadcast(replica.site_id, ops)
        net.heal()
        net.run_until_idle()
        crdt_final = replicas[0].text()
        rows.append({
            "replicas": n_replicas,
            "chars_per_replica": chars,
            "inserted_chars": n_replicas * chars,
            "crdt_lost_chars": n_replicas * chars - len(crdt_final),
            "crdt_converged": len({r.text() for r in replicas}) == 1,
            "lww_lost_chars": lww["lost_chars"],
            "lww_survived_chars": lww["survived_chars"],
        })
    return rows


def overhead_suite(sizes=(100, 500, 1000, 2500, 5000)) -> List[dict]:
    """Metadata overhead: snapshot bytes and wire bytes per character."""
    rows = []
    rng = random.Random(42)
    for size in sizes:
        replica = Replica("site-0")
        text = "".join(rng.choice(string.ascii_lowercase + " ") for _ in range(size))
        ops = replica.insert(0, text)
        snap = snapshot(replica)
        wire = [len(op.to_bytes()) for op in ops]
        rows.append({
            "document_chars": size,
            "snapshot_bytes": len(snap),
            "snapshot_bytes_per_char": round(len(snap) / size, 2),
            "avg_insert_op_wire_bytes": round(statistics.mean(wire), 2),
            "plain_text_bytes": len(text.encode("utf-8")),
        })
    return rows


def gc_suite() -> dict:
    """Tombstone growth and garbage-collection reduction."""
    rng = random.Random(99)
    replicas = [Replica(f"site-{i}") for i in range(4)]
    net = SimulatedNetwork(replicas, seed=99)
    ops = replicas[0].insert(0, "".join(rng.choice(string.ascii_lowercase) for _ in range(2000)))
    net.broadcast("site-0", ops)
    net.run_until_idle()
    # Each replica deletes a disjoint quarter-ish slice concurrently.
    for replica in replicas:
        for _ in range(300):
            if len(replica) == 0:
                break
            del_ops = replica.delete(rng.randrange(len(replica)))
            net.broadcast(replica.site_id, del_ops)
    net.run_until_idle()
    text_before = replicas[0].text()
    stable = stable_clock([r.clock for r in replicas])
    per_replica = [collect_garbage(r, stable) for r in replicas]
    return {
        "document_chars_after_deletes": len(text_before),
        "tombstones_before": per_replica[0]["tombstones_before"],
        "tombstones_after": per_replica[0]["tombstones_after"],
        "removed_per_replica": [p["removed"] for p in per_replica],
        "reduction_pct": round(
            100.0 * per_replica[0]["removed"] / max(1, per_replica[0]["tombstones_before"]), 1
        ),
        "text_unchanged": all(r.text() == text_before for r in replicas),
        "still_converged": len({r.text() for r in replicas}) == 1,
    }


def throughput_suite() -> List[dict]:
    """Local apply throughput: appends (typing) and random-position inserts."""
    rows = []
    for mode in ["append", "random_position"]:
        for size in [1000, 5000]:
            rng = random.Random(123)
            replica = Replica("site-0")
            started = time.perf_counter()
            for _ in range(size):
                pos = len(replica) if mode == "append" else rng.randrange(len(replica) + 1)
                replica.insert(pos, rng.choice(string.ascii_lowercase))
            elapsed = time.perf_counter() - started
            rows.append({
                "mode": mode,
                "operations": size,
                "seconds": round(elapsed, 4),
                "ops_per_second": round(size / elapsed) if elapsed > 0 else None,
                "avg_apply_latency_us": round(elapsed / size * 1e6, 1),
            })
    return rows


def run_all() -> dict:
    convergence = convergence_suite()
    return {
        "convergence": convergence,
        "lost_edits_vs_lww": lost_edits_comparison(),
        "overhead": overhead_suite(),
        "garbage_collection": gc_suite(),
        "throughput": throughput_suite(),
        "central_sequencer_baseline": [
            central_sequencer_simulation(n, 250) for n in [2, 4, 8, 16]
        ],
    }
