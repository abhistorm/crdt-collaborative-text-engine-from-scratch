"""Tests for the CRDT collaborative text engine.

Run with:  python -m pytest tests/ -q     (or: python -m unittest discover tests)
"""
import itertools
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from crdt_engine import (
    Replica, SimulatedNetwork, VectorClock, collect_garbage,
    lww_concurrent_storm, restore, snapshot, stable_clock,
)
from crdt_engine.benchmarks import edit_storm
from crdt_engine.ops import Operation


def sync_all(replicas, ops_by_site):
    for src, ops in ops_by_site.items():
        for replica in replicas:
            if replica.site_id != src:
                for op in ops:
                    replica.receive(op)


class TestLocalEditing(unittest.TestCase):
    def test_insert_append(self):
        r = Replica("a")
        r.insert(0, "hello")
        self.assertEqual(r.text(), "hello")

    def test_insert_middle(self):
        r = Replica("a")
        r.insert(0, "hllo")
        r.insert(1, "e")
        self.assertEqual(r.text(), "hello")

    def test_insert_beginning(self):
        r = Replica("a")
        r.insert(0, "world")
        r.insert(0, "hello ")
        self.assertEqual(r.text(), "hello world")

    def test_delete(self):
        r = Replica("a")
        r.insert(0, "hello")
        r.delete(1, 3)
        self.assertEqual(r.text(), "ho")

    def test_delete_leaves_tombstones(self):
        r = Replica("a")
        r.insert(0, "abc")
        r.delete(1)
        self.assertEqual(r.sequence.tombstone_count, 1)
        self.assertEqual(r.text(), "ac")

    def test_insert_out_of_range(self):
        r = Replica("a")
        with self.assertRaises(IndexError):
            r.insert(5, "x")

    def test_delete_out_of_range(self):
        r = Replica("a")
        r.insert(0, "ab")
        with self.assertRaises(IndexError):
            r.delete(2)

    def test_random_local_edits_match_string_model(self):
        rng = random.Random(1234)
        r = Replica("a")
        model = ""
        for _ in range(500):
            if model and rng.random() < 0.35:
                pos = rng.randrange(len(model))
                r.delete(pos)
                model = model[:pos] + model[pos + 1:]
            else:
                pos = rng.randrange(len(model) + 1)
                char = rng.choice("abcdef ")
                r.insert(pos, char)
                model = model[:pos] + char + model[pos:]
            self.assertEqual(r.text(), model)

    def test_empty_site_rejected(self):
        with self.assertRaises(ValueError):
            Replica("")


class TestVectorClock(unittest.TestCase):
    def test_tick_and_get(self):
        clock = VectorClock()
        self.assertEqual(clock.tick("a"), 1)
        self.assertEqual(clock.tick("a"), 2)
        self.assertEqual(clock.get("b"), 0)

    def test_dominates(self):
        clock = VectorClock({"a": 3, "b": 1})
        self.assertTrue(clock.dominates({"a": 3}))
        self.assertTrue(clock.dominates({"a": 2, "b": 1}))
        self.assertFalse(clock.dominates({"a": 4}))
        self.assertFalse(clock.dominates({"c": 1}))

    def test_merge_is_max(self):
        clock = VectorClock({"a": 1})
        clock.merge({"a": 5, "b": 2})
        clock.merge({"a": 3})
        self.assertEqual(clock.to_dict(), {"a": 5, "b": 2})


class TestCausalDelivery(unittest.TestCase):
    def test_out_of_order_ops_are_buffered_then_applied(self):
        a, b = Replica("a"), Replica("b")
        ops = a.insert(0, "abc")  # each depends on the previous
        # Deliver in reverse: c and b must buffer until a arrives.
        self.assertFalse(b.receive(ops[2]))
        self.assertFalse(b.receive(ops[1]))
        self.assertEqual(b.buffered_count, 2)
        self.assertEqual(b.text(), "")
        self.assertTrue(b.receive(ops[0]))
        self.assertEqual(b.buffered_count, 0)
        self.assertEqual(b.text(), "abc")

    def test_duplicate_delivery_is_idempotent(self):
        a, b = Replica("a"), Replica("b")
        ops = a.insert(0, "hello")
        for op in ops:
            b.receive(op)
        for op in ops:  # redeliver everything
            self.assertFalse(b.receive(op))
        self.assertEqual(b.text(), "hello")
        self.assertEqual(b.stats["duplicates_dropped"], len(ops))

    def test_duplicate_while_buffered_is_dropped(self):
        a, b = Replica("a"), Replica("b")
        ops = a.insert(0, "ab")
        b.receive(ops[1])
        b.receive(ops[1])  # duplicate of a buffered op
        self.assertEqual(b.buffered_count, 1)
        b.receive(ops[0])
        self.assertEqual(b.text(), "ab")

    def test_delete_arriving_before_insert_is_buffered(self):
        a, b = Replica("a"), Replica("b")
        insert_ops = a.insert(0, "x")
        delete_ops = a.delete(0)
        b.receive(delete_ops[0])
        self.assertEqual(b.text(), "")
        b.receive(insert_ops[0])
        self.assertEqual(b.text(), "")
        self.assertEqual(b.sequence.tombstone_count, 1)


class TestConvergence(unittest.TestCase):
    def test_concurrent_inserts_same_position_converge(self):
        a, b = Replica("a"), Replica("b")
        seed = a.insert(0, "[]")
        sync_all([a, b], {"a": seed})
        ops_a = a.insert(1, "AAA")
        ops_b = b.insert(1, "BBB")
        sync_all([a, b], {"a": ops_a, "b": ops_b})
        self.assertEqual(a.text(), b.text())
        self.assertEqual(sorted(a.text()), sorted("[AAABBB]"))

    def test_concurrent_delete_same_char(self):
        a, b = Replica("a"), Replica("b")
        seed = a.insert(0, "abc")
        sync_all([a, b], {"a": seed})
        ops_a = a.delete(1)
        ops_b = b.delete(1)
        sync_all([a, b], {"a": ops_a, "b": ops_b})
        self.assertEqual(a.text(), "ac")
        self.assertEqual(b.text(), "ac")

    def test_insert_after_concurrently_deleted_char_survives(self):
        a, b = Replica("a"), Replica("b")
        seed = a.insert(0, "ab")
        sync_all([a, b], {"a": seed})
        ops_a = a.delete(0)          # delete 'a'
        ops_b = b.insert(1, "X")     # insert after 'a' concurrently
        sync_all([a, b], {"a": ops_a, "b": ops_b})
        self.assertEqual(a.text(), b.text())
        self.assertIn("X", a.text())
        self.assertNotIn("a", a.text())

    def test_all_delivery_permutations_converge(self):
        # Three sites edit concurrently; every delivery order of the
        # concurrent ops must produce the same final text everywhere.
        seed_src = Replica("seed")
        seed_ops = seed_src.insert(0, "base ")
        sites = [Replica(s) for s in ("a", "b", "c")]
        for site in sites:
            for op in seed_ops:
                site.receive(op)
        concurrent = []
        concurrent += sites[0].insert(5, "1 ")   # 2 ops
        concurrent += sites[1].insert(0, "2 ")   # 2 ops
        concurrent += sites[2].delete(0, 1)      # 1 op -> 120 permutations
        finals = set()
        for perm in itertools.permutations(concurrent):
            replica = Replica("observer")
            for op in seed_ops:
                replica.receive(op)
            for op in perm:
                replica.receive(op)
            self.assertEqual(replica.buffered_count, 0)
            finals.add(replica.text())
        self.assertEqual(len(finals), 1)

    def test_partition_heal_converges(self):
        replicas = [Replica(f"s{i}") for i in range(4)]
        net = SimulatedNetwork(replicas, seed=5, duplicate_prob=0.1)
        net.broadcast("s0", replicas[0].insert(0, "start "))
        net.run_until_idle()
        net.partition([{"s0", "s1"}, {"s2", "s3"}])
        for i, replica in enumerate(replicas):
            net.broadcast(replica.site_id, replica.insert(len(replica), f"<{i}>"))
        net.run_until_idle()
        self.assertGreater(net.held, 0)
        net.heal()
        net.run_until_idle()
        texts = {r.text() for r in replicas}
        self.assertEqual(len(texts), 1)
        for i in range(4):
            self.assertIn(f"<{i}>", replicas[0].text())

    def test_random_edit_storms_converge_many_seeds(self):
        for seed in range(10):
            result = edit_storm(4, 150, seed=seed)
            self.assertTrue(result["converged"], f"seed {seed}")
            self.assertEqual(result["lost_edits"], 0, f"seed {seed}")
            self.assertEqual(result["buffered_remaining"], 0, f"seed {seed}")

    def test_large_storm_no_lost_edits(self):
        result = edit_storm(8, 300, seed=2024)
        self.assertTrue(result["converged"])
        self.assertEqual(result["lost_edits"], 0)
        self.assertEqual(result["final_length"], result["expected_visible"])


class TestUndo(unittest.TestCase):
    def test_undo_insert(self):
        r = Replica("a")
        r.insert(0, "hello")
        r.undo()
        self.assertEqual(r.text(), "hell")

    def test_undo_delete_restores(self):
        r = Replica("a")
        r.insert(0, "hello")
        r.delete(0)
        self.assertEqual(r.text(), "ello")
        r.undo()
        self.assertEqual(r.text(), "hello")

    def test_undo_empty_stack(self):
        self.assertIsNone(Replica("a").undo())

    def test_undo_propagates_and_converges(self):
        a, b = Replica("a"), Replica("b")
        sync_all([a, b], {"a": a.insert(0, "shared")})
        sync_all([a, b], {"a": a.delete(0, 3)})
        self.assertEqual(b.text(), "red")
        undo_op = a.undo()
        b.receive(undo_op)
        self.assertEqual(a.text(), b.text())
        # Only the last deleted character ('a') is restored by one undo.
        self.assertEqual(a.text(), "ared")


class TestGarbageCollection(unittest.TestCase):
    def _synced_pair_with_deletes(self):
        a, b = Replica("a"), Replica("b")
        sync_all([a, b], {"a": a.insert(0, "abcdefghij")})
        sync_all([a, b], {"a": a.delete(8, 2)})  # delete tail 'ij' (leaves)
        return a, b

    def test_gc_removes_stable_leaf_tombstones(self):
        a, b = self._synced_pair_with_deletes()
        stable = stable_clock([a.clock, b.clock])
        result = collect_garbage(a, stable)
        self.assertEqual(result["removed"], 2)
        self.assertEqual(a.text(), "abcdefgh")

    def test_gc_refuses_unstable_tombstones(self):
        a, b = self._synced_pair_with_deletes()
        # Pretend b has seen nothing: stable clock is empty-ish.
        stable = stable_clock([a.clock, VectorClock()])
        result = collect_garbage(a, stable)
        self.assertEqual(result["removed"], 0)
        self.assertEqual(a.sequence.tombstone_count, 2)

    def test_gc_splices_non_leaf_tombstones_preserving_order(self):
        a, b = Replica("a"), Replica("b")
        sync_all([a, b], {"a": a.insert(0, "abc")})
        sync_all([a, b], {"a": a.delete(0)})  # 'a' has child 'b'
        stable = stable_clock([a.clock, b.clock])
        result = collect_garbage(a, stable)
        self.assertEqual(result["removed"], 1)
        self.assertEqual(a.text(), "bc")
        # Editing still works and converges after splicing.
        collect_garbage(b, stable)
        sync_all([a, b], {"a": a.insert(1, "X")})
        self.assertEqual(a.text(), b.text())
        self.assertEqual(a.text(), "bXc")

    def test_gc_preserves_text_and_future_edits(self):
        a, b = self._synced_pair_with_deletes()
        stable = stable_clock([a.clock, b.clock])
        collect_garbage(a, stable)
        collect_garbage(b, stable)
        ops = a.insert(len(a), "XYZ")
        sync_all([a, b], {"a": ops})
        self.assertEqual(a.text(), b.text())
        self.assertTrue(a.text().endswith("XYZ"))


class TestSerialization(unittest.TestCase):
    def test_snapshot_round_trip(self):
        a = Replica("a")
        a.insert(0, "snapshot me")
        a.delete(0, 2)
        restored = restore(snapshot(a))
        self.assertEqual(restored.text(), a.text())
        self.assertEqual(restored.clock, a.clock)
        self.assertEqual(restored.sequence.tombstone_count,
                         a.sequence.tombstone_count)

    def test_restored_replica_keeps_editing_and_syncing(self):
        a = Replica("a")
        a.insert(0, "base")
        b = restore(snapshot(a), site_id="b")
        ops_b = b.insert(4, " + b")
        ops_a = a.insert(0, "a: ")
        sync_all([a, b], {"a": ops_a, "b": ops_b})
        self.assertEqual(a.text(), b.text())
        self.assertIn("+ b", a.text())

    def test_snapshot_deduplicates_old_ops(self):
        a = Replica("a")
        ops = a.insert(0, "hello")
        restored = restore(snapshot(a))
        for op in ops:
            self.assertFalse(restored.receive(op))
        self.assertEqual(restored.text(), "hello")

    def test_operation_wire_round_trip(self):
        a = Replica("a")
        ops = a.insert(0, "xy") + a.delete(0)
        for op in ops:
            clone = Operation.from_bytes(op.to_bytes())
            self.assertEqual(clone, op)


class TestBaselines(unittest.TestCase):
    def test_lww_loses_concurrent_edits(self):
        result = lww_concurrent_storm(4, 50)
        self.assertTrue(result["converged"])  # it converges -- by erasing work
        self.assertEqual(result["lost_chars"], 150)
        self.assertEqual(result["survived_chars"], 50)

    def test_lww_single_replica_loses_nothing(self):
        result = lww_concurrent_storm(1, 50)
        self.assertEqual(result["lost_chars"], 0)


class TestNetwork(unittest.TestCase):
    def test_duplication_and_reordering_still_converge(self):
        replicas = [Replica(f"s{i}") for i in range(3)]
        net = SimulatedNetwork(replicas, seed=11, min_latency=1, max_latency=10,
                               duplicate_prob=0.5)
        for replica in replicas:
            net.broadcast(replica.site_id,
                          replica.insert(0, replica.site_id * 5))
        net.run_until_idle()
        self.assertEqual(len({r.text() for r in replicas}), 1)
        self.assertGreater(net.stats["duplicated"], 0)


if __name__ == "__main__":
    unittest.main()
